// AVX2 + Multi-Threaded Sequential Teacher-Student Weight-to-Weight Distillation
// for OIDN 3 Temporal (rtvtdu -> Lite-A).
//
// Zero external dataset required (does NOT use the DXR sample for training):
//   1. Generates diverse 2D procedural temporal feature patches (64x64) exciting
//      OIDN 3's full 26-channel input manifold (edges, gradients, textures, MC noise,
//      fireflies, albedos, normals, roughness, disocclusions, depth slope, motion, history).
//   2. Runs the official Teacher U-Net forward with AVX2 (_mm256_maddubs_epi16) +
//      multi-threading to collect exact per-channel activation statistics and
//      exact Teacher target pre-activations at every layer.
//   3. Selects Lite-A coupled channels via Activation-Weighted Taylor Importance
//      (sqrt(E[x_c^2]) * ||W_consumers[:, c]||_2).
//   4. Distills the Student sequentially layer-by-layer (embed -> enc0 -> enc1 -> ... -> dec0),
//      solving joint spatial-tap (IC*9 + 1) / pointwise (IC + 1) ridge regression via
//      AVX2 FMA Gram accumulation + Cholesky LDL^T on actual quantized U8 Student activations
//      (with residual-aware targets for proj_conv and exact logit fitting for fe_conv).

#include "tza_loader.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace oidn3_dx12;

namespace {

// ---------------------------------------------------------------------------
// IEEE 754 FP16 <-> FP32 & rounding helpers
// ---------------------------------------------------------------------------
inline float roundEven(float x) {
  float f = std::floor(x);
  float d = x - f;
  if (d > 0.5f) return f + 1.0f;
  if (d < 0.5f) return f;
  return (static_cast<int64_t>(f) & 1LL) ? (f + 1.0f) : f;
}

float halfToFloat(uint16_t h) {
  uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x03FFu;
  uint32_t bits = 0;
  if (e == 0) {
    if (m != 0) {
      e = 127 - 14;
      while ((m & 0x0400u) == 0) { m <<= 1; --e; }
      m &= 0x03FFu;
      bits = s | (e << 23) | (m << 13);
    } else {
      bits = s;
    }
  } else if (e == 31) {
    bits = s | 0x7F800000u | (m << 13);
  } else {
    bits = s | ((e + 127 - 15) << 23) | (m << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, 4);
  return f;
}

uint16_t floatToHalf(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, 4);
  uint32_t s = (bits >> 16) & 0x8000u;
  uint32_t e = (bits >> 23) & 0xFFu;
  uint32_t m = bits & 0x7FFFFFu;
  if (e == 0xFFu) return static_cast<uint16_t>(s | (m ? 0x7E00u : 0x7C00u));
  int ne = static_cast<int>(e) - 127 + 15;
  if (ne >= 31) return static_cast<uint16_t>(s | 0x7C00u);
  if (ne <= 0) {
    if (ne < -10) return static_cast<uint16_t>(s);
    m |= 0x800000u;
    int shift = 14 - ne;
    uint32_t hm = m >> shift;
    uint32_t rem = m & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (hm & 1u))) hm++;
    return static_cast<uint16_t>(s | hm);
  }
  uint32_t hm = m >> 13;
  uint32_t rem = m & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
    hm++;
    if (hm == 0x400u) {
      hm = 0;
      if (++ne >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(s | (static_cast<uint32_t>(ne) << 10) | hm);
}

inline float roundToHalf(float x) { return halfToFloat(floatToHalf(x)); }

// ---------------------------------------------------------------------------
// Parallel-for helper using std::thread
// ---------------------------------------------------------------------------
template <typename Fn>
void parallelFor(int count, Fn&& fn) {
  const int numThreads = std::max(1, std::min(count, static_cast<int>(std::thread::hardware_concurrency())));
  if (numThreads <= 1) {
    for (int i = 0; i < count; ++i) fn(i);
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(numThreads);
  for (int t = 0; t < numThreads; ++t) {
    int begin = (count * t) / numThreads;
    int end   = (count * (t + 1)) / numThreads;
    threads.emplace_back([begin, end, &fn]() {
      for (int i = begin; i < end; ++i) fn(i);
    });
  }
  for (auto& th : threads) th.join();
}

// ---------------------------------------------------------------------------
// AVX2 Kernels: U8 x I8 -> I32 dot product & F64 Gram accumulation
// ---------------------------------------------------------------------------
inline int32_t dotU8I8_AVX2(const uint8_t* a, const int8_t* b, int n) {
  __m256i acc = _mm256_setzero_si256();
  const __m256i ones = _mm256_set1_epi16(1);
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
    __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
    __m256i prod16 = _mm256_maddubs_epi16(va, vb);
    __m256i prod32 = _mm256_madd_epi16(prod16, ones);
    acc = _mm256_add_epi32(acc, prod32);
  }
  __m128i lo = _mm256_castsi256_si128(acc);
  __m128i hi = _mm256_extracti128_si256(acc, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_hadd_epi32(s, s);
  s = _mm_hadd_epi32(s, s);
  int32_t total = _mm_cvtsi128_si32(s);
  for (; i < n; ++i) total += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
  return total;
}

inline void axpyF64_AVX2(double* dst, const double* src, double alpha, int n) {
  __m256d va = _mm256_set1_pd(alpha);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    __m256d vd = _mm256_loadu_pd(dst + i);
    __m256d vs = _mm256_loadu_pd(src + i);
    _mm256_storeu_pd(dst + i, _mm256_fmadd_pd(va, vs, vd));
  }
  for (; i < n; ++i) dst[i] += alpha * src[i];
}

// Cholesky (L L^T) solver for SPD matrix A [n x n] and RHS B [n x m] (in-place -> B holds X)
void solveCholeskySPD(const std::vector<double>& A, std::vector<double>& B, int n, int m) {
  std::vector<double> L(static_cast<size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double sum = A[static_cast<size_t>(i) * n + j];
      const double* li = &L[static_cast<size_t>(i) * n];
      const double* lj = &L[static_cast<size_t>(j) * n];
      __m256d vacc = _mm256_setzero_pd();
      int k = 0;
      for (; k + 4 <= j; k += 4) {
        vacc = _mm256_fmadd_pd(_mm256_loadu_pd(li + k), _mm256_loadu_pd(lj + k), vacc);
      }
      alignas(32) double tmp[4];
      _mm256_store_pd(tmp, vacc);
      sum -= (tmp[0] + tmp[1] + tmp[2] + tmp[3]);
      for (; k < j; ++k) sum -= li[k] * lj[k];
      if (i == j) {
        L[static_cast<size_t>(i) * n + j] = std::sqrt(std::max(sum, 1e-18));
      } else {
        L[static_cast<size_t>(i) * n + j] = sum / L[static_cast<size_t>(j) * n + j];
      }
    }
  }
  // Forward substitution: L * Z = B
  for (int i = 0; i < n; ++i) {
    double* bi = &B[static_cast<size_t>(i) * m];
    for (int k = 0; k < i; ++k) {
      double lik = L[static_cast<size_t>(i) * n + k];
      if (lik != 0.0) axpyF64_AVX2(bi, &B[static_cast<size_t>(k) * m], -lik, m);
    }
    double inv = 1.0 / L[static_cast<size_t>(i) * n + i];
    for (int c = 0; c < m; ++c) bi[c] *= inv;
  }
  // Back substitution: L^T * X = Z
  for (int i = n - 1; i >= 0; --i) {
    double inv = 1.0 / L[static_cast<size_t>(i) * n + i];
    double* bi = &B[static_cast<size_t>(i) * m];
    for (int c = 0; c < m; ++c) bi[c] *= inv;
    for (int k = 0; k < i; ++k) {
      double lik = L[static_cast<size_t>(i) * n + k];
      if (lik != 0.0) axpyF64_AVX2(&B[static_cast<size_t>(k) * m], bi, -lik, m);
    }
  }
}

// ---------------------------------------------------------------------------
// TZA v3 Writer
// ---------------------------------------------------------------------------
struct WriteEntry {
  std::string name;
  std::vector<int> dims;
  std::string layout;
  char dtype;
  uint64_t offset;
  uint64_t size;
};

void writePad(std::ofstream& f, size_t alignment = 64) {
  auto pos = static_cast<size_t>(f.tellp());
  size_t pad = ((pos + alignment - 1) / alignment) * alignment - pos;
  for (size_t i = 0; i < pad; ++i) f.put(0);
}

char dtypeChar(TensorDType dt) {
  switch (dt) {
    case TensorDType::Float32: return 'f';
    case TensorDType::Float16: return 'h';
    case TensorDType::Int8:    return 'b';
    case TensorDType::UInt8:   return 'B';
  }
  return 'f';
}

void saveTzaFile(const std::string& path, const std::vector<TzaTensor>& tensors) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Failed to open output TZA: " + path);

  uint16_t magic = 0x41D7;
  uint8_t maj = 3, min = 0;
  uint64_t tableOffset = 0;
  f.write(reinterpret_cast<char*>(&magic), 2);
  f.write(reinterpret_cast<char*>(&maj), 1);
  f.write(reinterpret_cast<char*>(&min), 1);
  f.write(reinterpret_cast<char*>(&tableOffset), 8);

  std::vector<WriteEntry> table;
  table.reserve(tensors.size());
  for (const auto& t : tensors) {
    writePad(f, 64);
    uint64_t off = static_cast<uint64_t>(f.tellp());
    f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    table.push_back({ t.name, t.dims, t.layout, dtypeChar(t.dtype), off, static_cast<uint64_t>(t.bytes.size()) });
  }

  writePad(f, 64);
  tableOffset = static_cast<uint64_t>(f.tellp());
  uint32_t numTensors = static_cast<uint32_t>(table.size());
  f.write(reinterpret_cast<char*>(&numTensors), 4);
  for (const auto& e : table) {
    uint16_t nlen = static_cast<uint16_t>(e.name.size());
    f.write(reinterpret_cast<char*>(&nlen), 2);
    f.write(e.name.data(), nlen);
    uint8_t nd = static_cast<uint8_t>(e.dims.size());
    f.write(reinterpret_cast<char*>(&nd), 1);
    for (int d : e.dims) {
      uint32_t ud = static_cast<uint32_t>(d);
      f.write(reinterpret_cast<char*>(&ud), 4);
    }
    f.write(e.layout.data(), nd);
    f.write(&e.dtype, 1);
    char comp = 0;
    f.write(&comp, 1);
    uint64_t off = e.offset, sz = e.size;
    f.write(reinterpret_cast<char*>(&off), 8);
    f.write(reinterpret_cast<char*>(&sz), 8);
  }
  f.seekp(4);
  f.write(reinterpret_cast<char*>(&tableOffset), 8);
}

TzaTensor makeF32Tensor(const std::string& name, const std::vector<float>& vals) {
  TzaTensor t;
  t.name = name;
  t.dims = { static_cast<int>(vals.size()) };
  t.layout = "x";
  t.dtype = TensorDType::Float32;
  t.bytes.resize(vals.size() * sizeof(float));
  std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
  return t;
}

TzaTensor makeF16Weight(const std::string& name, int OC, int IC, const std::vector<uint16_t>& vals) {
  TzaTensor t;
  t.name = name;
  t.dims = { OC, IC, 1, 1 };
  t.layout = "oihw";
  t.dtype = TensorDType::Float16;
  t.bytes.resize(vals.size() * sizeof(uint16_t));
  std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
  return t;
}

TzaTensor makeI8Weight(const std::string& name, int OC, int IC, int KH, int KW, const std::vector<int8_t>& vals) {
  TzaTensor t;
  t.name = name;
  t.dims = { OC, IC, KH, KW };
  t.layout = "oihw";
  t.dtype = TensorDType::Int8;
  t.bytes.resize(vals.size());
  std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
  return t;
}

// ---------------------------------------------------------------------------
// 2D Batch Tensor representations (B x H x W x C)
// ---------------------------------------------------------------------------
struct BatchU8 {
  int B = 0, H = 0, W = 0, C = 0;
  std::vector<uint8_t> data;
  uint8_t* pix(int b, int h, int w) { return &data[((static_cast<size_t>(b) * H + h) * W + w) * C]; }
  const uint8_t* pix(int b, int h, int w) const { return &data[((static_cast<size_t>(b) * H + h) * W + w) * C]; }
};

struct BatchF32 {
  int B = 0, H = 0, W = 0, C = 0;
  std::vector<float> data;
  float* pix(int b, int h, int w) { return &data[((static_cast<size_t>(b) * H + h) * W + w) * C]; }
  const float* pix(int b, int h, int w) const { return &data[((static_cast<size_t>(b) * H + h) * W + w) * C]; }
};

struct ConvLayer {
  int OC = 0, IC = 0, KH = 1, KW = 1;
  // Packed as [OC][KH*KW*IC] for fast AVX2 dot product against contiguous tap-gathered U8 patches!
  std::vector<int8_t> wPacked;
  std::vector<float> scale;
  std::vector<float> bias;
  float residualScale = 0.0f;
};

ConvLayer loadConvLayer(const TzaArchive& tza, const std::string& prefix) {
  const auto& w = tza.get(prefix + ".weight");
  const auto& s = tza.get(prefix + ".scale");
  const auto& b = tza.get(prefix + ".bias");
  ConvLayer c;
  c.OC = w.dims[0]; c.IC = w.dims[1]; c.KH = w.dims[2]; c.KW = w.dims[3];
  const int K = c.KH * c.KW;
  c.wPacked.resize(static_cast<size_t>(c.OC) * K * c.IC);
  const int8_t* src = w.asInt8();
  for (int oc = 0; oc < c.OC; ++oc) {
    for (int k = 0; k < K; ++k) {
      for (int ic = 0; ic < c.IC; ++ic) {
        c.wPacked[(static_cast<size_t>(oc) * K + k) * c.IC + ic] =
            src[(static_cast<size_t>(oc) * c.IC + ic) * K + k];
      }
    }
  }
  c.scale.assign(s.asFloat(), s.asFloat() + c.OC);
  c.bias.assign(b.asFloat(), b.asFloat() + c.OC);
  if (tza.has(prefix + ".residual_scale"))
    c.residualScale = tza.getScalarFloat(prefix + ".residual_scale", 1.0f);
  return c;
}

void storeConvLayer(const ConvLayer& c, const std::string& prefix, bool hasRes,
                    std::vector<TzaTensor>& out) {
  const int K = c.KH * c.KW;
  std::vector<int8_t> oihw(static_cast<size_t>(c.OC) * c.IC * K);
  for (int oc = 0; oc < c.OC; ++oc) {
    for (int ic = 0; ic < c.IC; ++ic) {
      for (int k = 0; k < K; ++k) {
        oihw[(static_cast<size_t>(oc) * c.IC + ic) * K + k] =
            c.wPacked[(static_cast<size_t>(oc) * K + k) * c.IC + ic];
      }
    }
  }
  out.push_back(makeI8Weight(prefix + ".weight", c.OC, c.IC, c.KH, c.KW, oihw));
  out.push_back(makeF32Tensor(prefix + ".scale", c.scale));
  out.push_back(makeF32Tensor(prefix + ".bias", c.bias));
  if (hasRes) out.push_back(makeF32Tensor(prefix + ".residual_scale", { c.residualScale }));
}

// ---------------------------------------------------------------------------
// Fast AVX2 + Multi-Threaded U-Net Forward Operators
// ---------------------------------------------------------------------------
BatchU8 runUpsampleAdd(const BatchU8& up, const BatchU8& skip) {
  BatchU8 out{ skip.B, skip.H, skip.W, skip.C,
               std::vector<uint8_t>(static_cast<size_t>(skip.B) * skip.H * skip.W * skip.C) };
  parallelFor(skip.B * skip.H, [&](int bh) {
    int b = bh / skip.H, h = bh % skip.H;
    int uh = h >> 1;
    for (int w = 0; w < skip.W; ++w) {
      const uint8_t* sp = skip.pix(b, h, w);
      const uint8_t* upP = up.pix(b, uh, w >> 1);
      uint8_t* dp = out.pix(b, h, w);
      int c = 0;
      for (; c + 32 <= skip.C; c += 32) {
        __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + c));
        __m256i vu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(upP + c));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + c), _mm256_adds_epu8(vs, vu));
      }
      for (; c < skip.C; ++c) dp[c] = static_cast<uint8_t>(std::min(255, int(sp[c]) + int(upP[c])));
    }
  });
  return out;
}

BatchU8 runMaxPool2x2(const BatchU8& src) {
  int oH = src.H >> 1, oW = src.W >> 1;
  BatchU8 out{ src.B, oH, oW, src.C,
               std::vector<uint8_t>(static_cast<size_t>(src.B) * oH * oW * src.C) };
  parallelFor(src.B * oH, [&](int bh) {
    int b = bh / oH, h = bh % oH;
    for (int w = 0; w < oW; ++w) {
      const uint8_t* p00 = src.pix(b, 2*h,   2*w);
      const uint8_t* p01 = src.pix(b, 2*h,   2*w+1);
      const uint8_t* p10 = src.pix(b, 2*h+1, 2*w);
      const uint8_t* p11 = src.pix(b, 2*h+1, 2*w+1);
      uint8_t* dp = out.pix(b, h, w);
      int c = 0;
      for (; c + 32 <= src.C; c += 32) {
        __m256i m0 = _mm256_max_epu8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p00 + c)),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p01 + c)));
        __m256i m1 = _mm256_max_epu8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p10 + c)),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p11 + c)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dp + c), _mm256_max_epu8(m0, m1));
      }
      for (; c < src.C; ++c) dp[c] = std::max({ p00[c], p01[c], p10[c], p11[c] });
    }
  });
  return out;
}

// Forward Conv3x3 or Conv1x1 with AVX2 dotU8I8; optionally outputs raw float32 pre-clamp activations
void runConvForward(const BatchU8& src, const ConvLayer& layer, const BatchU8* res,
                    BatchU8* outU8, BatchF32* outF32) {
  const int B = src.B, H = src.H, W = src.W, IC = layer.IC, OC = layer.OC;
  const int K = layer.KH * layer.KW;
  const int D = K * IC;
  if (outU8) {
    outU8->B = B; outU8->H = H; outU8->W = W; outU8->C = OC;
    outU8->data.resize(static_cast<size_t>(B) * H * W * OC);
  }
  if (outF32) {
    outF32->B = B; outF32->H = H; outF32->W = W; outF32->C = OC;
    outF32->data.resize(static_cast<size_t>(B) * H * W * OC);
  }

  parallelFor(B * H, [&](int bh) {
    int b = bh / H, h = bh % H;
    std::vector<uint8_t> patch(D, 0);
    for (int w = 0; w < W; ++w) {
      const uint8_t* xPtr = nullptr;
      if (K == 1) {
        xPtr = src.pix(b, h, w);
      } else {
        std::memset(patch.data(), 0, D);
        for (int kh = 0; kh < 3; ++kh) {
          int ih = h + kh - 1;
          if (ih < 0 || ih >= H) continue;
          for (int kw = 0; kw < 3; ++kw) {
            int iw = w + kw - 1;
            if (iw < 0 || iw >= W) continue;
            std::memcpy(patch.data() + (kh * 3 + kw) * IC, src.pix(b, ih, iw), IC);
          }
        }
        xPtr = patch.data();
      }
      const uint8_t* rPtr = res ? res->pix(b, h, w) : nullptr;
      uint8_t* dstU = outU8 ? outU8->pix(b, h, w) : nullptr;
      float*   dstF = outF32 ? outF32->pix(b, h, w) : nullptr;
      for (int oc = 0; oc < OC; ++oc) {
        int32_t acc = dotU8I8_AVX2(xPtr, &layer.wPacked[static_cast<size_t>(oc) * D], D);
        float v = static_cast<float>(acc) * layer.scale[oc] + layer.bias[oc];
        if (rPtr) v += static_cast<float>(rPtr[oc]) * layer.residualScale;
        if (dstF) dstF[oc] = v;
        if (dstU) dstU[oc] = static_cast<uint8_t>(std::clamp(roundEven(v), 0.0f, 255.0f));
      }
    }
  });
}

// Forward InputEmbed with arbitrary custom FP16 conv_a [midC x 26] & conv_b [newOC x midC] weights
BatchU8 runEmbedForwardCustomAB(const BatchF32& feIn, int midC,
                                const std::vector<uint16_t>& wAHalf,
                                const std::vector<float>& bAFloat,
                                int newOC, const std::vector<uint16_t>& wBHalf,
                                const std::vector<float>& bBFloat) {
  const int IC = feIn.C; // 26
  std::vector<float> wfA(static_cast<size_t>(midC) * IC);
  for (int i = 0; i < midC * IC; ++i) wfA[i] = halfToFloat(wAHalf[i]);

  std::vector<float> wfB(static_cast<size_t>(newOC) * midC);
  for (int i = 0; i < newOC * midC; ++i) wfB[i] = halfToFloat(wBHalf[i]);

  const int B = feIn.B, H = feIn.H, W = feIn.W;
  const int hH = H >> 1, hW = W >> 1;
  BatchU8 out{ B, hH, hW, newOC * 4,
               std::vector<uint8_t>(static_cast<size_t>(B) * hH * hW * newOC * 4) };

  parallelFor(B * hH, [&](int bh) {
    int b = bh / hH, hh = bh % hH;
    float mid[64];
    for (int hw = 0; hw < hW; ++hw) {
      uint8_t* dst = out.pix(b, hh, hw);
      for (int sub = 0; sub < 4; ++sub) {
        int h = hh * 2 + (sub >> 1);
        int w = hw * 2 + (sub & 1);
        const float* x = feIn.pix(b, h, w);
        for (int m = 0; m < midC; ++m) {
          float acc = bAFloat[m];
          const float* wr = &wfA[m * IC];
          for (int ic = 0; ic < IC; ++ic) acc += x[ic] * wr[ic];
          mid[m] = roundToHalf(std::max(acc, 0.0f));
        }
        for (int no = 0; no < newOC; ++no) {
          float acc = bBFloat[no];
          const float* wr = &wfB[no * midC];
          __m256 vacc = _mm256_setzero_ps();
          int m = 0;
          for (; m + 8 <= midC; m += 8) {
            vacc = _mm256_fmadd_ps(_mm256_loadu_ps(mid + m), _mm256_loadu_ps(wr + m), vacc);
          }
          alignas(32) float tmp[8];
          _mm256_store_ps(tmp, vacc);
          acc += (tmp[0] + tmp[1] + tmp[2] + tmp[3]) + (tmp[4] + tmp[5] + tmp[6] + tmp[7]);
          for (; m < midC; ++m) acc += mid[m] * wr[m];
          dst[no * 4 + sub] = static_cast<uint8_t>(std::clamp(roundEven(acc), 0.0f, 255.0f));
        }
      }
    }
  });
  return out;
}

// Forward InputEmbed with Teacher conv_a [64 x 26] & arbitrary custom FP16 conv_b [newOC x 64]
BatchU8 runEmbedForwardCustom(const BatchF32& feIn, const TzaArchive& tza,
                              int newOC, const std::vector<uint16_t>& wBHalf,
                              const std::vector<float>& bBFloat) {
  const auto& wA = tza.get("embed.conv_a.weight");
  const auto& bA = tza.get("embed.conv_a.bias");
  const int MC = wA.dims[0];
  std::vector<uint16_t> wAH(wA.asHalfBits(), wA.asHalfBits() + wA.numElements());
  std::vector<float> bAF(bA.asFloat(), bA.asFloat() + bA.numElements());
  return runEmbedForwardCustomAB(feIn, MC, wAH, bAF, newOC, wBHalf, bBFloat);
}

// Forward InputEmbed (FP16 conv_a + ReLU + sliced conv_b + round/clamp + 2x2 pixel-unshuffle)
BatchU8 runEmbedForward(const BatchF32& feIn, const TzaArchive& tza, const std::vector<int>& mcbKeep) {
  const auto& wB = tza.get("embed.conv_b.weight");
  const auto& bB = tza.get("embed.conv_b.bias");
  const int MC = wB.dims[1];
  const int newOC = static_cast<int>(mcbKeep.size());
  std::vector<uint16_t> subW(newOC * MC);
  std::vector<float> subB(newOC);
  for (int no = 0; no < newOC; ++no) {
    int oc = mcbKeep[no];
    std::memcpy(&subW[no * MC], &wB.asHalfBits()[oc * MC], MC * sizeof(uint16_t));
    subB[no] = bB.asFloat()[oc];
  }
  return runEmbedForwardCustom(feIn, tza, newOC, subW, subB);
}

// Exact Cyclic Jacobi Symmetric Eigensolver for small dense matrices (e.g. 32x32), sorted descending
void jacobiEigenSymmetric(const std::vector<double>& Ain, int n,
                          std::vector<double>& eigVals, std::vector<double>& eigVecs) {
  std::vector<double> A = Ain;
  eigVecs.assign(static_cast<size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) eigVecs[static_cast<size_t>(i) * n + i] = 1.0;

  for (int sweep = 0; sweep < 64; ++sweep) {
    double offDiag = 0.0;
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q)
        offDiag += A[static_cast<size_t>(p) * n + q] * A[static_cast<size_t>(p) * n + q];
    if (offDiag < 1e-24) break;

    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        double apq = A[static_cast<size_t>(p) * n + q];
        if (std::fabs(apq) < 1e-15) continue;
        double app = A[static_cast<size_t>(p) * n + p];
        double aqq = A[static_cast<size_t>(q) * n + q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        A[static_cast<size_t>(p) * n + p] = app - t * apq;
        A[static_cast<size_t>(q) * n + q] = aqq + t * apq;
        A[static_cast<size_t>(p) * n + q] = 0.0;
        A[static_cast<size_t>(q) * n + p] = 0.0;
        for (int r = 0; r < n; ++r) {
          if (r == p || r == q) continue;
          double arp = A[static_cast<size_t>(r) * n + p];
          double arq = A[static_cast<size_t>(r) * n + q];
          A[static_cast<size_t>(r) * n + p] = A[static_cast<size_t>(p) * n + r] = c * arp - s * arq;
          A[static_cast<size_t>(r) * n + q] = A[static_cast<size_t>(q) * n + r] = s * arp + c * arq;
        }
        for (int r = 0; r < n; ++r) {
          double vrp = eigVecs[static_cast<size_t>(r) * n + p];
          double vrq = eigVecs[static_cast<size_t>(r) * n + q];
          eigVecs[static_cast<size_t>(r) * n + p] = c * vrp - s * vrq;
          eigVecs[static_cast<size_t>(r) * n + q] = s * vrp + c * vrq;
        }
      }
    }
  }

  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return A[static_cast<size_t>(a) * n + a] > A[static_cast<size_t>(b) * n + b];
  });
  eigVals.resize(n);
  std::vector<double> sortedVecs(static_cast<size_t>(n) * n);
  for (int col = 0; col < n; ++col) {
    int srcCol = order[col];
    eigVals[col] = A[static_cast<size_t>(srcCol) * n + srcCol];
    for (int row = 0; row < n; ++row)
      sortedVecs[static_cast<size_t>(row) * n + col] = eigVecs[static_cast<size_t>(row) * n + srcCol];
  }
  eigVecs.swap(sortedVecs);
}

// Accumulates 32x32 pre-unshuffle channel Gram matrix M[c1, c2] = sum_{oc, tap, sub} W[oc, tap, 4*c1+sub] * W[oc, tap, 4*c2+sub]
void accumulateConsumerGram32(const TzaArchive& tza, const std::string& prefix,
                              double weight, std::vector<double>& M32) {
  const auto& w = tza.get(prefix + ".weight");
  const auto& s = tza.get(prefix + ".scale");
  const int OC = w.dims[0], IC = w.dims[1], K = w.dims[2] * w.dims[3];
  if (IC != 128) return;
  const int8_t* wp = w.asInt8();
  const float* sp  = s.asFloat();
  std::vector<double> local(32 * 32, 0.0);
  for (int oc = 0; oc < OC; ++oc) {
    double sc = sp[oc];
    for (int k = 0; k < K; ++k) {
      for (int sub = 0; sub < 4; ++sub) {
        double v[32];
        for (int c = 0; c < 32; ++c)
          v[c] = static_cast<double>(wp[(static_cast<size_t>(oc) * 128 + (c * 4 + sub)) * K + k]) * sc;
        for (int c1 = 0; c1 < 32; ++c1)
          for (int c2 = c1; c2 < 32; ++c2)
            local[c1 * 32 + c2] += v[c1] * v[c2];
      }
    }
  }
  double tr = 0.0;
  for (int c = 0; c < 32; ++c) tr += local[c * 32 + c];
  double norm = (tr > 1e-12) ? (weight / tr) : 0.0;
  for (int c1 = 0; c1 < 32; ++c1) {
    for (int c2 = c1; c2 < 32; ++c2) {
      double val = local[c1 * 32 + c2] * norm;
      M32[c1 * 32 + c2] += val;
      if (c1 != c2) M32[c2 * 32 + c1] += val;
    }
  }
}

struct DistilledEmbedB {
  std::vector<uint16_t> wHalf;    // [K x 64] FP16
  std::vector<float>    bFloat;   // [K] F32
  std::vector<double>   P;        // [K x 32] projection matrix on 32 Teacher mcb channels
  std::vector<double>   alpha;    // [K] shared amplitude scale (preserves exact skip0 + dec1 ratio in satAddU8!)
  std::vector<double>   betaSkip; // [K] offset for skip0 -> [4..124]
  std::vector<double>   betaDec1; // [K] offset for dec1  -> [4..124]
};

// Hybrid Exact-Sparse + Residual Reduced-Rank Regression (RRR) Distillation of embed.conv_b (64 -> K=16 FP16):
//   - Keeps top K_exact=12 sparse Teacher ReLU channels bit-exact (0% fit noise, 100% ReLU zero-gate sparsity
//     preserved for disocclusions OC=13, moving highlights OC=1,16, ghost rejection OC=27, albedo OC=22!)
//   - Compresses the remaining (32 - K_exact)=20 dropped channels (including Normal OC=11, SpecAlbedo OC=14, etc.)
//     into K_rrr = (K - K_exact) = 4 optimal Consumer-Metric RRR FP16 channels instead of discarding them!
DistilledEmbedB distillEmbedConvB_RRR(const BatchF32& feIn,
                                      const BatchU8& tDec1OutU,
                                      const TzaArchive& tza,
                                      const std::vector<int>& mcaKeep,
                                      const std::vector<int>& exactKeep,
                                      const std::vector<double>& chBoost32,
                                      int K,
                                      double ridgeLambda) {
  const auto& wA = tza.get("embed.conv_a.weight");
  const auto& bA = tza.get("embed.conv_a.bias");
  const auto& wB = tza.get("embed.conv_b.weight");
  const auto& bB = tza.get("embed.conv_b.bias");
  const int IC = wA.dims[1]; // 26
  const int MCt = wA.dims[0]; // 64 (Teacher)
  const int MC  = static_cast<int>(mcaKeep.size()); // 64 (Lite-A) or 32 (Lite-B)
  const int OC = wB.dims[0]; // 32
  const int Kexact = static_cast<int>(exactKeep.size());
  const int Krrr   = K - Kexact;

  std::vector<bool> isKept(OC, false);
  for (int c : exactKeep) isKept[c] = true;
  std::vector<int> dropIdx;
  for (int c = 0; c < OC; ++c) if (!isKept[c]) dropIdx.push_back(c);
  const int ND = static_cast<int>(dropIdx.size()); // 20 dropped channels

  std::vector<float> wfA(MCt * IC), bfA(MCt), wfB(OC * MCt), bfB(OC);
  for (int i = 0; i < MCt * IC; ++i) wfA[i] = halfToFloat(wA.asHalfBits()[i]);
  std::memcpy(bfA.data(), bA.asFloat(), MCt * sizeof(float));
  for (int i = 0; i < OC * MCt; ++i) wfB[i] = halfToFloat(wB.asHalfBits()[i]);
  std::memcpy(bfB.data(), bB.asFloat(), OC * sizeof(float));

  const size_t Npix = static_cast<size_t>(feIn.B) * feIn.H * feIn.W;
  std::vector<float> midAll(Npix * MC);
  std::vector<float> uDropAll(Npix * ND);
  std::vector<float> uExactAll(MC < MCt ? Npix * Kexact : 0);

  // 1. Compute exact post-ReLU FP16 Student mid[MC] and post-clamp Teacher u_T (from full MCt=64!)
  parallelFor(feIn.B * feIn.H, [&](int bh) {
    int b = bh / feIn.H, h = bh % feIn.H;
    float midT[64];
    for (int w = 0; w < feIn.W; ++w) {
      size_t pIdx = (static_cast<size_t>(b) * feIn.H + h) * feIn.W + w;
      const float* x = feIn.pix(b, h, w);
      float* mid = &midAll[pIdx * MC];
      float* uD  = &uDropAll[pIdx * ND];
      for (int m = 0; m < MCt; ++m) {
        float acc = bfA[m];
        const float* wr = &wfA[m * IC];
        for (int ic = 0; ic < IC; ++ic) acc += x[ic] * wr[ic];
        midT[m] = roundToHalf(std::max(acc, 0.0f));
      }
      for (int sm = 0; sm < MC; ++sm) mid[sm] = midT[mcaKeep[sm]];
      for (int d = 0; d < ND; ++d) {
        int oc = dropIdx[d];
        float acc = bfB[oc];
        const float* wr = &wfB[oc * MCt];
        for (int m = 0; m < MCt; ++m) acc += midT[m] * wr[m];
        uD[d] = std::clamp(roundEven(acc), 0.0f, 255.0f);
      }
      if (MC < MCt) {
        float* uE = &uExactAll[pIdx * Kexact];
        for (int je = 0; je < Kexact; ++je) {
          int oc = exactKeep[je];
          float acc = bfB[oc];
          const float* wr = &wfB[oc * MCt];
          for (int m = 0; m < MCt; ++m) acc += midT[m] * wr[m];
          uE[je] = acc; // pre-clamp logit target preserves exact ReLU zero-gate boundary!
        }
      }
    }
  });

  // 2. Full-rank linear projection u_hat [65 -> ND] on the dropped channels
  const int Dp = MC + 1;
  std::vector<double> Am(Dp * Dp, 0.0), Bm(Dp * ND, 0.0);
  {
    const int nTh = std::max(1, std::min(feIn.B, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::vector<double>> tA(nTh, std::vector<double>(Dp * Dp, 0.0));
    std::vector<std::vector<double>> tB(nTh, std::vector<double>(Dp * ND, 0.0));
    parallelFor(nTh, [&](int t) {
      size_t p0 = (Npix * t) / nTh, p1 = (Npix * (t + 1)) / nTh;
      std::vector<double> x(Dp), y(ND);
      for (size_t p = p0; p < p1; ++p) {
        const float* m = &midAll[p * MC];
        const float* u = &uDropAll[p * ND];
        for (int i = 0; i < MC; ++i) x[i] = m[i];
        x[MC] = 1.0;
        for (int c = 0; c < ND; ++c) y[c] = u[c];
        for (int i = 0; i < Dp; ++i) {
          if (x[i] == 0.0) continue;
          axpyF64_AVX2(&tA[t][i * Dp + i], &x[i], x[i], Dp - i);
          axpyF64_AVX2(&tB[t][i * ND], y.data(), x[i], ND);
        }
      }
    });
    for (int t = 0; t < nTh; ++t) {
      axpyF64_AVX2(Am.data(), tA[t].data(), 1.0, Dp * Dp);
      axpyF64_AVX2(Bm.data(), tB[t].data(), 1.0, Dp * ND);
    }
    for (int i = 0; i < Dp; ++i)
      for (int j = i + 1; j < Dp; ++j) Am[j * Dp + i] = Am[i * Dp + j];
  }
  double invNAm = 1.0 / std::max(Am[MC * Dp + MC], 1.0);
  double meanDiag = 0.0;
  for (int i = 0; i < MC; ++i)
    meanDiag += std::max(0.0, Am[i * Dp + i] - Am[MC * Dp + i] * Am[MC * Dp + i] * invNAm);
  meanDiag /= MC;
  std::vector<double> AmReg = Am, Wfull = Bm;
  for (int i = 0; i < MC; ++i) AmReg[i * Dp + i] += 1e-4 * std::max(meanDiag, 1.0);
  AmReg[MC * Dp + MC] += 1e-6;
  solveCholeskySPD(AmReg, Wfull, Dp, ND); // Wfull [65 x ND]

  // 3. Build joint ND x ND covariance Sigma on dropped channels
  std::vector<double> meanU(ND, 0.0), covU(ND * ND, 0.0);
  for (size_t p = 0; p < Npix; ++p) {
    const float* m = &midAll[p * MC];
    double uh[32];
    for (int c = 0; c < ND; ++c) {
      double s = Wfull[MC * ND + c];
      for (int i = 0; i < MC; ++i) s += m[i] * Wfull[i * ND + c];
      uh[c] = s;
      meanU[c] += s;
    }
    for (int c1 = 0; c1 < ND; ++c1)
      for (int c2 = c1; c2 < ND; ++c2)
        covU[c1 * ND + c2] += uh[c1] * uh[c2];
  }
  for (int c = 0; c < ND; ++c) meanU[c] /= Npix;
  for (int c1 = 0; c1 < ND; ++c1) {
    for (int c2 = c1; c2 < ND; ++c2) {
      covU[c1 * ND + c2] = covU[c1 * ND + c2] / Npix - meanU[c1] * meanU[c2];
      covU[c2 * ND + c1] = covU[c1 * ND + c2];
    }
  }

  const size_t Ndec1Pix = static_cast<size_t>(tDec1OutU.B) * tDec1OutU.H * tDec1OutU.W;
  const size_t Ndec1 = Ndec1Pix * 4;
  std::vector<double> meanD(ND, 0.0), covD(ND * ND, 0.0);
  for (size_t q = 0; q < Ndec1Pix; ++q) {
    const uint8_t* dp = &tDec1OutU.data[q * 128];
    for (int sub = 0; sub < 4; ++sub) {
      double dv[32];
      for (int c = 0; c < ND; ++c) { dv[c] = dp[dropIdx[c] * 4 + sub]; meanD[c] += dv[c]; }
      for (int c1 = 0; c1 < ND; ++c1)
        for (int c2 = c1; c2 < ND; ++c2)
          covD[c1 * ND + c2] += dv[c1] * dv[c2];
    }
  }
  for (int c = 0; c < ND; ++c) meanD[c] /= Ndec1;
  for (int c1 = 0; c1 < ND; ++c1) {
    for (int c2 = c1; c2 < ND; ++c2) {
      covD[c1 * ND + c2] = covD[c1 * ND + c2] / Ndec1 - meanD[c1] * meanD[c2];
      covD[c2 * ND + c1] = covD[c1 * ND + c2];
    }
  }

  std::vector<double> Sigma(ND * ND, 0.0);
  for (int i = 0; i < ND * ND; ++i) Sigma[i] = 0.70 * covU[i] + 0.30 * covD[i];

  // 4. Extract ND x ND submatrix of Downstream Consumer Metric M_cons
  std::vector<double> Mcons32(OC * OC, 0.0);
  accumulateConsumerGram32(tza, "enc0.spat_conv", 0.50, Mcons32);
  accumulateConsumerGram32(tza, "dec0.spat_conv", 0.35, Mcons32);
  accumulateConsumerGram32(tza, "dec1.expd_conv", 0.10, Mcons32);
  accumulateConsumerGram32(tza, "dec1.fe_conv",   0.05, Mcons32);
  std::vector<double> Mcons(ND * ND, 0.0);
  for (int c1 = 0; c1 < ND; ++c1)
    for (int c2 = 0; c2 < ND; ++c2) {
      int o1 = dropIdx[c1], o2 = dropIdx[c2];
      Mcons[c1 * ND + c2] = Mcons32[o1 * OC + o2] * std::sqrt(chBoost32[o1] * chBoost32[o2]);
    }

  // 5. Generalized SVD on dropped subspace: S = Sigma^{1/2} * Mcons * Sigma^{1/2}
  std::vector<double> sigVals, sigVecs;
  jacobiEigenSymmetric(Sigma, ND, sigVals, sigVecs);
  std::vector<double> sigHalf(ND * ND, 0.0), sigInvHalf(ND * ND, 0.0);
  for (int r = 0; r < ND; ++r) {
    for (int c = 0; c < ND; ++c) {
      double s1 = 0.0, s2 = 0.0;
      for (int k = 0; k < ND; ++k) {
        double lam = std::max(sigVals[k], 1e-3);
        double u_rk = sigVecs[r * ND + k], u_ck = sigVecs[c * ND + k];
        s1 += u_rk * std::sqrt(lam) * u_ck;
        s2 += u_rk * (1.0 / std::sqrt(lam)) * u_ck;
      }
      sigHalf[r * ND + c] = s1;
      sigInvHalf[r * ND + c] = s2;
    }
  }

  std::vector<double> tmpSM(ND * ND, 0.0), Smat(ND * ND, 0.0);
  for (int i = 0; i < ND; ++i)
    for (int j = 0; j < ND; ++j)
      for (int k = 0; k < ND; ++k)
        tmpSM[i * ND + j] += sigHalf[i * ND + k] * Mcons[k * ND + j];
  for (int i = 0; i < ND; ++i)
    for (int j = 0; j < ND; ++j)
      for (int k = 0; k < ND; ++k)
        Smat[i * ND + j] += tmpSM[i * ND + k] * sigHalf[k * ND + j];

  std::vector<double> sVals, sVecs;
  jacobiEigenSymmetric(Smat, ND, sVals, sVecs);
  double totS = 0.0, keptS = 0.0;
  for (int i = 0; i < ND; ++i) {
    double v = std::max(0.0, sVals[i]);
    totS += v;
    if (i < Krrr) keptS += v;
  }
  std::cout << "  Distilled embed.conv_b Hybrid (" << Kexact << " exact sparse + " << Krrr
            << " RRR residual from " << ND << " dropped ch; recovered "
            << std::fixed << std::setprecision(1) << (totS > 0.0 ? 100.0 * keptS / totS : 100.0)
            << "% of dropped energy)\n";

  // Build full [K x 32] projection matrix:
  //   Rows 0..Kexact-1 : exact unit vectors e_{exactKeep[j]} (alpha=1, beta=0 -> 100% bit-exact Teacher!)
  //   Rows Kexact..K-1 : RRR eigenvectors on dropped channels
  DistilledEmbedB res;
  res.P.assign(static_cast<size_t>(K) * OC, 0.0);
  res.alpha.assign(K, 1.0);
  res.betaSkip.assign(K, 0.0);
  res.betaDec1.assign(K, 0.0);
  res.wHalf.resize(static_cast<size_t>(K) * MC);
  res.bFloat.resize(K);

  for (int j = 0; j < Kexact; ++j) {
    int oc = exactKeep[j];
    res.P[j * OC + oc] = 1.0;
    if (MC == MCt) {
      std::memcpy(&res.wHalf[j * MC], &wB.asHalfBits()[oc * MC], MC * sizeof(uint16_t));
      res.bFloat[j] = bB.asFloat()[oc];
    }
  }
  if (MC < MCt && Kexact > 0) {
    // Re-fit Kexact sparse channels on the pruned MC=32 conv_a activations to recover dropped conv_a channels!
    std::vector<double> Be(Dp * Kexact, 0.0);
    const int nTh = std::max(1, std::min(feIn.B, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::vector<double>> tBe(nTh, std::vector<double>(Dp * Kexact, 0.0));
    parallelFor(nTh, [&](int t) {
      size_t p0 = (Npix * t) / nTh, p1 = (Npix * (t + 1)) / nTh;
      std::vector<double> x(Dp), y(Kexact);
      for (size_t p = p0; p < p1; ++p) {
        const float* m = &midAll[p * MC];
        const float* u = &uExactAll[p * Kexact];
        for (int i = 0; i < MC; ++i) x[i] = m[i];
        x[MC] = 1.0;
        for (int je = 0; je < Kexact; ++je) y[je] = u[je];
        for (int i = 0; i < Dp; ++i) {
          if (x[i] == 0.0) continue;
          axpyF64_AVX2(&tBe[t][i * Kexact], y.data(), x[i], Kexact);
        }
      }
    });
    for (int t = 0; t < nTh; ++t) axpyF64_AVX2(Be.data(), tBe[t].data(), 1.0, Dp * Kexact);
    std::vector<double> AmFit = Am;
    for (int i = 0; i < MC; ++i) AmFit[i * Dp + i] += ridgeLambda * std::max(meanDiag, 1.0);
    AmFit[MC * Dp + MC] += 1e-6;
    solveCholeskySPD(AmFit, Be, Dp, Kexact);
    for (int je = 0; je < Kexact; ++je) {
      double biasCorr = 0.0;
      for (int i = 0; i < MC; ++i) {
        double wi = Be[i * Kexact + je];
        uint16_t hBits = floatToHalf(static_cast<float>(wi));
        res.wHalf[je * MC + i] = hBits;
        double wf = halfToFloat(hBits);
        biasCorr += (Am[MC * Dp + i] * invNAm) * (wf - wi);
      }
      res.bFloat[je] = static_cast<float>(Be[MC * Kexact + je] - biasCorr);
    }
  }

  std::vector<double> Pdrop(static_cast<size_t>(Krrr) * ND, 0.0);
  for (int jr = 0; jr < Krrr; ++jr) {
    int j = Kexact + jr;
    for (int c = 0; c < ND; ++c) {
      double sum = 0.0;
      for (int r = 0; r < ND; ++r) sum += sVecs[r * ND + jr] * sigInvHalf[r * ND + c];
      Pdrop[jr * ND + c] = sum;
      res.P[j * OC + dropIdx[c]] = sum;
    }
  }

  const size_t strideSample = std::max<size_t>(1, Npix / 65536);
  const size_t strideDec1   = std::max<size_t>(1, Ndec1Pix / 16384);
  for (int jr = 0; jr < Krrr; ++jr) {
    int j = Kexact + jr;
    double m1 = 0.0; size_t cnt = 0;
    for (size_t p = 0; p < Npix; p += strideSample) {
      const float* u = &uDropAll[p * ND];
      double r = 0.0;
      for (int c = 0; c < ND; ++c) r += Pdrop[jr * ND + c] * u[c];
      m1 += r; cnt++;
    }
    m1 /= std::max<size_t>(cnt, 1);
    double m3 = 0.0;
    for (size_t p = 0; p < Npix; p += strideSample) {
      const float* u = &uDropAll[p * ND];
      double r = 0.0;
      for (int c = 0; c < ND; ++c) r += Pdrop[jr * ND + c] * u[c];
      double d = r - m1;
      m3 += d * d * d;
    }
    if (m3 < 0.0) {
      for (int c = 0; c < ND; ++c) {
        Pdrop[jr * ND + c] = -Pdrop[jr * ND + c];
        res.P[j * OC + dropIdx[c]] = Pdrop[jr * ND + c];
      }
    }

    std::vector<float> sampSkip, sampDec1;
    sampSkip.reserve(70000);
    sampDec1.reserve(70000);
    for (size_t p = 0; p < Npix; p += strideSample) {
      const float* u = &uDropAll[p * ND];
      double r = 0.0;
      for (int c = 0; c < ND; ++c) r += Pdrop[jr * ND + c] * u[c];
      sampSkip.push_back(static_cast<float>(r));
    }
    for (size_t q = 0; q < Ndec1Pix; q += strideDec1) {
      const uint8_t* dp = &tDec1OutU.data[q * 128];
      for (int sub = 0; sub < 4; ++sub) {
        double r = 0.0;
        for (int c = 0; c < ND; ++c) r += Pdrop[jr * ND + c] * dp[dropIdx[c] * 4 + sub];
        sampDec1.push_back(static_cast<float>(r));
      }
    }
    std::sort(sampSkip.begin(), sampSkip.end());
    std::sort(sampDec1.begin(), sampDec1.end());
    double qLoS = sampSkip[static_cast<size_t>(sampSkip.size() * 0.008)];
    double qHiS = sampSkip[static_cast<size_t>(sampSkip.size() * 0.994)];
    double qLoD = sampDec1[static_cast<size_t>(sampDec1.size() * 0.008)];
    double qHiD = sampDec1[static_cast<size_t>(sampDec1.size() * 0.994)];
    double spanS = std::max(qHiS - qLoS, 1e-4);
    double spanD = std::max(qHiD - qLoD, 1e-4);
    double alpha = std::min({ 236.0 / (spanS + spanD), 148.0 / spanS, 148.0 / spanD });
    res.alpha[j]    = alpha;
    res.betaSkip[j] = 2.0 - alpha * qLoS;
    res.betaDec1[j] = 2.0 - alpha * qLoD;
  }

  // Fit only the Krrr residual channels [Krrr x 64 FP16 + Krrr F32] from midAll[64]
  if (Krrr > 0) {
    std::vector<double> Bt(Dp * Krrr, 0.0);
    const int nTh = std::max(1, std::min(feIn.B, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::vector<double>> tB(nTh, std::vector<double>(Dp * Krrr, 0.0));
    parallelFor(nTh, [&](int t) {
      size_t p0 = (Npix * t) / nTh, p1 = (Npix * (t + 1)) / nTh;
      std::vector<double> x(Dp), y(Krrr);
      for (size_t p = p0; p < p1; ++p) {
        const float* m = &midAll[p * MC];
        const float* u = &uDropAll[p * ND];
        for (int i = 0; i < MC; ++i) x[i] = m[i];
        x[MC] = 1.0;
        for (int jr = 0; jr < Krrr; ++jr) {
          int j = Kexact + jr;
          double r = 0.0;
          for (int c = 0; c < ND; ++c) r += Pdrop[jr * ND + c] * u[c];
          y[jr] = std::clamp(res.alpha[j] * r + res.betaSkip[j], 1.0, 152.0);
        }
        for (int i = 0; i < Dp; ++i) {
          if (x[i] == 0.0) continue;
          axpyF64_AVX2(&tB[t][i * Krrr], y.data(), x[i], Krrr);
        }
      }
    });
    for (int t = 0; t < nTh; ++t) axpyF64_AVX2(Bt.data(), tB[t].data(), 1.0, Dp * Krrr);

    std::vector<double> AmFit = Am;
    for (int i = 0; i < MC; ++i) AmFit[i * Dp + i] += ridgeLambda * std::max(meanDiag, 1.0);
    AmFit[MC * Dp + MC] += 1e-6;
    solveCholeskySPD(AmFit, Bt, Dp, Krrr);

    for (int jr = 0; jr < Krrr; ++jr) {
      int j = Kexact + jr;
      double biasCorr = 0.0;
      for (int i = 0; i < MC; ++i) {
        double wi = Bt[i * Krrr + jr];
        uint16_t hBits = floatToHalf(static_cast<float>(wi));
        res.wHalf[j * MC + i] = hBits;
        double wf = halfToFloat(hBits);
        biasCorr += (Am[MC * Dp + i] * invNAm) * (wf - wi);
      }
      res.bFloat[j] = static_cast<float>(Bt[MC * Krrr + jr] - biasCorr);
    }
  }
  return res;
}

// Projects a 128-channel unshuffled Teacher F32 activation tensor [B, H, W, 128] into the 64-channel
// distilled RRR basis [B, H, W, 4*K] so dec1.spat_conv / dec1.proj_conv align 1:1 with sSkip0 in dec_add0!
BatchF32 projectTeacherUnshuffled128(const BatchF32& tIn, const DistilledEmbedB& emb, int K) {
  BatchF32 out{ tIn.B, tIn.H, tIn.W, K * 4,
                std::vector<float>(static_cast<size_t>(tIn.B) * tIn.H * tIn.W * K * 4) };
  const size_t N = static_cast<size_t>(tIn.B) * tIn.H * tIn.W;
  parallelFor(static_cast<int>(N), [&](int idx) {
    const float* sp = &tIn.data[static_cast<size_t>(idx) * 128];
    float* dp = &out.data[static_cast<size_t>(idx) * (K * 4)];
    for (int sub = 0; sub < 4; ++sub) {
      double u[32];
      for (int c = 0; c < 32; ++c) u[c] = std::clamp(static_cast<double>(sp[c * 4 + sub]), 0.0, 255.0);
      for (int j = 0; j < K; ++j) {
        double r = 0.0;
        for (int c = 0; c < 32; ++c) r += emb.P[j * 32 + c] * u[c];
        dp[j * 4 + sub] = static_cast<float>(std::clamp(emb.alpha[j] * r + emb.betaDec1[j], 0.0, 255.0));
      }
    }
  });
  return out;
}

inline float puForwardRaw(float y) {
  constexpr float a = 1.41283765e+03f, b = 1.64593172e+00f, c = 4.31384981e-01f;
  constexpr float d = -2.94139609e-03f, e = 1.92653254e-01f, f = 6.26026094e-03f, g = 9.98620152e-01f;
  constexpr float y0 = 1.57945760e-06f, y1 = 3.22087631e-02f;
  if (y <= y0) return a * y;
  if (y <= y1) return b * std::pow(y, c) + d;
  return e * std::log(y + f) + g;
}

// Exact OIDN 3 E3M4 quantization/dequantization (fe_conv outputs 32.0 * logit!)
inline uint32_t floatToE3M4ByteHost(float v) {
  float mag = std::min(std::fabs(v), 1984.0f);
  uint32_t bits = 0;
  std::memcpy(&bits, &mag, 4);
  int rawExp = static_cast<int>((bits >> 23) & 0xFFu) - 131;
  uint32_t shift = static_cast<uint32_t>(std::clamp(rawExp, 0, 6));
  uint32_t invBits = (127u - shift) << 23;
  float invPow2 = 0.0f;
  std::memcpy(&invPow2, &invBits, 4);
  uint32_t code = (shift << 4) + static_cast<uint32_t>(roundEven(mag * invPow2));
  uint32_t signBit = (v < 0.0f) ? 0x80u : 0u;
  return (code & 0x7Fu) | signBit;
}

inline float e3m4ByteToFloatHost(uint32_t byteCode) {
  uint32_t expBits = (byteCode >> 4) & 7u;
  uint32_t mantBits = byteCode & 15u;
  uint32_t mag = (expBits > 0u) ? ((16u + mantBits) << (expBits - 1u)) : mantBits;
  float x = static_cast<float>(mag) * (1.0f / 32.0f);
  return ((byteCode & 0x80u) != 0u) ? -x : x;
}

inline float quantizeDecodeE3M4(float rawScaled32) {
  return e3m4ByteToFloatHost(floatToE3M4ByteHost(rawScaled32));
}

inline float oidnSigmoidHost(float x) {
  return 1.0f / (1.0f + std::exp(-std::clamp(x, -20.0f, 20.0f)));
}

// ---------------------------------------------------------------------------
// Diverse 2D Procedural Synthetic Temporal Scene + Multi-Step Recurrent Rollout
// (ZERO external/DXR data! Matches disocclusion.hlsl: ch13 = 1.0 valid, 0.0 disoccluded)
// ---------------------------------------------------------------------------
struct SyntheticPixelScene {
  float baseAmbientLin[3]; // diffuse/sky ambient illumination (never 0 on lit walls!)
  float directLin[3];      // direct light subject to soft shadow penumbra (vis in [0..1])
  float staleLin[3];       // background radiance behind disoccluded foreground objects
  // Coherent moving specular highlight / moving shadow parameters (on static histValid=1 surfaces!)
  float specPeakLin[3];    // moving specular lobe peak HDR radiance (0 if diffuse)
  float hlStartX, hlStartY, hlVelX, hlVelY, hlRadius;
  float shNormX, shNormY, shPos0, shVel, shInvWidth; // moving soft shadow plane across patch
  bool  hasMovingHighlight;
  bool  hasMovingShadow;
  int   pxX, pxY;
  float dalb[3], salb[3], nrm[3], rgh;
  float histValid;   // 1.0 = valid tracked history, 0.0 = disoccluded / first frame!
  float depthSlope;  // (rawDepth - min3x3Depth) / rawDepth
  float subX, subY, spd1, spd64;
  float expScale;
  float noiseMult, fireflyProb;
  int   targetAge;   // 0 = first-frame, 1, 3, 7, or 20 (converged steady-state!)
};

inline void evalSceneCleanAndVis(const SyntheticPixelScene& px, int step,
                                 float cleanOut[3], float& shadowVisOut) {
  const float t = static_cast<float>(std::min(step, px.targetAge));
  float vis = 1.0f;
  if (px.hasMovingShadow) {
    float sd = (px.pxX * px.shNormX + px.pxY * px.shNormY) - (px.shPos0 + px.shVel * t);
    vis = std::clamp(0.5f + 0.5f * sd * px.shInvWidth, 0.0f, 1.0f);
    // Smoothstep penumbra profile
    vis = vis * vis * (3.0f - 2.0f * vis);
  }
  shadowVisOut = vis;

  float hl = 0.0f;
  if (px.hasMovingHighlight) {
    float dx = (float(px.pxX) - (px.hlStartX + px.hlVelX * t)) / px.hlRadius;
    float dy = (float(px.pxY) - (px.hlStartY + px.hlVelY * t)) / px.hlRadius;
    float r2 = dx * dx + dy * dy;
    if (r2 < 9.0f) hl = std::exp(-1.5f * r2);
  }

  for (int c = 0; c < 3; ++c) {
    cleanOut[c] = std::max(0.002f, px.baseAmbientLin[c] + vis * px.directLin[c] + hl * px.specPeakLin[c]);
  }
}

std::vector<SyntheticPixelScene> buildSyntheticScenes(int numPatches, int H, int W, uint32_t seed) {
  std::vector<SyntheticPixelScene> scenes(static_cast<size_t>(numPatches) * H * W);

  parallelFor(numPatches, [&](int b) {
    std::mt19937 rng(seed + static_cast<uint32_t>(b) * 7919u);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    std::normal_distribution<float> N01(0.0f, 1.0f);

    const int slot = b % 12;
    const int targetAge = (slot == 0) ? 0 : ((slot == 1) ? 1 : ((slot == 2) ? 3 : ((slot <= 4) ? 7 : 20)));
    bool isFirstFrame = (targetAge == 0);
    int  sppRegime    = b % 4;
    float noiseMult   = (sppRegime == 0) ? 0.95f : ((sppRegime == 1) ? 0.55f : ((sppRegime == 2) ? 0.28f : 0.08f));
    float fireflyProb = (sppRegime <= 1) ? 0.018f : 0.003f;
    // Most patches static (speed=0) so moving reflections & moving shadows happen on static geometry!
    float baseSpeed   = (b % 6 <= 3) ? 0.0f : ((b % 6 == 4) ? 0.4f : 8.0f);
    float scalePhase  = (b % 3 == 0) ? (2.0f / 3.0f) : ((b % 3 == 1) ? 1.0f : 0.5f);
    float jx = U(rng) - 0.5f, jy = U(rng) - 0.5f;
    float expScale = std::pow(2.0f, (U(rng) - 0.5f) * 2.6f);
    float bgSlope  = (U(rng) < 0.5f) ? 0.0f : (0.001f + 0.008f * U(rng));

    // Patch-level soft shadow (stationary penumbra OR moving soft shadow across static wall!)
    bool patchHasShadow = (b % 3 != 0); // 2/3 of patches have soft shadow penumbra
    bool shadowMoves    = patchHasShadow && (b % 2 == 1);
    float shAngle = U(rng) * 6.2831853f;
    float shNX = std::cos(shAngle), shNY = std::sin(shAngle);
    float shVel = shadowMoves ? ((0.6f + 1.8f * U(rng)) * (U(rng) < 0.5f ? 1.0f : -1.0f)) : 0.0f;
    float shCenterT = (0.3f + 0.4f * U(rng)) * (W * std::fabs(shNX) + H * std::fabs(shNY)) * 0.5f;
    float shPos0 = shCenterT - shVel * float(std::max(targetAge, 1)) * 0.6f;
    float shInvW = 1.0f / (4.0f + 14.0f * U(rng)); // 4..18 px soft penumbra width!

    struct Shape {
      int type;
      float cx, cy, rx, ry;
      float dalb[3], salb[3], nrm[3], rgh, ambRad[3], dirRad[3], slope;
      bool metal, disocc, hasMovHl;
      float hlX0, hlY0, hlVX, hlVY, hlRad, hlPeak[3];
    };
    std::vector<Shape> shapes(4);
    for (auto& s : shapes) {
      s.type = (U(rng) < 0.45f) ? 0 : 1; // slightly favor curved spheres/ellipses!
      s.cx = U(rng) * W; s.cy = U(rng) * H;
      s.rx = 8.0f + U(rng) * (W * 0.36f);
      s.ry = 8.0f + U(rng) * (H * 0.36f);
      s.metal = (U(rng) < 0.45f);
      for (int c = 0; c < 3; ++c) {
        s.dalb[c] = s.metal ? (U(rng) * 0.10f) : (0.05f + 0.90f * U(rng));
        s.salb[c] = s.metal ? (0.55f + 0.43f * U(rng)) : (U(rng) < 0.3f ? 0.08f : 0.04f);
      }
      float nx = N01(rng), ny = N01(rng), nz = N01(rng);
      float nl = std::max(1e-4f, std::sqrt(nx*nx + ny*ny + nz*nz));
      s.nrm[0] = nx/nl; s.nrm[1] = ny/nl; s.nrm[2] = nz/nl;
      s.rgh = s.metal ? (0.01f + 0.30f * U(rng)) : (0.20f + 0.80f * U(rng));
      bool emissiveShape = (!s.metal && U(rng) < 0.18f); // bright emissive / sunlit shape testing halo/bloom stopping!
      float lit = emissiveShape ? (6.0f + 16.0f * U(rng)) : std::exp((U(rng) - 0.3f) * 2.6f);
      float ambFrac = emissiveShape ? 1.0f : (0.22f + 0.35f * U(rng));
      for (int c = 0; c < 3; ++c) {
        float tot = std::max(0.01f, (s.dalb[c] + s.salb[c]) * lit);
        s.ambRad[c] = tot * ambFrac;
        s.dirRad[c] = tot * (1.0f - ambFrac);
      }
      bool isSilhouette = (U(rng) < 0.40f); // 60% of shapes have continuous depth (pure Albedo/Normal/Contact edges, depthSlope ~ 0!)
      s.slope = (U(rng) < 0.5f) ? 0.0f : (0.001f + 0.008f * U(rng));
      s.disocc = isSilhouette && (U(rng) < 0.30f);
      // Store whether edge has depth discontinuity in type bit (type |= 2 if silhouette)
      if (isSilhouette) s.type |= 2;
      // Coherent moving specular reflection on static low-roughness / glossy shapes (histValid == 1.0!)
      s.hasMovHl = !s.disocc && (s.metal || s.rgh < 0.35f) && (U(rng) < 0.75f);
      s.hlRad = 2.2f + 5.5f * U(rng);
      float vx = (1.0f + 2.8f * U(rng)) * (U(rng) < 0.5f ? 1.0f : -1.0f);
      float vy = (0.6f + 2.2f * U(rng)) * (U(rng) < 0.5f ? 1.0f : -1.0f);
      s.hlVX = vx; s.hlVY = vy;
      // Position trajectory so at step == targetAge, BOTH old trail & new lobe lie inside the shape!
      float endX = s.cx + (U(rng) - 0.5f) * s.rx * 0.7f;
      float endY = s.cy + (U(rng) - 0.5f) * s.ry * 0.7f;
      s.hlX0 = endX - vx * float(std::max(targetAge, 1));
      s.hlY0 = endY - vy * float(std::max(targetAge, 1));
      float peakMag = 2.5f + 16.0f * U(rng); // bright HDR reflected sun / studio light / reflected object!
      for (int c = 0; c < 3; ++c) s.hlPeak[c] = peakMag * (0.65f + 0.35f * s.salb[c]);
    }

    // Include plenty of bright neutral/white diffuse walls (like BackWall alb~0.77) as well as colored walls!
    bool whiteWallBg = (b % 3 == 0);
    float bgDalb[3] = {
      whiteWallBg ? (0.65f + 0.28f * U(rng)) : (0.1f + 0.85f * U(rng)),
      whiteWallBg ? (0.65f + 0.28f * U(rng)) : (0.1f + 0.85f * U(rng)),
      whiteWallBg ? (0.65f + 0.28f * U(rng)) : (0.1f + 0.85f * U(rng))
    };
    bool flatWallBg = (b % 2 == 0) || whiteWallBg;
    float bgNrm[3] = { 0.0f, 0.0f, 1.0f };
    int axisMode = b % 6;
    if (axisMode == 0)      { bgNrm[0] =  1.0f; bgNrm[1] =  0.0f; bgNrm[2] =  0.0f; }
    else if (axisMode == 1) { bgNrm[0] = -1.0f; bgNrm[1] =  0.0f; bgNrm[2] =  0.0f; }
    else if (axisMode == 2) { bgNrm[0] =  0.0f; bgNrm[1] =  1.0f; bgNrm[2] =  0.0f; }
    else if (axisMode == 3) { bgNrm[0] =  0.0f; bgNrm[1] = -1.0f; bgNrm[2] =  0.0f; }
    else if (axisMode == 4) { bgNrm[0] =  0.0f; bgNrm[1] =  0.0f; bgNrm[2] =  1.0f; }
    else                    { bgNrm[0] =  0.0f; bgNrm[1] =  0.0f; bgNrm[2] = -1.0f; }
    float bgLit = std::exp((U(rng) - 0.30f) * 2.2f);
    float bgAmbFrac = 0.25f + 0.35f * U(rng);
    // Concave architectural corner / pure Albedo boundary across background (CONTINUOUS depth -> depthSlope unchanged!):
    // Simulates Cornell wall-floor corners (e.g. red/green wall meeting white floor, or bright lit albedo next to dark shadow/albedo)
    bool hasCornerSplit = (b % 4 != 0); // 75% of patches have a zero-depthSlope Albedo / Normal / Lighting corner!
    float splitAng = U(rng) * 6.2831853f;
    float splitNX = std::cos(splitAng), splitNY = std::sin(splitAng);
    float splitOff = (0.30f + 0.40f * U(rng)) * (W * std::fabs(splitNX) + H * std::fabs(splitNY));
    if (splitNX < 0.0f && splitNY < 0.0f) splitOff = -splitOff;
    float bgDalb2[3] = { 0.04f + 0.88f * U(rng), 0.04f + 0.88f * U(rng), 0.04f + 0.88f * U(rng) };
    // High lighting contrast across the continuous-depth corner (e.g. bright floor/cube next to shadowed wall/pedestal!)
    float bgLit2 = bgLit * ((U(rng) < 0.5f) ? (0.08f + 0.25f * U(rng)) : (2.2f + 4.0f * U(rng)));
    bool cornerChangesNormal = (U(rng) < 0.65f); // 65% 90-deg wall-floor normal corner, 35% coplanar pure-Albedo edge!
    float bgNrm2[3] = { bgNrm[1], bgNrm[2], bgNrm[0] }; // orthogonal 90-degree wall/floor normal!

    for (int h = 0; h < H; ++h) {
      for (int w = 0; w < W; ++w) {
        auto& px = scenes[(static_cast<size_t>(b) * H + h) * W + w];
        px.pxX = w; px.pxY = h;
        bool side2 = hasCornerSplit && ((w * splitNX + h * splitNY) > splitOff);
        float chk = flatWallBg ? 1.0f : ((((h >> 3) + (w >> 3)) & 1) ? 1.0f : 0.65f);
        float grad = flatWallBg ? (0.92f + 0.16f * (float(w) / W)) : (0.75f + 0.5f * (float(w) / W));
        const float* useDalb = side2 ? bgDalb2 : bgDalb;
        const float* useNrm  = (side2 && cornerChangesNormal) ? bgNrm2 : bgNrm;
        float useLit = side2 ? bgLit2 : bgLit;
        for (int c = 0; c < 3; ++c) {
          px.dalb[c] = std::clamp(useDalb[c] * chk, 0.02f, 0.98f);
          px.salb[c] = 0.04f;
          float tot = std::max(0.005f, px.dalb[c] * useLit * grad);
          px.baseAmbientLin[c] = tot * bgAmbFrac;
          px.directLin[c]      = tot * (1.0f - bgAmbFrac);
          px.staleLin[c]       = tot;
          px.specPeakLin[c]    = 0.0f;
        }
        px.nrm[0] = useNrm[0]; px.nrm[1] = useNrm[1]; px.nrm[2] = useNrm[2];
        px.rgh = 0.75f;
        px.histValid = isFirstFrame ? 0.0f : 1.0f;
        px.depthSlope = bgSlope;
        px.hasMovingShadow = patchHasShadow;
        px.shNormX = shNX; px.shNormY = shNY; px.shPos0 = shPos0; px.shVel = shVel; px.shInvWidth = shInvW;
        px.hasMovingHighlight = false;
        px.hlStartX = px.hlStartY = px.hlVelX = px.hlVelY = 0.0f; px.hlRadius = 4.0f;

        for (const auto& s : shapes) {
          const int geomType = (s.type & 1);
          const bool isSil   = ((s.type & 2) != 0);
          float dx = (w - s.cx) / s.rx;
          float dy = (h - s.cy) / s.ry;
          bool inside = (geomType == 0) ? (std::fabs(dx) < 1.0f && std::fabs(dy) < 1.0f)
                                        : (dx*dx + dy*dy < 1.0f);
          bool onEdge = (geomType == 0) ? (std::fabs(dx) < 1.08f && std::fabs(dy) < 1.08f && !inside)
                                        : (dx*dx + dy*dy < 1.15f && !inside);
          if (onEdge && isSil) {
            px.depthSlope = std::max(px.depthSlope, 0.08f + 0.35f * U(rng));
            if (!isFirstFrame && s.disocc) px.histValid = 0.0f;
          }
          if (inside) {
            for (int c = 0; c < 3; ++c) {
              px.staleLin[c] = px.baseAmbientLin[c] + px.directLin[c];
              px.dalb[c] = s.dalb[c]; px.salb[c] = s.salb[c];
              px.baseAmbientLin[c] = s.ambRad[c];
              px.directLin[c]      = s.dirRad[c];
            }
            if (geomType == 1) {
              float nz = std::sqrt(std::max(0.02f, 1.0f - dx*dx - dy*dy));
              px.nrm[0] = dx; px.nrm[1] = dy; px.nrm[2] = nz;
              float shade = std::max(0.15f, 0.5f * dx + 0.5f * dy + 0.7f * nz);
              for (int c = 0; c < 3; ++c) {
                px.baseAmbientLin[c] = s.ambRad[c] * shade;
                px.directLin[c]      = s.dirRad[c] * shade;
              }
              if (isSil) px.depthSlope = 0.002f + 0.03f * (1.0f - nz);
            } else {
              for (int c = 0; c < 3; ++c) px.nrm[c] = s.nrm[c];
              if (isSil) px.depthSlope = s.slope;
            }
            px.rgh = s.rgh;
            px.hasMovingHighlight = s.hasMovHl;
            if (s.hasMovHl) {
              px.hlStartX = s.hlX0; px.hlStartY = s.hlY0;
              px.hlVelX   = s.hlVX; px.hlVelY   = s.hlVY;
              px.hlRadius = s.hlRad;
              for (int c = 0; c < 3; ++c) px.specPeakLin[c] = s.hlPeak[c];
            }
            if (!isFirstFrame && s.disocc) {
              px.histValid = 0.0f;
            }
          }
        }

        float wSrcF = (float(w) + 0.5f) * scalePhase + jx;
        float hSrcF = (float(h) + 0.5f) * scalePhase + jy;
        float speed = std::max(0.0f, baseSpeed + (baseSpeed > 0.0f ? 0.15f * std::fabs(N01(rng)) : 0.0f));
        px.subX  = wSrcF - std::floor(wSrcF);
        px.subY  = hSrcF - std::floor(hSrcF);
        px.spd1  = std::clamp(speed, 0.0f, 1.0f);
        px.spd64 = std::clamp(speed / 64.0f, 0.0f, 1.0f);
        px.expScale = expScale;
        px.noiseMult = noiseMult;
        px.fireflyProb = fireflyProb;
        px.targetAge = targetAge;
      }
    }
  });
  return scenes;
}

void sampleSyntheticFrame(const std::vector<SyntheticPixelScene>& scenes,
                          const std::vector<float>& prevLinState,
                          const std::vector<float>& hidState,
                          BatchF32& fe,
                          std::vector<float>& currNoisyLinOut,
                          std::vector<float>& currCleanLinOut,
                          int currStep,
                          uint32_t frameSeed) {
  const int B = fe.B, H = fe.H, W = fe.W;
  const float puNormScale = 1.0f / puForwardRaw(65504.0f);
  currNoisyLinOut.resize(static_cast<size_t>(B) * H * W * 3);
  currCleanLinOut.resize(static_cast<size_t>(B) * H * W * 3);

  parallelFor(B, [&](int b) {
    std::mt19937 rng(frameSeed + static_cast<uint32_t>(b) * 104729u);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    std::normal_distribution<float> N01(0.0f, 1.0f);

    for (int h = 0; h < H; ++h) {
      for (int w = 0; w < W; ++w) {
        size_t pIdx = (static_cast<size_t>(b) * H + h) * W + w;
        const auto& px = scenes[pIdx];
        bool first = (currStep == 0) || (px.targetAge == 0);

        float cleanLin[3], vis = 1.0f;
        evalSceneCleanAndVis(px, currStep, cleanLin, vis);
        for (int c = 0; c < 3; ++c) currCleanLinOut[pIdx * 3 + c] = cleanLin[c];

        // Realistic 1spp Monte Carlo penumbra Bernoulli shadow ray + indirect bounce noise + fireflies!
        bool shadowRayHit = (U(rng) < vis);
        float directSampleFactor = (vis > 1e-4f) ? (shadowRayHit ? 1.0f : 0.0f) : 0.0f;
        bool firefly = (U(rng) < px.fireflyProb);
        float spikeMag = firefly ? (2.5f + 28.0f * U(rng)) : 0.0f;
        float spikeTint[3] = {
          spikeMag * (0.4f + 0.8f * U(rng)),
          spikeMag * (0.3f + 0.8f * U(rng)),
          spikeMag * (0.1f + 0.9f * U(rng))
        };
        float noisyPu[3];
        for (int c = 0; c < 3; ++c) {
          float ambNoisy = std::max(0.0f, px.baseAmbientLin[c] * (1.0f + px.noiseMult * N01(rng)));
          float dirPart  = px.directLin[c] * directSampleFactor * (1.0f + 0.25f * px.noiseMult * N01(rng));
          float specPart = std::max(0.0f, (cleanLin[c] - (px.baseAmbientLin[c] + vis * px.directLin[c])) *
                                          (1.0f + 0.35f * px.noiseMult * N01(rng)));
          float lin = std::max(0.0f, ambNoisy + std::max(0.0f, dirPart) + specPart + spikeTint[c]);
          currNoisyLinOut[pIdx * 3 + c] = lin;
          noisyPu[c] = puForwardRaw(std::min(lin * px.expScale, 65504.0f)) * puNormScale;
        }

        float prevPu[3] = { 0.0f, 0.0f, 0.0f };
        float hid[4]    = { 0.0f, 0.0f, 0.0f, 0.0f };
        float hValid    = first ? 0.0f : px.histValid;
        if (!first) {
          for (int c = 0; c < 3; ++c) {
            float plin = (px.histValid < 0.5f) ? px.staleLin[c] : prevLinState[pIdx * 3 + c];
            prevPu[c] = puForwardRaw(std::min(std::max(0.0f, plin) * px.expScale, 65504.0f)) * puNormScale;
          }
          for (int c = 0; c < 4; ++c) hid[c] = hidState[pIdx * 4 + c];
        }

        float* dst = fe.pix(b, h, w);
        dst[ 0] = roundToHalf(noisyPu[0]); dst[ 1] = roundToHalf(noisyPu[1]); dst[ 2] = roundToHalf(noisyPu[2]);
        dst[ 3] = roundToHalf(px.dalb[0]); dst[ 4] = roundToHalf(px.dalb[1]); dst[ 5] = roundToHalf(px.dalb[2]);
        dst[ 6] = roundToHalf(px.salb[0]); dst[ 7] = roundToHalf(px.salb[1]); dst[ 8] = roundToHalf(px.salb[2]);
        dst[ 9] = roundToHalf(px.nrm[0] * 0.5f + 0.5f);
        dst[10] = roundToHalf(px.nrm[1] * 0.5f + 0.5f);
        dst[11] = roundToHalf(px.nrm[2] * 0.5f + 0.5f);
        dst[12] = roundToHalf(px.rgh);
        dst[13] = roundToHalf(hValid);
        dst[14] = roundToHalf(px.depthSlope);
        dst[15] = roundToHalf(px.subX);
        dst[16] = roundToHalf(px.subY);
        dst[17] = roundToHalf(px.spd1);
        dst[18] = roundToHalf(px.spd64);
        dst[19] = roundToHalf(prevPu[0]);  dst[20] = roundToHalf(prevPu[1]);  dst[21] = roundToHalf(prevPu[2]);
        dst[22] = roundToHalf(hid[0]);     dst[23] = roundToHalf(hid[1]);
        dst[24] = roundToHalf(hid[2]);     dst[25] = roundToHalf(hid[3]);
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Activation-Weighted Taylor Importance Scoring
// ---------------------------------------------------------------------------
std::vector<double> computeActivationRMS2(const BatchU8& t) {
  std::vector<double> sum2(t.C, 0.0);
  const size_t N = static_cast<size_t>(t.B) * t.H * t.W;
  for (size_t i = 0; i < N; ++i) {
    const uint8_t* p = &t.data[i * t.C];
    for (int c = 0; c < t.C; ++c) {
      double v = p[c];
      sum2[c] += v * v;
    }
  }
  for (int c = 0; c < t.C; ++c) sum2[c] /= std::max<size_t>(N, 1);
  return sum2;
}

void addConsumerWeightEnergy(const TzaArchive& tza, const std::string& prefix,
                             std::vector<double>& inEnergy) {
  const auto& w = tza.get(prefix + ".weight");
  const auto& s = tza.get(prefix + ".scale");
  const int OC = w.dims[0], IC = w.dims[1], K = w.dims[2] * w.dims[3];
  const int8_t* wp = w.asInt8();
  const float* sp = s.asFloat();
  for (int oc = 0; oc < OC; ++oc) {
    double sc = sp[oc];
    for (int ic = 0; ic < IC; ++ic) {
      double sum = 0.0;
      const int8_t* p = wp + (static_cast<size_t>(oc) * IC + ic) * K;
      for (int k = 0; k < K; ++k) {
        double v = static_cast<double>(p[k]) * sc;
        sum += v * v;
      }
      inEnergy[ic] += sum;
    }
  }
}

std::vector<int> selectTopK(const std::vector<double>& score, int K, const std::string& label) {
  std::vector<int> idx(score.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](int a, int b) { return score[a] > score[b]; });
  idx.resize(K);
  std::sort(idx.begin(), idx.end());
  double total = 0.0, kept = 0.0;
  for (double v : score) total += v;
  for (int i : idx) kept += score[i];
  std::cout << "  Group " << std::setw(10) << std::left << label
            << ": " << score.size() << " -> " << K
            << "  (activation-weighted energy retained: "
            << std::fixed << std::setprecision(1)
            << (total > 0.0 ? 100.0 * kept / total : 100.0) << "%)\n";
  return idx;
}

std::vector<int> identityRange(int n) {
  std::vector<int> v(n);
  std::iota(v.begin(), v.end(), 0);
  return v;
}

std::vector<int> expandUnshuffle(const std::vector<int>& mcbKeep) {
  std::vector<int> mcKeep;
  mcKeep.reserve(mcbKeep.size() * 4);
  for (int c : mcbKeep)
    for (int g = 0; g < 4; ++g) mcKeep.push_back(c * 4 + g);
  return mcKeep;
}

// ---------------------------------------------------------------------------
// AVX2 + Multi-Threaded Joint Spatial-Tap / Pointwise Ridge Distillation
// Fits Student ConvLayer weights (W, scale, bias) so:
//   W * x_student + b  ~=  Y_teacher[:, outKeep] (- res_student * resScale)
// ---------------------------------------------------------------------------
ConvLayer distillConvLayerAVX2(const BatchU8& srcStudent,
                               const BatchF32& targetTeacher,
                               const std::vector<int>& outKeep,
                               int KH, int KW,
                               const BatchU8* resStudent, float resScale,
                               bool hasReluClamp,
                               double ridgeLambda,
                               const std::string& label,
                               const BatchF32* edgeGuideFullRes = nullptr) {
  const int B = srcStudent.B, H = srcStudent.H, W = srcStudent.W, IC = srcStudent.C;
  const int K = KH * KW;
  const int D = K * IC;
  const int Dp = D + 1; // +1 bias column
  const int newOC = static_cast<int>(outKeep.size());
  const int guideScale = (edgeGuideFullRes && H > 0) ? std::max(1, edgeGuideFullRes->H / H) : 1;

  const int numThreads = std::max(1, std::min(B, static_cast<int>(std::thread::hardware_concurrency())));
  std::vector<std::vector<double>> threadA(numThreads, std::vector<double>(static_cast<size_t>(Dp) * Dp, 0.0));
  std::vector<std::vector<double>> threadB(numThreads, std::vector<double>(static_cast<size_t>(Dp) * newOC, 0.0));
  std::vector<double> threadRef2(numThreads, 0.0);

  // Accumulate Gram matrix A = X^T X and cross-covariance B = X^T Y across all pixels in parallel with AVX2 FMA
  std::vector<std::thread> workers;
  workers.reserve(numThreads);
  for (int t = 0; t < numThreads; ++t) {
    int b0 = (B * t) / numThreads;
    int b1 = (B * (t + 1)) / numThreads;
    workers.emplace_back([&, t, b0, b1]() {
      auto& A = threadA[t];
      auto& Bmat = threadB[t];
      double ref2 = 0.0;
      std::vector<double> x(Dp, 0.0);
      std::vector<double> y(newOC, 0.0);
      for (int b = b0; b < b1; ++b) {
        // For 3x3 convs on small synthetic patches, skip the 1-pixel artificial patch boundary so zero-padding
        // artifacts (12%-44% of small patch pixels, vs 0.3% on real 1080p images) never bias 3x3 weights!
        const int hStart = (K > 1 && H > 4) ? 1 : 0;
        const int hEnd   = (K > 1 && H > 4) ? (H - 1) : H;
        const int wStart = (K > 1 && W > 4) ? 1 : 0;
        const int wEnd   = (K > 1 && W > 4) ? (W - 1) : W;
        for (int h = hStart; h < hEnd; ++h) {
          for (int w = wStart; w < wEnd; ++w) {
            if (K == 1) {
              const uint8_t* sp = srcStudent.pix(b, h, w);
              for (int ic = 0; ic < IC; ++ic) x[ic] = static_cast<double>(sp[ic]);
            } else {
              std::fill(x.begin(), x.begin() + D, 0.0);
              for (int kh = 0; kh < 3; ++kh) {
                int ih = h + kh - 1;
                if (ih < 0 || ih >= H) continue;
                for (int kw = 0; kw < 3; ++kw) {
                  int iw = w + kw - 1;
                  if (iw < 0 || iw >= W) continue;
                  const uint8_t* sp = srcStudent.pix(b, ih, iw);
                  double* xd = x.data() + (kh * 3 + kw) * IC;
                  for (int ic = 0; ic < IC; ++ic) xd[ic] = static_cast<double>(sp[ic]);
                }
              }
            }
            x[D] = 1.0;

            const float* tp = targetTeacher.pix(b, h, w);
            const uint8_t* rp = resStudent ? resStudent->pix(b, h, w) : nullptr;
            if (!hasReluClamp && (newOC == 40 || newOC == 56 || newOC == 120)) {
              // fe_conv outputs E3M4-scaled (32x) softmax & sigmoid logits for 4 subpixels (sub = 0..3):
              //   newOC == 40  (enc4b L4): featC = 10 -> ch 0..8 (3x3 softmax), ch 9 ( unused/pad or no coarse )
              //   newOC == 56  (dec3/2/1): featC = 14 -> ch 0..8 (3x3 softmax), ch 9..12 (2x2 upsample), ch 13 (pyrBlend)
              //   newOC == 120 (dec0 L0) : featC = 30 -> + temporal ch 14..29
              const int featC = newOC / 4;
              for (int sub = 0; sub < 4; ++sub) {
                double f[30];
                for (int c = 0; c < featC; ++c) f[c] = static_cast<double>(tp[c * 4 + sub]);
                auto centerSoftmax = [&](int c0, int len, double lim) {
                  double m = 0.0;
                  for (int k = 0; k < len; ++k) m += f[c0 + k];
                  m /= len;
                  for (int k = 0; k < len; ++k) f[c0 + k] = std::clamp(f[c0 + k] - m, -lim, lim);
                };
                centerSoftmax(0, 9, 256.0);  // 3x3 fine OutputFilter softmax
                if (featC >= 14) {
                  centerSoftmax(9, 4, 256.0);  // 2x2 coarse upsample softmax
                  f[13] = std::clamp(f[13], -224.0, 224.0); // pyrBlend sigmoid (controls L1..L4 bloom!)
                } else if (featC == 10) {
                  f[9] = std::clamp(f[9], -224.0, 224.0);
                }
                if (featC == 30) {
                  for (int c = 14; c <= 19; ++c) f[c] = std::clamp(f[c], -224.0, 224.0);
                  centerSoftmax(20, 9, 256.0);
                  f[29] = std::clamp(f[29], -224.0, 224.0);
                }
                for (int c = 0; c < featC; ++c) {
                  y[c * 4 + sub] = f[c];
                  ref2 += f[c] * f[c];
                }
              }
            } else {
              for (int no = 0; no < newOC; ++no) {
                double yt = static_cast<double>(tp[outKeep[no]]);
                if (hasReluClamp) yt = std::clamp(yt, -32.0, 255.0);
                if (rp) yt -= static_cast<double>(rp[no]) * resScale;
                y[no] = yt;
                ref2 += yt * yt;
              }
            }

            // For fe_conv (edge-stopping filter & pyramid blend prediction), emphasize G-Buffer Albedo /
            // SpecAlbedo / Normal / Depth edges 3.5x so coarse pyramid levels L1..L4 never bloom across Albedo edges!
            double pixW = 1.0;
            if (edgeGuideFullRes && !hasReluClamp) {
              int gh = std::min(h * guideScale, edgeGuideFullRes->H - 1);
              int gw = std::min(w * guideScale, edgeGuideFullRes->W - 1);
              int gh0 = std::max(0, gh - guideScale), gh1 = std::min(edgeGuideFullRes->H - 1, gh + guideScale);
              int gw0 = std::max(0, gw - guideScale), gw1 = std::min(edgeGuideFullRes->W - 1, gw + guideScale);
              const float* c0 = edgeGuideFullRes->pix(b, gh, gw);
              const float* cx0 = edgeGuideFullRes->pix(b, gh, gw0);
              const float* cx1 = edgeGuideFullRes->pix(b, gh, gw1);
              const float* cy0 = edgeGuideFullRes->pix(b, gh0, gw);
              const float* cy1 = edgeGuideFullRes->pix(b, gh1, gw);
              double albJump = 0.0, nrmJump = 0.0;
              for (int k = 3; k < 9; ++k) { // dalb (3..5) + salb (6..8)
                albJump = std::max({ albJump, std::fabs(double(c0[k]) - cx0[k]), std::fabs(double(c0[k]) - cx1[k]),
                                              std::fabs(double(c0[k]) - cy0[k]), std::fabs(double(c0[k]) - cy1[k]) });
              }
              for (int k = 9; k < 12; ++k) { // normal (9..11)
                nrmJump = std::max({ nrmJump, std::fabs(double(c0[k]) - cx0[k]), std::fabs(double(c0[k]) - cx1[k]),
                                              std::fabs(double(c0[k]) - cy0[k]), std::fabs(double(c0[k]) - cy1[k]) });
              }
              if (albJump > 0.08 || nrmJump > 0.08 || c0[14] > 0.03f) {
                pixW = 3.5;
              }
              if (c0[13] < 0.5f) {
                // Disoccluded pixel (moving object uncovering background): strongly enforce Teacher's
                // histGate/histWgt -> 0.0 rejection so stale object history NEVER ghosts onto the uncovered surface!
                pixW = std::max(pixW, 5.0);
              }
            }

            // Symmetric upper-triangle Gram update (2x fewer FMAs!) + full RHS update via AVX2
            for (int i = 0; i < Dp; ++i) {
              double xi = x[i] * pixW;
              if (xi == 0.0) continue;
              axpyF64_AVX2(&A[static_cast<size_t>(i) * Dp + i], &x[i], xi, Dp - i);
              axpyF64_AVX2(&Bmat[static_cast<size_t>(i) * newOC], y.data(), xi, newOC);
            }
          }
        }
      }
      threadRef2[t] = ref2;
    });
  }
  for (auto& th : workers) th.join();

  // Reduce thread-local Gram & RHS matrices and mirror upper triangle -> lower triangle
  std::vector<double> A(static_cast<size_t>(Dp) * Dp, 0.0);
  std::vector<double> Bmat(static_cast<size_t>(Dp) * newOC, 0.0);
  double totalRef2 = 0.0;
  for (int t = 0; t < numThreads; ++t) {
    totalRef2 += threadRef2[t];
    axpyF64_AVX2(A.data(), threadA[t].data(), 1.0, Dp * Dp);
    axpyF64_AVX2(Bmat.data(), threadB[t].data(), 1.0, Dp * newOC);
  }
  for (int i = 0; i < Dp; ++i)
    for (int j = i + 1; j < Dp; ++j)
      A[static_cast<size_t>(j) * Dp + i] = A[static_cast<size_t>(i) * Dp + j];

  // Adaptive ridge regularization scaled to mean CENTERED variance (subtracting DC mean A[D,i]^2 / A[D,D]
  // so shifted non-zero-mean activations are NEVER 100x over-regularized!)
  double invNReg = 1.0 / std::max(A[static_cast<size_t>(D) * Dp + D], 1.0);
  double meanCenteredDiag = 0.0;
  for (int i = 0; i < D; ++i) {
    double sumXi = A[static_cast<size_t>(D) * Dp + i];
    double cDiag = std::max(0.0, A[static_cast<size_t>(i) * Dp + i] - sumXi * sumXi * invNReg);
    meanCenteredDiag += cDiag;
  }
  meanCenteredDiag /= std::max(D, 1);
  double reg = ridgeLambda * std::max(meanCenteredDiag, 1.0);
  for (int i = 0; i < D; ++i) A[static_cast<size_t>(i) * Dp + i] += reg;
  A[static_cast<size_t>(D) * Dp + D] += 1e-6;

  // Solve SPD system via AVX2 Cholesky
  solveCholeskySPD(A, Bmat, Dp, newOC); // Bmat now holds [Dp x newOC] = [W^T; b^T]

  // Re-quantize fitted weights per output channel to symmetric INT8 [-127, 127]
  ConvLayer out;
  out.OC = newOC; out.IC = IC; out.KH = KH; out.KW = KW;
  out.residualScale = resScale;
  out.wPacked.resize(static_cast<size_t>(newOC) * D);
  out.scale.resize(newOC);
  out.bias.resize(newOC);

  for (int no = 0; no < newOC; ++no) {
    double maxAbs = 0.0;
    for (int i = 0; i < D; ++i)
      maxAbs = std::max(maxAbs, std::fabs(Bmat[static_cast<size_t>(i) * newOC + no]));
    // Optimal Gram-weighted INT8 clipping scale search (minimizes sum_i A[i,i] * (q_i*s - w_i)^2)
    double bestScale = (maxAbs > 1e-12) ? (maxAbs / 127.0) : 1e-6;
    if (maxAbs > 1e-12) {
      double bestErr = 1e300;
      for (int step = 0; step <= 12; ++step) {
        double alpha = 1.0 - 0.02 * step; // test [1.00, 0.98, ..., 0.76]
        double candScale = (maxAbs * alpha) / 127.0;
        double invCand = 1.0 / candScale;
        double err = 0.0;
        for (int i = 0; i < D; ++i) {
          double wi = Bmat[static_cast<size_t>(i) * newOC + no];
          long qi = std::clamp(std::lround(wi * invCand), -127L, 127L);
          double diff = static_cast<double>(qi) * candScale - wi;
          err += A[static_cast<size_t>(i) * Dp + i] * diff * diff;
        }
        if (err < bestErr) {
          bestErr = err;
          bestScale = candScale;
        }
      }
    }
    double invScale = 1.0 / bestScale;
    out.scale[no] = static_cast<float>(bestScale);
    out.bias[no]  = static_cast<float>(Bmat[static_cast<size_t>(D) * newOC + no]);
    // Adjust bias for mean residual quantization error: b_adj = b - sum_i E[x_i] * (q_i*s - w_i)
    // Note: A[D, i] / A[D, D] == E[x_i]!
    double invN = 1.0 / std::max(A[static_cast<size_t>(D) * Dp + D], 1.0);
    double biasCorr = 0.0;
    for (int i = 0; i < D; ++i) {
      double wi = Bmat[static_cast<size_t>(i) * newOC + no];
      long q = std::clamp(std::lround(wi * invScale), -127L, 127L);
      out.wPacked[static_cast<size_t>(no) * D + i] = static_cast<int8_t>(q);
      double meanXi = A[static_cast<size_t>(D) * Dp + i] * invN;
      biasCorr += meanXi * (static_cast<double>(q) * bestScale - wi);
    }
    out.bias[no] = static_cast<float>(Bmat[static_cast<size_t>(D) * newOC + no] - biasCorr);
  }

  // Measure exact post-quantization relative RMSE on interior pixels (excluding 1px artificial patch border for 3x3)
  BatchF32 stuOut;
  runConvForward(srcStudent, out, resStudent, nullptr, &stuOut);
  double err2 = 0.0, ref2 = 0.0;
  const int eh0 = (K > 1 && H > 4) ? 1 : 0, eh1 = (K > 1 && H > 4) ? (H - 1) : H;
  const int ew0 = (K > 1 && W > 4) ? 1 : 0, ew1 = (K > 1 && W > 4) ? (W - 1) : W;
  for (int b = 0; b < B; ++b) {
  for (int h = eh0; h < eh1; ++h) {
  for (int w = ew0; w < ew1; ++w) {
    size_t i = (static_cast<size_t>(b) * H + h) * W + w;
    const float* tp = &targetTeacher.data[i * targetTeacher.C];
    const float* sp = &stuOut.data[i * newOC];
    if (!hasReluClamp && (newOC == 40 || newOC == 56 || newOC == 120)) {
      const int featC = newOC / 4;
      for (int sub = 0; sub < 4; ++sub) {
        double f[30];
        for (int c = 0; c < featC; ++c) f[c] = static_cast<double>(tp[c * 4 + sub]);
        auto centerSoftmax = [&](int c0, int len, double lim) {
          double m = 0.0;
          for (int k = 0; k < len; ++k) m += f[c0 + k];
          m /= len;
          for (int k = 0; k < len; ++k) f[c0 + k] = std::clamp(f[c0 + k] - m, -lim, lim);
        };
        centerSoftmax(0, 9, 256.0);
        if (featC >= 14) {
          centerSoftmax(9, 4, 256.0);
          f[13] = std::clamp(f[13], -224.0, 224.0);
        } else if (featC == 10) {
          f[9] = std::clamp(f[9], -224.0, 224.0);
        }
        if (featC == 30) {
          for (int c = 14; c <= 19; ++c) f[c] = std::clamp(f[c], -224.0, 224.0);
          centerSoftmax(20, 9, 256.0);
          f[29] = std::clamp(f[29], -224.0, 224.0);
        }
        for (int c = 0; c < featC; ++c) {
          double d = static_cast<double>(sp[c * 4 + sub]) - f[c];
          err2 += d * d;
          ref2 += f[c] * f[c];
        }
      }
    } else {
      for (int no = 0; no < newOC; ++no) {
        double yt = tp[outKeep[no]];
        double ys = sp[no];
        if (hasReluClamp) {
          yt = std::clamp(yt, 0.0, 255.0);
          ys = std::clamp(ys, 0.0, 255.0);
        }
        double d = ys - yt;
        err2 += d * d;
        ref2 += yt * yt;
      }
    }
  }
  }
  }
  double relRmse = (ref2 > 1e-12) ? std::sqrt(err2 / ref2) : 0.0;
  std::cout << "  Distilled " << std::setw(16) << std::left << label
            << " [" << std::setw(3) << IC << "->" << std::setw(3) << newOC
            << ", " << KH << "x" << KW << "]  post-quant relRMSE = "
            << std::fixed << std::setprecision(1) << (relRmse * 100.0) << "%\n";
  return out;
}

} // namespace

int main(int argc, char** argv) {
  std::string inPath  = "third_party/oidn/weights/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza";
  std::string outPath = "";
  std::string preset  = "lite-a";
  int numPatches = 96;
  int patchSize  = 64;
  double ridgeLambda = 0.003;
  int targetMca  = 64;
  int targetMcb  = 16;
  int targetEc0  = 64;
  int targetEc1  = 96;
  int targetEc2  = 128;
  int targetDc0  = 64;
  int targetD0m  = 128;
  int kExactOpt  = -1;
  bool distillMcb = true;
  bool distillAll = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--preset" && i + 1 < argc) {
      preset = argv[++i];
      if (preset == "lite-b" || preset == "lite_b") {
        targetMca = 32; targetMcb = 16;
        targetEc0 = 48; targetEc1 = 64; targetEc2 = 96;
        targetDc0 = 64; targetD0m = 128;
      } else {
        targetMca = 64; targetMcb = 16;
        targetEc0 = 64; targetEc1 = 96; targetEc2 = 128;
        targetDc0 = 64; targetD0m = 128;
      }
    }
    else if (a == "--in" && i + 1 < argc) inPath = argv[++i];
    else if (a == "--out" && i + 1 < argc) outPath = argv[++i];
    else if (a == "--patches" && i + 1 < argc) numPatches = std::stoi(argv[++i]);
    else if (a == "--size" && i + 1 < argc) patchSize = std::stoi(argv[++i]);
    else if (a == "--lambda" && i + 1 < argc) ridgeLambda = std::stod(argv[++i]);
    else if (a == "--mca" && i + 1 < argc) targetMca = std::stoi(argv[++i]);
    else if (a == "--mcb" && i + 1 < argc) targetMcb = std::stoi(argv[++i]);
    else if (a == "--ec0" && i + 1 < argc) targetEc0 = std::stoi(argv[++i]);
    else if (a == "--ec1" && i + 1 < argc) targetEc1 = std::stoi(argv[++i]);
    else if (a == "--ec2" && i + 1 < argc) targetEc2 = std::stoi(argv[++i]);
    else if (a == "--dc0" && i + 1 < argc) targetDc0 = std::stoi(argv[++i]);
    else if (a == "--d0m" && i + 1 < argc) targetD0m = std::stoi(argv[++i]);
    else if (a == "--k-exact" && i + 1 < argc) kExactOpt = std::stoi(argv[++i]);
    else if (a == "--slice-mcb") distillMcb = false;
    else if (a == "--distill-all") distillAll = true;
    else if (a == "--help") {
      std::cout << "Usage: distill_lite_tza [--preset lite-a|lite-b] [--in teacher.tza] [--out student.tza] "
                   "[--patches 96] [--size 64] [--lambda 0.003]\n";
      return 0;
    }
  }
  if (outPath.empty()) {
    outPath = (preset == "lite-b" || preset == "lite_b")
        ? "third_party/oidn/weights/rtvtdu_lite_b_i8.tza"
        : "third_party/oidn/weights/rtvtdu_lite_a_i8.tza";
  }
  const bool isLiteB = (targetMca < 64 || targetEc1 < 96 || targetEc2 < 128);

  auto tStart = std::chrono::steady_clock::now();
  std::cout << "Loading teacher: " << inPath << "\n";
  TzaArchive tza = loadTzaFile(inPath);

  std::cout << "Generating " << numPatches << " synthetic " << patchSize << "x" << patchSize
            << " temporal patches + 21-step Teacher E3M4 recurrent rollout (AVX2 + "
            << std::thread::hardware_concurrency() << " threads)...\n";
  auto scenes = buildSyntheticScenes(numPatches, patchSize, patchSize, 2027u);
  BatchF32 synIn{ numPatches, patchSize, patchSize, 26,
                  std::vector<float>(static_cast<size_t>(numPatches) * patchSize * patchSize * 26, 0.0f) };
  std::vector<float> prevLinState(static_cast<size_t>(numPatches) * patchSize * patchSize * 3, 0.0f);
  std::vector<float> hidState(static_cast<size_t>(numPatches) * patchSize * patchSize * 4, 0.0f);
  std::vector<float> currNoisyLin, currCleanLin;

  // -------------------------------------------------------------------------
  // 1. Run 4-Step Teacher Temporal Rollout (t=0,1,2 warmup -> t=3 targets)
  //    using exact E3M4 (/32) decode + input_pyramid.hlsl recurrent update!
  // -------------------------------------------------------------------------
  auto tT0 = std::chrono::steady_clock::now();
  const float accumScale = tza.getScalarFloat("accum_scale", 0.96875f);

  // Preload Teacher conv layers once (avoids repacking weights across rollout steps)
  const ConvLayer lEnc0Spat = loadConvLayer(tza, "enc0.spat_conv");
  const ConvLayer lEnc0Expd = loadConvLayer(tza, "enc0.expd_conv");
  const ConvLayer lEnc0Proj = loadConvLayer(tza, "enc0.proj_conv");
  const ConvLayer lEnc1Spat = loadConvLayer(tza, "enc1.spat_conv");
  const ConvLayer lEnc1Expd = loadConvLayer(tza, "enc1.expd_conv");
  const ConvLayer lEnc1Proj = loadConvLayer(tza, "enc1.proj_conv");
  const ConvLayer lEnc2Spat = loadConvLayer(tza, "enc2.spat_conv");
  const ConvLayer lEnc2Expd = loadConvLayer(tza, "enc2.expd_conv");
  const ConvLayer lEnc2Proj = loadConvLayer(tza, "enc2.proj_conv");
  const ConvLayer lEnc3Spat = loadConvLayer(tza, "enc3.spat_conv");
  const ConvLayer lEnc3Expd = loadConvLayer(tza, "enc3.expd_conv");
  const ConvLayer lEnc3Proj = loadConvLayer(tza, "enc3.proj_conv");
  const ConvLayer lEnc4a    = loadConvLayer(tza, "enc4a.spat_conv");
  const ConvLayer lEnc4b    = loadConvLayer(tza, "enc4b.spat_conv");
  const ConvLayer lEnc4bFe  = loadConvLayer(tza, "enc4b.fe_conv");
  const ConvLayer lDec3Spat = loadConvLayer(tza, "dec3.spat_conv");
  const ConvLayer lDec3Expd = loadConvLayer(tza, "dec3.expd_conv");
  const ConvLayer lDec3Proj = loadConvLayer(tza, "dec3.proj_conv");
  const ConvLayer lDec3Fe   = loadConvLayer(tza, "dec3.fe_conv");
  const ConvLayer lDec2Spat = loadConvLayer(tza, "dec2.spat_conv");
  const ConvLayer lDec2Expd = loadConvLayer(tza, "dec2.expd_conv");
  const ConvLayer lDec2Proj = loadConvLayer(tza, "dec2.proj_conv");
  const ConvLayer lDec2Fe   = loadConvLayer(tza, "dec2.fe_conv");
  const ConvLayer lDec1Spat = loadConvLayer(tza, "dec1.spat_conv");
  const ConvLayer lDec1Expd = loadConvLayer(tza, "dec1.expd_conv");
  const ConvLayer lDec1Proj = loadConvLayer(tza, "dec1.proj_conv");
  const ConvLayer lDec1Fe   = loadConvLayer(tza, "dec1.fe_conv");
  const ConvLayer lDec0Spat = loadConvLayer(tza, "dec0.spat_conv");
  const ConvLayer lDec0Expd = loadConvLayer(tza, "dec0.expd_conv");
  const ConvLayer lDec0Fe   = loadConvLayer(tza, "dec0.fe_conv");

  BatchU8  tSkip0, tEnc0SpatU, tEnc0ExpdU, tEnc0ProjU;
  BatchU8  tEnc1ExpdU, tEnc1ProjU, tEnc2ExpdU, tEnc2ProjU, tEnc4bU;
  BatchU8  tDec3SpatU, tDec3ExpdU, tDec3OutU;
  BatchF32 tEnc0SpatF, tEnc0ExpdF, tEnc0ProjF;
  BatchF32 tEnc1SpatF, tEnc1ExpdF, tEnc1ProjF;
  BatchF32 tEnc2SpatF, tEnc2ExpdF, tEnc2ProjF;
  BatchF32 tEnc3SpatF, tEnc4bF;
  BatchF32 tEnc4bFeF, tDec3SpatF, tDec3ExpdF, tDec3OutF, tDec3FeF;
  BatchU8  tDec2SpatU, tDec2ExpdU, tDec2OutU;
  BatchF32 tDec2SpatF, tDec2ExpdF, tDec2OutF, tDec2FeF;
  BatchU8  tDec1SpatU, tDec1ExpdU, tDec1OutU;
  BatchF32 tDec1SpatF, tDec1ExpdF, tDec1OutF, tDec1FeF;
  BatchU8  tDec0SpatU, tDec0ExpdU;
  BatchF32 tDec0SpatF, tDec0ExpdF, tDec0FeF;

  constexpr int kRolloutSteps = 21; // t=0..20 lifecycle (patches freeze once reaching targetAge in {0,1,3,7,20})
  for (int step = 0; step < kRolloutSteps; ++step) {
    const bool finalStep = (step == kRolloutSteps - 1);
    sampleSyntheticFrame(scenes, prevLinState, hidState, synIn, currNoisyLin, currCleanLin,
                         step, 20270u + static_cast<uint32_t>(step) * 997u);

    tSkip0 = runEmbedForward(synIn, tza, identityRange(32));
    runConvForward(tSkip0,     lEnc0Spat, nullptr,     &tEnc0SpatU, finalStep ? &tEnc0SpatF : nullptr);
    runConvForward(tEnc0SpatU, lEnc0Expd, nullptr,     &tEnc0ExpdU, finalStep ? &tEnc0ExpdF : nullptr);
    runConvForward(tEnc0ExpdU, lEnc0Proj, &tEnc0SpatU, &tEnc0ProjU, finalStep ? &tEnc0ProjF : nullptr);
    BatchU8 tSkip1 = runMaxPool2x2(tEnc0ProjU);

    BatchU8 tEnc1SpatU;
    runConvForward(tSkip1,     lEnc1Spat, nullptr,     &tEnc1SpatU, finalStep ? &tEnc1SpatF : nullptr);
    runConvForward(tEnc1SpatU, lEnc1Expd, nullptr,     &tEnc1ExpdU, finalStep ? &tEnc1ExpdF : nullptr);
    runConvForward(tEnc1ExpdU, lEnc1Proj, &tEnc1SpatU, &tEnc1ProjU, finalStep ? &tEnc1ProjF : nullptr);
    BatchU8 tSkip2 = runMaxPool2x2(tEnc1ProjU);

    BatchU8 tEnc2SpatU;
    runConvForward(tSkip2,     lEnc2Spat, nullptr,     &tEnc2SpatU, finalStep ? &tEnc2SpatF : nullptr);
    runConvForward(tEnc2SpatU, lEnc2Expd, nullptr,     &tEnc2ExpdU, finalStep ? &tEnc2ExpdF : nullptr);
    runConvForward(tEnc2ExpdU, lEnc2Proj, &tEnc2SpatU, &tEnc2ProjU, finalStep ? &tEnc2ProjF : nullptr);
    BatchU8 tSkip3 = runMaxPool2x2(tEnc2ProjU);

    BatchU8 tEnc3SpatU, tEnc3ExpdU, tEnc3ProjU;
    runConvForward(tSkip3,     lEnc3Spat, nullptr,     &tEnc3SpatU, finalStep ? &tEnc3SpatF : nullptr);
    runConvForward(tEnc3SpatU, lEnc3Expd, nullptr,     &tEnc3ExpdU, nullptr);
    runConvForward(tEnc3ExpdU, lEnc3Proj, &tEnc3SpatU, &tEnc3ProjU, nullptr);
    BatchU8 tEnc3Pool = runMaxPool2x2(tEnc3ProjU);

    BatchU8 tEnc4aU;
    runConvForward(tEnc3Pool, lEnc4a, nullptr, &tEnc4aU, nullptr);
    runConvForward(tEnc4aU,   lEnc4b, nullptr, &tEnc4bU, finalStep ? &tEnc4bF : nullptr);
    if (finalStep) runConvForward(tEnc4bU, lEnc4bFe, nullptr, nullptr, &tEnc4bFeF);

    BatchU8 tDec3In = runUpsampleAdd(tEnc4bU, tSkip3);
    runConvForward(tDec3In,    lDec3Spat, nullptr,     &tDec3SpatU, finalStep ? &tDec3SpatF : nullptr);
    runConvForward(tDec3SpatU, lDec3Expd, nullptr,     &tDec3ExpdU, finalStep ? &tDec3ExpdF : nullptr);
    runConvForward(tDec3ExpdU, lDec3Proj, &tDec3SpatU, &tDec3OutU,  finalStep ? &tDec3OutF : nullptr);
    if (finalStep) runConvForward(tDec3OutU, lDec3Fe, nullptr, nullptr, &tDec3FeF);

    BatchU8 tDec2In = runUpsampleAdd(tDec3OutU, tSkip2);
    runConvForward(tDec2In,    lDec2Spat, nullptr,     &tDec2SpatU, finalStep ? &tDec2SpatF : nullptr);
    runConvForward(tDec2SpatU, lDec2Expd, nullptr,     &tDec2ExpdU, finalStep ? &tDec2ExpdF : nullptr);
    runConvForward(tDec2ExpdU, lDec2Proj, &tDec2SpatU, &tDec2OutU,  finalStep ? &tDec2OutF  : nullptr);
    if (finalStep) runConvForward(tDec2OutU, lDec2Fe, nullptr, nullptr, &tDec2FeF);

    BatchU8 tDec1In = runUpsampleAdd(tDec2OutU, tSkip1);
    runConvForward(tDec1In,    lDec1Spat, nullptr,     &tDec1SpatU, finalStep ? &tDec1SpatF : nullptr);
    runConvForward(tDec1SpatU, lDec1Expd, nullptr,     &tDec1ExpdU, finalStep ? &tDec1ExpdF : nullptr);
    runConvForward(tDec1ExpdU, lDec1Proj, &tDec1SpatU, &tDec1OutU,  finalStep ? &tDec1OutF  : nullptr);
    if (finalStep) runConvForward(tDec1OutU, lDec1Fe, nullptr, nullptr, &tDec1FeF);

    BatchU8 tDec0In = runUpsampleAdd(tDec1OutU, tSkip0);
    runConvForward(tDec0In,    lDec0Spat, nullptr, &tDec0SpatU, finalStep ? &tDec0SpatF : nullptr);
    runConvForward(tDec0SpatU, lDec0Expd, nullptr, &tDec0ExpdU, finalStep ? &tDec0ExpdF : nullptr);
    runConvForward(tDec0ExpdU, lDec0Fe,   nullptr, nullptr,     &tDec0FeF);

    if (!finalStep) {
      const float stepAcc = (step == 0) ? 0.0f : accumScale;
      const int hH = patchSize >> 1, hW = patchSize >> 1;
      parallelFor(numPatches, [&](int b) {
        int tAge = scenes[static_cast<size_t>(b) * patchSize * patchSize].targetAge;
        if (step >= tAge) return; // freeze history once this patch reaches its target temporal age!
        for (int hh = 0; hh < hH; ++hh) {
          for (int hw = 0; hw < hW; ++hw) {
            const float* fe = tDec0FeF.pix(b, hh, hw);
            for (int sub = 0; sub < 4; ++sub) {
              int h = hh * 2 + (sub >> 1);
              int w = hw * 2 + (sub & 1);
              size_t pIdx = (static_cast<size_t>(b) * patchSize + h) * patchSize + w;
              float histGate = oidnSigmoidHost(quantizeDecodeE3M4(fe[19 * 4 + sub]));
              float hBlend   = oidnSigmoidHost(quantizeDecodeE3M4(fe[18 * 4 + sub])) * histGate * stepAcc;
              for (int c = 0; c < 4; ++c) {
                float hNew = oidnSigmoidHost(quantizeDecodeE3M4(fe[(14 + c) * 4 + sub]));
                float hOld = hidState[pIdx * 4 + c];
                hidState[pIdx * 4 + c] = roundToHalf(hNew + hBlend * (hOld - hNew));
              }
              // Exact Teacher 3x3 softmax input resampling (ch 20..28) -> rejects fireflies during rollout!
              float rLogits[9], maxRL = -1e30f;
              for (int k = 0; k < 9; ++k) {
                rLogits[k] = quantizeDecodeE3M4(fe[(20 + k) * 4 + sub]);
                maxRL = std::max(maxRL, rLogits[k]);
              }
              float sumRW = 0.0f;
              for (int k = 0; k < 9; ++k) {
                rLogits[k] = std::exp(rLogits[k] - maxRL);
                sumRW += rLogits[k];
              }
              float invRW = 1.0f / std::max(sumRW, 1e-12f);
              float resampled3[3] = { 0.0f, 0.0f, 0.0f };
              for (int kh = 0; kh < 3; ++kh) {
                int nh = std::clamp(h + kh - 1, 0, patchSize - 1);
                for (int kw = 0; kw < 3; ++kw) {
                  int nw = std::clamp(w + kw - 1, 0, patchSize - 1);
                  size_t nIdx = (static_cast<size_t>(b) * patchSize + nh) * patchSize + nw;
                  float wt = rLogits[kh * 3 + kw] * invRW;
                  for (int c = 0; c < 3; ++c) resampled3[c] += currNoisyLin[nIdx * 3 + c] * wt;
                }
              }
              float histWgt = oidnSigmoidHost(quantizeDecodeE3M4(fe[29 * 4 + sub])) * histGate * stepAcc;
              float pyrB    = oidnSigmoidHost(quantizeDecodeE3M4(fe[13 * 4 + sub]));
              for (int c = 0; c < 3; ++c) {
                float resampled = resampled3[c];
                float pOld = (scenes[pIdx].histValid < 0.5f) ? scenes[pIdx].staleLin[c] : prevLinState[pIdx * 3 + c];
                float l0 = (step == 0) ? resampled : (resampled + histWgt * (pOld - resampled));
                prevLinState[pIdx * 3 + c] = roundToHalf(l0 + 0.7f * pyrB * (currCleanLin[pIdx * 3 + c] - l0));
              }
            }
          }
        }
      });
    }
  }

  double teacherMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tT0).count();
  std::cout << "Teacher 21-step temporal rollout completed in " << std::fixed << std::setprecision(1) << teacherMs << " ms.\n\n";

  // -------------------------------------------------------------------------
  // 2. Activation-Weighted Taylor Channel Selection
  // -------------------------------------------------------------------------
  std::cout << "Selecting " << (isLiteB ? "Lite-B" : "Lite-A")
            << " coupled channels (activation-weighted Taylor importance):\n";

  // Score embed.conv_b (mcb: 32 -> 16) using Variance (DC-invariant!) + Temporal Jacobian sensitivity
  // against actual skip0 consumers (enc0.spat_conv + dec0.spat_conv), so sparse moving-highlight /
  // ghost-rejection / hidden-state / disocclusion detectors (like OC=1, 16, 13, 19, 22) are NEVER dropped
  // in favor of constant high-bias static channels!
  std::vector<double> varSkip0(128, 0.0);
  {
    const size_t Np = static_cast<size_t>(tSkip0.B) * tSkip0.H * tSkip0.W;
    std::vector<double> s1(128, 0.0), s2(128, 0.0);
    for (size_t i = 0; i < Np; ++i) {
      const uint8_t* p = &tSkip0.data[i * 128];
      for (int c = 0; c < 128; ++c) { s1[c] += p[c]; s2[c] += double(p[c]) * p[c]; }
    }
    double invN = 1.0 / std::max<size_t>(Np, 1);
    for (int c = 0; c < 128; ++c) {
      double m = s1[c] * invN;
      varSkip0[c] = std::max(0.0, s2[c] * invN - m * m);
    }
  }
  std::vector<double> skip0Cons(128, 0.0);
  addConsumerWeightEnergy(tza, "enc0.spat_conv", skip0Cons);
  addConsumerWeightEnergy(tza, "dec0.spat_conv", skip0Cons);

  // Also include linearized embed temporal Jacobian ||(W_B * W_A)[oc, temporal_ch]||_2 for prev-col, hid, disocc
  const auto& embWA = tza.get("embed.conv_a.weight");
  const auto& embWB = tza.get("embed.conv_b.weight");
  std::vector<double> mcbScore(32, 0.0);
  std::vector<double> chBoost32(32, 1.0);
  for (int c = 0; c < 32; ++c) {
    double J[26]{};
    for (int ic = 0; ic < 26; ++ic)
      for (int m = 0; m < 64; ++m)
        J[ic] += double(halfToFloat(embWB.asHalfBits()[c * 64 + m])) *
                 double(halfToFloat(embWA.asHalfBits()[m * 26 + ic]));
    double diffE = 0.0, hidE = 0.0, albE = 0.0, nrmE = 0.0;
    for (int k = 0; k < 3; ++k) {
      double d = J[19 + k] - J[k];
      diffE += d * d;
    }
    for (int k = 3; k < 9; ++k)  albE += J[k] * J[k];
    for (int k = 9; k < 12; ++k) nrmE += J[k] * J[k];
    for (int k = 0; k < 4; ++k)  hidE += J[22 + k] * J[22 + k];
    double disE = J[13] * J[13] * 36.0;
    double featBoost = 1.0 + 0.008 * std::sqrt(diffE + hidE + disE) + 0.0012 * std::sqrt(albE + nrmE * 64.0);
    chBoost32[c] = featBoost;

    double s = 0.0;
    for (int g = 0; g < 4; ++g)
      s += std::sqrt(varSkip0[c * 4 + g] * skip0Cons[c * 4 + g]);
    mcbScore[c] = s * featBoost;
  }

  auto actEnc0O = computeActivationRMS2(tEnc0ProjU);
  auto actDec2O = computeActivationRMS2(tDec2OutU);
  std::vector<double> ec0Cons(96, 0.0);
  addConsumerWeightEnergy(tza, "enc0.expd_conv", ec0Cons);
  addConsumerWeightEnergy(tza, "enc1.spat_conv", ec0Cons);
  addConsumerWeightEnergy(tza, "dec2.expd_conv", ec0Cons);
  addConsumerWeightEnergy(tza, "dec2.fe_conv",   ec0Cons);
  addConsumerWeightEnergy(tza, "dec1.spat_conv", ec0Cons);
  std::vector<double> ec0Score(96, 0.0);
  for (int c = 0; c < 96; ++c)
    ec0Score[c] = std::sqrt((actEnc0O[c] + actDec2O[c]) * ec0Cons[c]);

  auto scoreSingle = [&](const BatchU8& act, const std::string& consName) {
    auto a2 = computeActivationRMS2(act);
    std::vector<double> we(act.C, 0.0);
    addConsumerWeightEnergy(tza, consName, we);
    std::vector<double> sc(act.C, 0.0);
    for (int c = 0; c < act.C; ++c) sc[c] = std::sqrt(a2[c] * we[c]);
    return sc;
  };

  // Score embed.conv_a (mca: 64 -> targetMca) if pruning conv_a (Lite-B)
  std::vector<int> mcaKeep = identityRange(64);
  if (targetMca < 64) {
    const auto& embBA = tza.get("embed.conv_a.bias");
    const int IC = embWA.dims[1];
    std::vector<float> wfA(64 * IC), bfA(64);
    for (int i = 0; i < 64 * IC; ++i) wfA[i] = halfToFloat(embWA.asHalfBits()[i]);
    std::memcpy(bfA.data(), embBA.asFloat(), 64 * sizeof(float));
    std::vector<double> mcaAct2(64, 0.0);
    const size_t Npix = static_cast<size_t>(synIn.B) * synIn.H * synIn.W;
    const size_t stride = std::max<size_t>(1, Npix / 32768);
    size_t cnt = 0;
    for (size_t p = 0; p < Npix; p += stride) {
      const float* x = &synIn.data[p * IC];
      for (int m = 0; m < 64; ++m) {
        float acc = bfA[m];
        const float* wr = &wfA[m * IC];
        for (int ic = 0; ic < IC; ++ic) acc += x[ic] * wr[ic];
        float v = std::max(acc, 0.0f);
        mcaAct2[m] += double(v) * v;
      }
      cnt++;
    }
    std::vector<double> mcaScore(64, 0.0);
    for (int m = 0; m < 64; ++m) {
      double wE = 0.0;
      for (int c = 0; c < 32; ++c) {
        double wv = halfToFloat(embWB.asHalfBits()[c * 64 + m]);
        wE += wv * wv * chBoost32[c];
      }
      mcaScore[m] = std::sqrt((mcaAct2[m] / std::max<size_t>(cnt, 1)) * wE);
    }
    mcaKeep = selectTopK(mcaScore, targetMca, "mca");
  }

  auto mcbKeep = selectTopK(mcbScore, targetMcb, "mcb");
  auto mcKeep  = expandUnshuffle(mcbKeep);
  auto ec0Keep = selectTopK(ec0Score, targetEc0, "ec0");
  auto e0mKeep = selectTopK(scoreSingle(tEnc0ExpdU, "enc0.proj_conv"), targetEc0 * 2, "enc0_mid");

  std::vector<int> ec1Keep = identityRange(96);
  std::vector<int> e1mKeep = identityRange(192);
  std::vector<int> d3mKeep = identityRange(192);
  if (targetEc1 < 96) {
    auto actEnc1O = computeActivationRMS2(tEnc1ProjU);
    auto actDec3O = computeActivationRMS2(tDec3OutU);
    std::vector<double> ec1Cons(96, 0.0);
    addConsumerWeightEnergy(tza, "enc1.expd_conv", ec1Cons);
    addConsumerWeightEnergy(tza, "enc2.spat_conv", ec1Cons);
    addConsumerWeightEnergy(tza, "dec3.expd_conv", ec1Cons);
    addConsumerWeightEnergy(tza, "dec3.fe_conv",   ec1Cons);
    addConsumerWeightEnergy(tza, "dec2.spat_conv", ec1Cons);
    std::vector<double> ec1Score(96, 0.0);
    for (int c = 0; c < 96; ++c)
      ec1Score[c] = std::sqrt((actEnc1O[c] + actDec3O[c]) * ec1Cons[c]);
    ec1Keep = selectTopK(ec1Score, targetEc1, "ec1");
    e1mKeep = selectTopK(scoreSingle(tEnc1ExpdU, "enc1.proj_conv"), targetEc1 * 2, "enc1_mid");
    d3mKeep = selectTopK(scoreSingle(tDec3ExpdU, "dec3.proj_conv"), targetEc1 * 2, "dec3_mid");
  }

  std::vector<int> ec2Keep = identityRange(128);
  std::vector<int> e2mKeep = identityRange(256);
  if (targetEc2 < 128) {
    auto actEnc2O = computeActivationRMS2(tEnc2ProjU);
    auto actEnc4b = computeActivationRMS2(tEnc4bU);
    std::vector<double> ec2Cons(128, 0.0);
    addConsumerWeightEnergy(tza, "enc2.expd_conv", ec2Cons);
    addConsumerWeightEnergy(tza, "enc3.spat_conv", ec2Cons);
    addConsumerWeightEnergy(tza, "enc4b.fe_conv",  ec2Cons);
    addConsumerWeightEnergy(tza, "dec3.spat_conv", ec2Cons);
    std::vector<double> ec2Score(128, 0.0);
    for (int c = 0; c < 128; ++c)
      ec2Score[c] = std::sqrt((actEnc2O[c] + actEnc4b[c]) * ec2Cons[c]);
    ec2Keep = selectTopK(ec2Score, targetEc2, "ec2");
    e2mKeep = selectTopK(scoreSingle(tEnc2ExpdU, "enc2.proj_conv"), targetEc2 * 2, "enc2_mid");
  }

  auto d2mKeep = selectTopK(scoreSingle(tDec2ExpdU, "dec2.proj_conv"), targetEc0 * 2, "dec2_mid");
  auto d1mKeep = selectTopK(scoreSingle(tDec1ExpdU, "dec1.proj_conv"), targetMcb * 8, "dec1_mid");
  auto dc0Keep = selectTopK(scoreSingle(tDec0SpatU, "dec0.expd_conv"), targetDc0,     "dc0");
  auto d0mKeep = selectTopK(scoreSingle(tDec0ExpdU, "dec0.fe_conv"),   targetD0m,     "dec0_mid");

  // -------------------------------------------------------------------------
  // 3. Sequential Cascaded Student Distillation (propagating quantized U8!)
  // -------------------------------------------------------------------------
  std::cout << "\nRunning sequential AVX2 ridge distillation (lambda=" << std::setprecision(4) << ridgeLambda << "):\n";
  std::vector<TzaTensor> out;
  auto copyIfHas = [&](const std::string& name) {
    if (tza.has(name)) out.push_back(tza.get(name));
  };
  auto copyConv = [&](const std::string& prefix) {
    out.push_back(tza.get(prefix + ".weight"));
    out.push_back(tza.get(prefix + ".scale"));
    out.push_back(tza.get(prefix + ".bias"));
    copyIfHas(prefix + ".residual_scale");
  };

  copyIfHas("accum_scale");
  copyIfHas("disocclusion_threshold");

  // embed.conv_a (26 -> targetMca)
  std::vector<uint16_t> wAHalfStu;
  std::vector<float> bAFloatStu;
  {
    const auto& wA = tza.get("embed.conv_a.weight");
    const auto& bA = tza.get("embed.conv_a.bias");
    const int IC = wA.dims[1];
    wAHalfStu.resize(static_cast<size_t>(targetMca) * IC);
    bAFloatStu.resize(targetMca);
    for (int nm = 0; nm < targetMca; ++nm) {
      int om = mcaKeep[nm];
      std::memcpy(&wAHalfStu[nm * IC], &wA.asHalfBits()[om * IC], IC * sizeof(uint16_t));
      bAFloatStu[nm] = bA.asFloat()[om];
    }
    if (targetMca == 64) {
      out.push_back(wA);
      out.push_back(bA);
    } else {
      out.push_back(makeF16Weight("embed.conv_a.weight", targetMca, IC, wAHalfStu));
      out.push_back(makeF32Tensor("embed.conv_a.bias", bAFloatStu));
    }
  }

  // embed.conv_b (targetMca -> targetMcb): Hybrid Exact-Sparse + Residual RRR Distillation
  const bool useDistilledMcb = distillMcb && (targetMcb < 32);
  DistilledEmbedB embDist;
  BatchU8 sSkip0;
  if (useDistilledMcb) {
    int kExact = (kExactOpt >= 0) ? std::min(kExactOpt, targetMcb) : std::max(0, targetMcb - 4);
    auto exact12 = selectTopK(mcbScore, kExact, "mcb_exact");
    embDist = distillEmbedConvB_RRR(synIn, tDec1OutU, tza, mcaKeep, exact12, chBoost32, targetMcb, ridgeLambda);
    out.push_back(makeF16Weight("embed.conv_b.weight", targetMcb, targetMca, embDist.wHalf));
    out.push_back(makeF32Tensor("embed.conv_b.bias", embDist.bFloat));
    sSkip0 = runEmbedForwardCustomAB(synIn, targetMca, wAHalfStu, bAFloatStu, targetMcb, embDist.wHalf, embDist.bFloat);
  } else {
    const auto& w = tza.get("embed.conv_b.weight");
    const auto& b = tza.get("embed.conv_b.bias");
    std::vector<uint16_t> newW(static_cast<size_t>(targetMcb) * targetMca);
    std::vector<float> newB(targetMcb);
    for (int no = 0; no < targetMcb; ++no) {
      int oc = mcbKeep[no];
      for (int nm = 0; nm < targetMca; ++nm)
        newW[no * targetMca + nm] = w.asHalfBits()[oc * 64 + mcaKeep[nm]];
      newB[no] = b.asFloat()[oc];
    }
    out.push_back(makeF16Weight("embed.conv_b.weight", targetMcb, targetMca, newW));
    out.push_back(makeF32Tensor("embed.conv_b.bias", newB));
    sSkip0 = runEmbedForwardCustomAB(synIn, targetMca, wAHalfStu, bAFloatStu, targetMcb, newW, newB);
  }

  // enc0 (distilled sequentially on sSkip0)
  ConvLayer sEnc0Spat = distillConvLayerAVX2(sSkip0, tEnc0SpatF, ec0Keep, 3, 3, nullptr, 0.0f, true, ridgeLambda, "enc0.spat_conv");
  BatchU8 sEnc0SpatU; runConvForward(sSkip0, sEnc0Spat, nullptr, &sEnc0SpatU, nullptr);
  ConvLayer sEnc0Expd = distillConvLayerAVX2(sEnc0SpatU, tEnc0ExpdF, e0mKeep, 1, 1, nullptr, 0.0f, true, ridgeLambda, "enc0.expd_conv");
  BatchU8 sEnc0ExpdU; runConvForward(sEnc0SpatU, sEnc0Expd, nullptr, &sEnc0ExpdU, nullptr);
  float rEnc0 = tza.getScalarFloat("enc0.proj_conv.residual_scale", 1.0f);
  ConvLayer sEnc0Proj = distillConvLayerAVX2(sEnc0ExpdU, tEnc0ProjF, ec0Keep, 1, 1, &sEnc0SpatU, rEnc0, true, ridgeLambda, "enc0.proj_conv");
  BatchU8 sEnc0ProjU; runConvForward(sEnc0ExpdU, sEnc0Proj, &sEnc0SpatU, &sEnc0ProjU, nullptr);
  BatchU8 sSkip1 = runMaxPool2x2(sEnc0ProjU);
  storeConvLayer(sEnc0Spat, "enc0.spat_conv", false, out);
  storeConvLayer(sEnc0Expd, "enc0.expd_conv", false, out);
  storeConvLayer(sEnc0Proj, "enc0.proj_conv", true,  out);

  // enc1 (ec0 -> ec1)
  ConvLayer sEnc1Spat = distillConvLayerAVX2(sSkip1, tEnc1SpatF, ec1Keep, 3, 3, nullptr, 0.0f, true, ridgeLambda, "enc1.spat_conv");
  BatchU8 sEnc1SpatU, sEnc1ExpdU, sEnc1ProjU;
  runConvForward(sSkip1, sEnc1Spat, nullptr, &sEnc1SpatU, nullptr);
  storeConvLayer(sEnc1Spat, "enc1.spat_conv", false, out);
  if (distillAll || targetEc1 < 96) {
    ConvLayer sEnc1Expd = distillConvLayerAVX2(sEnc1SpatU, tEnc1ExpdF, e1mKeep, 1, 1, nullptr, 0.0f, true, ridgeLambda, "enc1.expd_conv");
    runConvForward(sEnc1SpatU, sEnc1Expd, nullptr, &sEnc1ExpdU, nullptr);
    float rEnc1 = tza.getScalarFloat("enc1.proj_conv.residual_scale", 1.0f);
    ConvLayer sEnc1Proj = distillConvLayerAVX2(sEnc1ExpdU, tEnc1ProjF, ec1Keep, 1, 1, &sEnc1SpatU, rEnc1, true, ridgeLambda, "enc1.proj_conv");
    runConvForward(sEnc1ExpdU, sEnc1Proj, &sEnc1SpatU, &sEnc1ProjU, nullptr);
    storeConvLayer(sEnc1Expd, "enc1.expd_conv", false, out);
    storeConvLayer(sEnc1Proj, "enc1.proj_conv", true,  out);
  } else {
    runConvForward(sEnc1SpatU, lEnc1Expd, nullptr,     &sEnc1ExpdU, nullptr);
    runConvForward(sEnc1ExpdU, lEnc1Proj, &sEnc1SpatU, &sEnc1ProjU, nullptr);
    copyConv("enc1.expd_conv");
    copyConv("enc1.proj_conv");
  }
  BatchU8 sSkip2 = runMaxPool2x2(sEnc1ProjU);

  // enc2 (ec1 -> ec2)
  BatchU8 sEnc2SpatU, sEnc2ExpdU, sEnc2ProjU;
  if (distillAll || targetEc1 < 96 || targetEc2 < 128) {
    ConvLayer sEnc2Spat = distillConvLayerAVX2(sSkip2, tEnc2SpatF, ec2Keep, 3, 3, nullptr, 0.0f, true, ridgeLambda, "enc2.spat_conv");
    runConvForward(sSkip2, sEnc2Spat, nullptr, &sEnc2SpatU, nullptr);
    storeConvLayer(sEnc2Spat, "enc2.spat_conv", false, out);
    if (distillAll || targetEc2 < 128) {
      ConvLayer sEnc2Expd = distillConvLayerAVX2(sEnc2SpatU, tEnc2ExpdF, e2mKeep, 1, 1, nullptr, 0.0f, true, ridgeLambda, "enc2.expd_conv");
      runConvForward(sEnc2SpatU, sEnc2Expd, nullptr, &sEnc2ExpdU, nullptr);
      float rEnc2 = tza.getScalarFloat("enc2.proj_conv.residual_scale", 1.0f);
      ConvLayer sEnc2Proj = distillConvLayerAVX2(sEnc2ExpdU, tEnc2ProjF, ec2Keep, 1, 1, &sEnc2SpatU, rEnc2, true, ridgeLambda, "enc2.proj_conv");
      runConvForward(sEnc2ExpdU, sEnc2Proj, &sEnc2SpatU, &sEnc2ProjU, nullptr);
      storeConvLayer(sEnc2Expd, "enc2.expd_conv", false, out);
      storeConvLayer(sEnc2Proj, "enc2.proj_conv", true,  out);
    } else {
      runConvForward(sEnc2SpatU, lEnc2Expd, nullptr,     &sEnc2ExpdU, nullptr);
      runConvForward(sEnc2ExpdU, lEnc2Proj, &sEnc2SpatU, &sEnc2ProjU, nullptr);
      copyConv("enc2.expd_conv");
      copyConv("enc2.proj_conv");
    }
  } else {
    copyConv("enc2.spat_conv"); copyConv("enc2.expd_conv"); copyConv("enc2.proj_conv");
    runConvForward(sSkip2,     lEnc2Spat, nullptr,     &sEnc2SpatU, nullptr);
    runConvForward(sEnc2SpatU, lEnc2Expd, nullptr,     &sEnc2ExpdU, nullptr);
    runConvForward(sEnc2ExpdU, lEnc2Proj, &sEnc2SpatU, &sEnc2ProjU, nullptr);
  }
  BatchU8 sSkip3 = runMaxPool2x2(sEnc2ProjU);

  // enc3 (ec2 -> 128)
  BatchU8 sEnc3SpatU, sEnc3ExpdU, sEnc3ProjU;
  if (distillAll || targetEc2 < 128) {
    ConvLayer sEnc3Spat = distillConvLayerAVX2(sSkip3, tEnc3SpatF, identityRange(128), 3, 3, nullptr, 0.0f, true, ridgeLambda, "enc3.spat_conv");
    runConvForward(sSkip3, sEnc3Spat, nullptr, &sEnc3SpatU, nullptr);
    storeConvLayer(sEnc3Spat, "enc3.spat_conv", false, out);
  } else {
    copyConv("enc3.spat_conv");
    runConvForward(sSkip3, lEnc3Spat, nullptr, &sEnc3SpatU, nullptr);
  }
  copyConv("enc3.expd_conv"); copyConv("enc3.proj_conv");
  runConvForward(sEnc3SpatU, lEnc3Expd, nullptr,     &sEnc3ExpdU, nullptr);
  runConvForward(sEnc3ExpdU, lEnc3Proj, &sEnc3SpatU, &sEnc3ProjU, nullptr);
  BatchU8 sEnc3Pool = runMaxPool2x2(sEnc3ProjU);

  // enc4a (128 -> 192) & enc4b (192 -> ec2, fe ec2 -> 36)
  copyConv("enc4a.spat_conv");
  BatchU8 sEnc4aU, sEnc4bU;
  runConvForward(sEnc3Pool, lEnc4a, nullptr, &sEnc4aU, nullptr);
  if (distillAll || targetEc2 < 128) {
    ConvLayer sEnc4b = distillConvLayerAVX2(sEnc4aU, tEnc4bF, ec2Keep, 3, 3, nullptr, 0.0f, true, ridgeLambda, "enc4b.spat_conv");
    runConvForward(sEnc4aU, sEnc4b, nullptr, &sEnc4bU, nullptr);
    storeConvLayer(sEnc4b, "enc4b.spat_conv", false, out);
  } else {
    copyConv("enc4b.spat_conv");
    runConvForward(sEnc4aU, lEnc4b, nullptr, &sEnc4bU, nullptr);
  }
  ConvLayer sEnc4bFe = distillConvLayerAVX2(sEnc4bU, tEnc4bFeF, identityRange(tEnc4bFeF.C), 1, 1, nullptr, 0.0f, false, ridgeLambda, "enc4b.fe_conv", &synIn);
  storeConvLayer(sEnc4bFe, "enc4b.fe_conv", false, out);

  // dec3 (ec2 -> ec1, fe ec1 -> 56)
  copyIfHas("dec_add3.up_scale"); copyIfHas("dec_add3.skip_scale");
  BatchU8 sDec3In = runUpsampleAdd(sEnc4bU, sSkip3);
  BatchU8 sDec3SpatU, sDec3ExpdU, sDec3OutU;
  if (distillAll || targetEc1 < 96 || targetEc2 < 128) {
    ConvLayer sDec3Spat = distillConvLayerAVX2(sDec3In, tDec3SpatF, ec1Keep, 3, 3, nullptr, 0.0f, true, ridgeLambda, "dec3.spat_conv");
    runConvForward(sDec3In, sDec3Spat, nullptr, &sDec3SpatU, nullptr);
    ConvLayer sDec3Expd = distillConvLayerAVX2(sDec3SpatU, tDec3ExpdF, d3mKeep, 1, 1, nullptr, 0.0f, true, ridgeLambda, "dec3.expd_conv");
    runConvForward(sDec3SpatU, sDec3Expd, nullptr, &sDec3ExpdU, nullptr);
    float rDec3 = tza.getScalarFloat("dec3.proj_conv.residual_scale", 1.0f);
    ConvLayer sDec3Proj = distillConvLayerAVX2(sDec3ExpdU, tDec3OutF, ec1Keep, 1, 1, &sDec3SpatU, rDec3, true, ridgeLambda, "dec3.proj_conv");
    runConvForward(sDec3ExpdU, sDec3Proj, &sDec3SpatU, &sDec3OutU, nullptr);
    storeConvLayer(sDec3Spat, "dec3.spat_conv", false, out);
    storeConvLayer(sDec3Expd, "dec3.expd_conv", false, out);
    storeConvLayer(sDec3Proj, "dec3.proj_conv", true,  out);
  } else {
    copyConv("dec3.spat_conv"); copyConv("dec3.expd_conv"); copyConv("dec3.proj_conv");
    runConvForward(sDec3In,    lDec3Spat, nullptr,     &sDec3SpatU, nullptr);
    runConvForward(sDec3SpatU, lDec3Expd, nullptr,     &sDec3ExpdU, nullptr);
    runConvForward(sDec3ExpdU, lDec3Proj, &sDec3SpatU, &sDec3OutU,  nullptr);
  }
  ConvLayer sDec3Fe   = distillConvLayerAVX2(sDec3OutU, tDec3FeF, identityRange(56), 1, 1, nullptr, 0.0f, false, ridgeLambda, "dec3.fe_conv", &synIn);
  storeConvLayer(sDec3Fe, "dec3.fe_conv", false, out);

  // dec2 (96->64, 64->128->64, fe 64->56)
  copyIfHas("dec_add2.up_scale"); copyIfHas("dec_add2.skip_scale");
  BatchU8 sDec2In = runUpsampleAdd(sDec3OutU, sSkip2);
  ConvLayer sDec2Spat = distillConvLayerAVX2(sDec2In, tDec2SpatF, ec0Keep, 3, 3, nullptr, 0.0f, true, ridgeLambda, "dec2.spat_conv");
  BatchU8 sDec2SpatU; runConvForward(sDec2In, sDec2Spat, nullptr, &sDec2SpatU, nullptr);
  ConvLayer sDec2Expd = distillConvLayerAVX2(sDec2SpatU, tDec2ExpdF, d2mKeep, 1, 1, nullptr, 0.0f, true, ridgeLambda, "dec2.expd_conv");
  BatchU8 sDec2ExpdU; runConvForward(sDec2SpatU, sDec2Expd, nullptr, &sDec2ExpdU, nullptr);
  float rDec2 = tza.getScalarFloat("dec2.proj_conv.residual_scale", 1.0f);
  ConvLayer sDec2Proj = distillConvLayerAVX2(sDec2ExpdU, tDec2OutF, ec0Keep, 1, 1, &sDec2SpatU, rDec2, true, ridgeLambda, "dec2.proj_conv");
  BatchU8 sDec2OutU; runConvForward(sDec2ExpdU, sDec2Proj, &sDec2SpatU, &sDec2OutU, nullptr);
  ConvLayer sDec2Fe   = distillConvLayerAVX2(sDec2OutU, tDec2FeF, identityRange(56), 1, 1, nullptr, 0.0f, false, ridgeLambda, "dec2.fe_conv", &synIn);
  storeConvLayer(sDec2Spat, "dec2.spat_conv", false, out);
  storeConvLayer(sDec2Expd, "dec2.expd_conv", false, out);
  storeConvLayer(sDec2Proj, "dec2.proj_conv", true,  out);
  storeConvLayer(sDec2Fe,   "dec2.fe_conv",   false, out);

  // dec1 (64->64, 64->128->64, fe 64->56)
  copyIfHas("dec_add1.up_scale"); copyIfHas("dec_add1.skip_scale");
  BatchU8 sDec1In = runUpsampleAdd(sDec2OutU, sSkip1);
  BatchF32 tDec1SpatTarget = useDistilledMcb ? projectTeacherUnshuffled128(tDec1SpatF, embDist, targetMcb) : tDec1SpatF;
  BatchF32 tDec1OutTarget  = useDistilledMcb ? projectTeacherUnshuffled128(tDec1OutF,  embDist, targetMcb) : tDec1OutF;
  std::vector<int> dec1Keep = useDistilledMcb ? identityRange(targetMcb * 4) : mcKeep;
  ConvLayer sDec1Spat = distillConvLayerAVX2(sDec1In, tDec1SpatTarget, dec1Keep, 3, 3, nullptr, 0.0f, true, ridgeLambda, "dec1.spat_conv");
  BatchU8 sDec1SpatU; runConvForward(sDec1In, sDec1Spat, nullptr, &sDec1SpatU, nullptr);
  ConvLayer sDec1Expd = distillConvLayerAVX2(sDec1SpatU, tDec1ExpdF, d1mKeep, 1, 1, nullptr, 0.0f, true, ridgeLambda, "dec1.expd_conv");
  BatchU8 sDec1ExpdU; runConvForward(sDec1SpatU, sDec1Expd, nullptr, &sDec1ExpdU, nullptr);
  float rDec1 = tza.getScalarFloat("dec1.proj_conv.residual_scale", 1.0f);
  ConvLayer sDec1Proj = distillConvLayerAVX2(sDec1ExpdU, tDec1OutTarget, dec1Keep, 1, 1, &sDec1SpatU, rDec1, true, ridgeLambda, "dec1.proj_conv");
  BatchU8 sDec1OutU; runConvForward(sDec1ExpdU, sDec1Proj, &sDec1SpatU, &sDec1OutU, nullptr);
  ConvLayer sDec1Fe   = distillConvLayerAVX2(sDec1OutU, tDec1FeF, identityRange(56), 1, 1, nullptr, 0.0f, false, ridgeLambda, "dec1.fe_conv", &synIn);
  storeConvLayer(sDec1Spat, "dec1.spat_conv", false, out);
  storeConvLayer(sDec1Expd, "dec1.expd_conv", false, out);
  storeConvLayer(sDec1Proj, "dec1.proj_conv", true,  out);
  storeConvLayer(sDec1Fe,   "dec1.fe_conv",   false, out);

  // dec0 (64->64, 64->128, fe 128->120)
  copyIfHas("dec_add0.up_scale"); copyIfHas("dec_add0.skip_scale");
  BatchU8 sDec0In = runUpsampleAdd(sDec1OutU, sSkip0);
  ConvLayer sDec0Spat = distillConvLayerAVX2(sDec0In, tDec0SpatF, dc0Keep, 3, 3, nullptr, 0.0f, true, ridgeLambda, "dec0.spat_conv");
  BatchU8 sDec0SpatU; runConvForward(sDec0In, sDec0Spat, nullptr, &sDec0SpatU, nullptr);
  ConvLayer sDec0Expd = distillConvLayerAVX2(sDec0SpatU, tDec0ExpdF, d0mKeep, 1, 1, nullptr, 0.0f, true, ridgeLambda, "dec0.expd_conv");
  BatchU8 sDec0ExpdU; runConvForward(sDec0SpatU, sDec0Expd, nullptr, &sDec0ExpdU, nullptr);
  ConvLayer sDec0Fe   = distillConvLayerAVX2(sDec0ExpdU, tDec0FeF, identityRange(120), 1, 1, nullptr, 0.0f, false, ridgeLambda, "dec0.fe_conv", &synIn);
  {
    BatchF32 sDec0FeF;
    runConvForward(sDec0ExpdU, sDec0Fe, nullptr, nullptr, &sDec0FeF);
    const float accSc = tza.getScalarFloat("accum_scale", 1.0f);
    auto sig = [](float v) { return 1.0f / (1.0f + std::exp(-std::clamp(v, -20.0f, 20.0f))); };
    double tWeff = 0.0, sWeff = 0.0, tGate = 0.0, sGate = 0.0, tWgt = 0.0, sWgt = 0.0, tPyr = 0.0, sPyr = 0.0;
    size_t cnt = 0;
    for (int b = 0; b < numPatches; ++b) {
      if (scenes[static_cast<size_t>(b) * patchSize * patchSize].targetAge < 20) continue; // steady-state t=20 only!
      for (int hh = 0; hh < (patchSize >> 1); ++hh) {
        for (int hw = 0; hw < (patchSize >> 1); ++hw) {
          const float* tf = tDec0FeF.pix(b, hh, hw);
          const float* sf = sDec0FeF.pix(b, hh, hw);
          for (int sub = 0; sub < 4; ++sub) {
            const float* inp = synIn.pix(b, hh * 2 + (sub >> 1), hw * 2 + (sub & 1));
            if (inp[13] < 0.5f || inp[17] > 0.05f) continue; // static valid (inp[13]==1) pixels only!
            float tg = sig(tf[19 * 4 + sub] / 32.0f), sg = sig(sf[19 * 4 + sub] / 32.0f);
            float tw = sig(tf[29 * 4 + sub] / 32.0f), sw = sig(sf[29 * 4 + sub] / 32.0f);
            tGate += tg; sGate += sg;
            tWgt  += tw; sWgt  += sw;
            tWeff += tg * tw * accSc;
            sWeff += sg * sw * accSc;
            tPyr  += sig(tf[13 * 4 + sub] / 32.0f);
            sPyr  += sig(sf[13 * 4 + sub] / 32.0f);
            cnt++;
          }
        }
      }
    }
    if (cnt > 0) {
      std::cout << "  [Static Valid Pixels (" << cnt << ")]"
                << "\n    Teacher: histGate=" << std::setprecision(4) << (tGate/cnt)
                << " histWgt=" << (tWgt/cnt) << " w_eff=" << (tWeff/cnt)
                << " (leak 1-w=" << (1.0 - tWeff/cnt) << ") pyrBlend=" << (tPyr/cnt)
                << "\n    Student: histGate=" << (sGate/cnt)
                << " histWgt=" << (sWgt/cnt) << " w_eff=" << (sWeff/cnt)
                << " (leak 1-w=" << (1.0 - sWeff/cnt) << ") pyrBlend=" << (sPyr/cnt) << "\n";
    }
    // Also check Disoccluded Pixels (inp[13] < 0.5f, targetAge > 0): MUST reject stale history (w_eff -> 0)!
    double dTGate = 0.0, dSGate = 0.0, dTWeff = 0.0, dSWeff = 0.0;
    size_t dCnt = 0;
    for (int b = 0; b < numPatches; ++b) {
      if (scenes[static_cast<size_t>(b) * patchSize * patchSize].targetAge == 0) continue;
      for (int hh = 0; hh < (patchSize >> 1); ++hh) {
        for (int hw = 0; hw < (patchSize >> 1); ++hw) {
          const float* tf = tDec0FeF.pix(b, hh, hw);
          const float* sf = sDec0FeF.pix(b, hh, hw);
          for (int sub = 0; sub < 4; ++sub) {
            const float* inp = synIn.pix(b, hh * 2 + (sub >> 1), hw * 2 + (sub & 1));
            if (inp[13] >= 0.5f) continue;
            float tg = sig(tf[19 * 4 + sub] / 32.0f), sg = sig(sf[19 * 4 + sub] / 32.0f);
            float tw = sig(tf[29 * 4 + sub] / 32.0f), sw = sig(sf[29 * 4 + sub] / 32.0f);
            dTGate += tg; dSGate += sg;
            dTWeff += tg * tw * accSc;
            dSWeff += sg * sw * accSc;
            dCnt++;
          }
        }
      }
    }
    if (dCnt > 0) {
      std::cout << "  [Disoccluded Pixels (" << dCnt << ")]"
                << "\n    Teacher: histGate=" << std::setprecision(4) << (dTGate/dCnt) << " w_eff=" << (dTWeff/dCnt)
                << "\n    Student: histGate=" << (dSGate/dCnt) << " w_eff=" << (dSWeff/dCnt) << "\n";
    }
  }
  {
    auto checkPyrLevel = [&](const char* lvlName, const BatchF32& tFe, const ConvLayer& sFeL, const BatchU8& sIn) {
      BatchF32 sFe;
      runConvForward(sIn, sFeL, nullptr, nullptr, &sFe);
      auto sig = [](float v) { return 1.0f / (1.0f + std::exp(-std::clamp(v, -20.0f, 20.0f))); };
      double tP = 0.0, sP = 0.0, tLog = 0.0, sLog = 0.0;
      size_t n = 0;
      for (int b = 0; b < numPatches; ++b) {
        if (scenes[static_cast<size_t>(b) * patchSize * patchSize].targetAge < 20) continue;
        for (int y = 0; y < tFe.H; ++y)
          for (int x = 0; x < tFe.W; ++x)
            for (int sub = 0; sub < 4; ++sub) {
              float tl = tFe.pix(b, y, x)[13 * 4 + sub] / 32.0f;
              float sl = sFe.pix(b, y, x)[13 * 4 + sub] / 32.0f;
              tLog += tl; sLog += sl;
              tP += sig(tl); sP += sig(sl); n++;
            }
      }
      if (n > 0) {
        std::cout << "  [" << lvlName << " Converged t=20 pyrBlend] Teacher: meanSig=" << std::setprecision(4) << (tP/n)
                  << " (meanLogit=" << (tLog/n) << ") | Student: meanSig=" << (sP/n)
                  << " (meanLogit=" << (sLog/n) << ")\n";
      }
    };
    checkPyrLevel("L2 dec2", tDec2FeF, sDec2Fe, sDec2OutU);
    checkPyrLevel("L1 dec1", tDec1FeF, sDec1Fe, sDec1OutU);
    checkPyrLevel("L0 dec0", tDec0FeF, sDec0Fe, sDec0ExpdU);
  }
  storeConvLayer(sDec0Spat, "dec0.spat_conv", false, out);
  storeConvLayer(sDec0Expd, "dec0.expd_conv", false, out);
  storeConvLayer(sDec0Fe,   "dec0.fe_conv",   false, out);

  saveTzaFile(outPath, out);
  double totalSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
  std::cout << "\nWrote " << (isLiteB ? "Lite-B" : "Lite-A") << " TZA: " << outPath
            << " (" << out.size() << " tensors) in "
            << std::fixed << std::setprecision(2) << totalSec << " s.\n";
  return 0;
}
