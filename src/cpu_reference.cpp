// Exact C++ CPU Reference Implementation of OIDN 3 KPU-Net
// Matches training/model.py, training/quantization.py, training/filtering.py, and devices/sycl/*
// Used to verify numerical & bit-exact parity of the DX12 SM 6.10 LinearAlgebra backend.
#include "oidn3_dx12.h"
#include "tza_loader.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace oidn3_dx12 {

namespace {

constexpr float kHlfMax = 65504.0f;
constexpr float kFltMax = std::numeric_limits<float>::max();
constexpr float kFltMin = std::numeric_limits<float>::min();

inline float nanToZero(float x) { return std::isnan(x) ? 0.0f : x; }

// Round to nearest even (IEEE 754)
inline float roundEven(float x) {
  float f = std::floor(x);
  float diff = x - f;
  if (diff > 0.5f) return f + 1.0f;
  if (diff < 0.5f) return f;
  // Tie: pick even
  int64_t fi = static_cast<int64_t>(f);
  return (fi & 1LL) ? (f + 1.0f) : f;
}

float halfBitsToFloat(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  uint32_t exp  = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 127 - 14;
      while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
      mant &= 0x3FFu;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

uint16_t floatToHalfBits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  uint32_t exp = (bits >> 23) & 0xFFu;
  uint32_t mant = bits & 0x7FFFFFu;
  if (exp == 0xFFu) return static_cast<uint16_t>(sign | (mant ? 0x7E00u : 0x7C00u));
  int newExp = static_cast<int>(exp) - 127 + 15;
  if (newExp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  if (newExp <= 0) {
    if (newExp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    int shift = 14 - newExp;
    uint32_t hm = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (hm & 1u))) hm++;
    return static_cast<uint16_t>(sign | hm);
  }
  uint32_t hm = mant >> 13;
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
    hm++;
    if (hm == 0x400u) {
      hm = 0;
      if (++newExp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(newExp) << 10) | hm);
}

inline float roundToHalf(float x) { return halfBitsToFloat(floatToHalfBits(x)); }

float puForwardRaw(float y) {
  constexpr float a  =  1.41283765e+03f;
  constexpr float b  =  1.64593172e+00f;
  constexpr float c  =  4.31384981e-01f;
  constexpr float d  = -2.94139609e-03f;
  constexpr float e  =  1.92653254e-01f;
  constexpr float f  =  6.26026094e-03f;
  constexpr float g  =  9.98620152e-01f;
  constexpr float y0 =  1.57945760e-06f;
  constexpr float y1 =  3.22087631e-02f;
  if (y <= y0) return a * y;
  if (y <= y1) return b * std::pow(y, c) + d;
  return e * std::log(y + f) + g;
}

uint8_t floatToE3M4(float v) {
  float mag = std::min(std::fabs(v), 1984.0f);
  uint32_t shift = 0;
  if (mag >= 32.0f)   shift++;
  if (mag >= 64.0f)   shift++;
  if (mag >= 128.0f)  shift++;
  if (mag >= 256.0f)  shift++;
  if (mag >= 512.0f)  shift++;
  if (mag >= 1024.0f) shift++;
  float invPow2 = std::ldexp(1.0f, -static_cast<int>(shift));
  uint32_t code = (shift << 4) + static_cast<uint32_t>(roundEven(mag * invPow2));
  uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  uint32_t sign = (bits >> 24) & 0x80u;
  return static_cast<uint8_t>((code & 0x7Fu) | sign);
}

float e3m4ToFloat(uint8_t code) {
  uint32_t exp = (code >> 4) & 7u;
  uint32_t mant = code & 15u;
  uint32_t mag = (exp > 0) ? ((16u + mant) << (exp - 1u)) : mant;
  float x = static_cast<float>(mag) * (1.0f / 32.0f);
  return (code & 0x80u) ? -x : x;
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

inline int roundUpInt(int v, int a) { return ((v + a - 1) / a) * a; }

struct U8Tensor {
  int H = 0, W = 0, C = 0;
  std::vector<uint8_t> data; // HWC
  uint8_t& at(int h, int w, int c) { return data[(static_cast<size_t>(h) * W + w) * C + c]; }
  uint8_t at(int h, int w, int c) const { return data[(static_cast<size_t>(h) * W + w) * C + c]; }
};

struct F4Image {
  int H = 0, W = 0;
  std::vector<std::array<float, 4>> data;
  std::array<float, 4>& at(int h, int w) { return data[static_cast<size_t>(h) * W + w]; }
  const std::array<float, 4>& at(int h, int w) const { return data[static_cast<size_t>(h) * W + w]; }
};

} // namespace

struct CpuReferenceDenoiser::Impl {
  FilterMode mode = FilterMode::Spatial;
  TzaArchive tza;
  int K = 5;
  float puNormScale = 1.0f / puForwardRaw(kHlfMax);

  float computeAutoexposure(const ConstImageView& color) const {
    const int H = color.height, W = color.width, C = color.channels;
    const int numBinsH = (H + 15) / 16;
    const int numBinsW = (W + 15) / 16;
    double sumLog = 0.0;
    int count = 0;
    for (int bh = 0; bh < numBinsH; ++bh) {
      int h0 = bh * H / numBinsH, h1 = (bh + 1) * H / numBinsH;
      for (int bw = 0; bw < numBinsW; ++bw) {
        int w0 = bw * W / numBinsW, w1 = (bw + 1) * W / numBinsW;
        float sumL = 0.0f;
        for (int h = h0; h < h1; ++h) {
          for (int w = w0; w < w1; ++w) {
            size_t base = (static_cast<size_t>(h) * W + w) * C;
            float r = std::clamp(nanToZero(color.data[base]), 0.0f, kFltMax);
            float g = std::clamp(nanToZero(C > 1 ? color.data[base + 1] : r), 0.0f, kFltMax);
            float b = std::clamp(nanToZero(C > 2 ? color.data[base + 2] : g), 0.0f, kFltMax);
            sumL += 0.212671f * r + 0.715160f * g + 0.072169f * b;
          }
        }
        float avgL = sumL / static_cast<float>((h1 - h0) * (w1 - w0));
        if (avgL > 1e-8f) {
          sumLog += std::log2(avgL);
          count++;
        }
      }
    }
    if (count == 0) return 1.0f;
    float val = 0.18f / static_cast<float>(std::exp2(sumLog / count));
    return (val > 0.0f && val <= kFltMax) ? val : 1.0f;
  }

  U8Tensor conv3x3(const U8Tensor& src, const U8Tensor* upSrc, const std::string& prefix) const {
    const auto& w = tza.get(prefix + ".weight");
    const auto& s = tza.get(prefix + ".scale");
    const auto& b = tza.get(prefix + ".bias");
    const int OC = w.dims[0], IC = w.dims[1];
    const int H = src.H, W = src.W;
    const int8_t* wPtr = w.asInt8();
    const float* sPtr = s.asFloat();
    const float* bPtr = b.asFloat();

    // Prepare effective input (with optional UpsampleAdd)
    U8Tensor inp;
    const U8Tensor* inPtr = &src;
    if (upSrc) {
      inp.H = H; inp.W = W; inp.C = IC;
      inp.data.resize(static_cast<size_t>(H) * W * IC);
      for (int h = 0; h < H; ++h)
        for (int x = 0; x < W; ++x)
          for (int c = 0; c < IC; ++c)
            inp.at(h, x, c) = static_cast<uint8_t>(std::min(255, int(src.at(h, x, c)) + int(upSrc->at(h >> 1, x >> 1, c))));
      inPtr = &inp;
    }

    U8Tensor out{ H, W, OC, std::vector<uint8_t>(static_cast<size_t>(H) * W * OC) };
    for (int h = 0; h < H; ++h) {
      for (int x = 0; x < W; ++x) {
        for (int oc = 0; oc < OC; ++oc) {
          int32_t acc = 0;
          for (int ic = 0; ic < IC; ++ic) {
            const int8_t* wTap = wPtr + (static_cast<size_t>(oc) * IC + ic) * 9;
            for (int kh = 0; kh < 3; ++kh) {
              int ih = h + kh - 1;
              if (ih < 0 || ih >= H) continue;
              for (int kw = 0; kw < 3; ++kw) {
                int iw = x + kw - 1;
                if (iw < 0 || iw >= W) continue;
                acc += int32_t(inPtr->at(ih, iw, ic)) * int32_t(wTap[kh * 3 + kw]);
              }
            }
          }
          float v = float(acc) * sPtr[oc] + bPtr[oc];
          out.at(h, x, oc) = static_cast<uint8_t>(std::clamp(roundEven(v), 0.0f, 255.0f));
        }
      }
    }
    return out;
  }

  U8Tensor conv1x1(const U8Tensor& src, const U8Tensor* res, const std::string& prefix) const {
    const auto& w = tza.get(prefix + ".weight");
    const auto& s = tza.get(prefix + ".scale");
    const auto& b = tza.get(prefix + ".bias");
    const int OC = w.dims[0], IC = w.dims[1];
    const int H = src.H, W = src.W;
    const int8_t* wPtr = w.asInt8();
    const float* sPtr = s.asFloat();
    const float* bPtr = b.asFloat();
    const float resScale = res ? tza.getScalarFloat(prefix + ".residual_scale", 1.0f) : 0.0f;

    U8Tensor out{ H, W, OC, std::vector<uint8_t>(static_cast<size_t>(H) * W * OC) };
    for (int h = 0; h < H; ++h) {
      for (int x = 0; x < W; ++x) {
        const uint8_t* inPix = &src.data[(static_cast<size_t>(h) * W + x) * IC];
        for (int oc = 0; oc < OC; ++oc) {
          const int8_t* wRow = wPtr + static_cast<size_t>(oc) * IC;
          int32_t acc = 0;
          for (int ic = 0; ic < IC; ++ic) acc += int32_t(inPix[ic]) * int32_t(wRow[ic]);
          float v = float(acc) * sPtr[oc] + bPtr[oc];
          if (res) v += float(res->at(h, x, oc)) * resScale;
          out.at(h, x, oc) = static_cast<uint8_t>(std::clamp(roundEven(v), 0.0f, 255.0f));
        }
      }
    }
    return out;
  }

  U8Tensor feConvShuffle(const U8Tensor& src, const std::string& prefix) const {
    const auto& w = tza.get(prefix + ".weight");
    const auto& s = tza.get(prefix + ".scale");
    const auto& b = tza.get(prefix + ".bias");
    const int OC = w.dims[0], IC = w.dims[1];
    const int featC = OC / 4;
    const int H = src.H, W = src.W;
    const int8_t* wPtr = w.asInt8();
    const float* sPtr = s.asFloat();
    const float* bPtr = b.asFloat();

    U8Tensor out{ H * 2, W * 2, featC, std::vector<uint8_t>(static_cast<size_t>(H * 2) * (W * 2) * featC) };
    for (int h = 0; h < H; ++h) {
      for (int x = 0; x < W; ++x) {
        const uint8_t* inPix = &src.data[(static_cast<size_t>(h) * W + x) * IC];
        for (int oc = 0; oc < OC; ++oc) {
          const int8_t* wRow = wPtr + static_cast<size_t>(oc) * IC;
          int32_t acc = 0;
          for (int ic = 0; ic < IC; ++ic) acc += int32_t(inPix[ic]) * int32_t(wRow[ic]);
          float v = float(acc) * sPtr[oc] + bPtr[oc];
          uint8_t e3m4 = floatToE3M4(v);
          int fc = oc / 4;
          int g  = oc % 4;
          out.at(h * 2 + (g >> 1), x * 2 + (g & 1), fc) = e3m4;
        }
      }
    }
    return out;
  }

  U8Tensor maxPool2x2(const U8Tensor& src) const {
    int outH = src.H / 2, outW = src.W / 2, C = src.C;
    U8Tensor out{ outH, outW, C, std::vector<uint8_t>(static_cast<size_t>(outH) * outW * C) };
    for (int h = 0; h < outH; ++h)
      for (int w = 0; w < outW; ++w)
        for (int c = 0; c < C; ++c) {
          uint8_t m = std::max({ src.at(2*h, 2*w, c), src.at(2*h, 2*w+1, c),
                                 src.at(2*h+1, 2*w, c), src.at(2*h+1, 2*w+1, c) });
          out.at(h, w, c) = m;
        }
    return out;
  }

  double execute(const FrameInputs& inputs, const ImageView& output) {
    if (mode != FilterMode::Spatial)
      throw std::runtime_error("CpuReferenceDenoiser currently verifies Spatial mode (K=5)");
    auto t0 = std::chrono::high_resolution_clock::now();

    const int W = output.width, H = output.height, C = output.channels;
    const int tileH = roundUpInt(H, 32);
    const int tileW = std::max(roundUpInt(W, 32), 64);

    float expScale = (inputs.exposure.has_value() && !std::isnan(inputs.exposure.value()))
                         ? inputs.exposure.value()
                         : computeAutoexposure(inputs.color);

    // 1. InputEmbed
    const auto& wA = tza.get("embed.conv_a.weight");
    const auto& bA = tza.get("embed.conv_a.bias");
    const auto& wB = tza.get("embed.conv_b.weight");
    const auto& bB = tza.get("embed.conv_b.bias");
    const int inC = wA.dims[1];

    U8Tensor skip0{ tileH / 2, tileW / 2, 128, std::vector<uint8_t>(static_cast<size_t>(tileH / 2) * (tileW / 2) * 128, 0) };
    for (int h = 0; h < tileH; ++h) {
      for (int w = 0; w < tileW; ++w) {
        float x[16]{};
        if (h < H && w < W) {
          size_t cBase = (static_cast<size_t>(h) * W + w) * C;
          float cr = std::clamp(nanToZero(inputs.color.data[cBase] * expScale), 0.0f, kFltMax);
          float cg = std::clamp(nanToZero((C > 1 ? inputs.color.data[cBase + 1] : inputs.color.data[cBase]) * expScale), 0.0f, kFltMax);
          float cb = std::clamp(nanToZero((C > 2 ? inputs.color.data[cBase + 2] : (C > 1 ? inputs.color.data[cBase + 1] : inputs.color.data[cBase])) * expScale), 0.0f, kFltMax);
          x[0] = roundToHalf(puForwardRaw(cr) * puNormScale);
          x[1] = roundToHalf(puForwardRaw(cg) * puNormScale);
          x[2] = roundToHalf(puForwardRaw(cb) * puNormScale);
          int ch = 3;
          if (inputs.albedo.valid()) {
            size_t ab = (static_cast<size_t>(h) * W + w) * 3;
            for (int k = 0; k < 3; ++k) x[ch++] = roundToHalf(std::clamp(nanToZero(inputs.albedo.data[ab + k]), 0.0f, 1.0f));
          }
          if (inputs.normal.valid()) {
            size_t nb = (static_cast<size_t>(h) * W + w) * 3;
            for (int k = 0; k < 3; ++k) x[ch++] = roundToHalf(std::clamp(nanToZero(inputs.normal.data[nb + k]), -1.0f, 1.0f) * 0.5f + 0.5f);
          }
        }
        float mid[64];
        for (int o = 0; o < 64; ++o) {
          float acc = bA.asFloat()[o];
          for (int ic = 0; ic < inC; ++ic) acc += x[ic] * halfBitsToFloat(wA.asHalfBits()[o * inC + ic]);
          mid[o] = roundToHalf(std::max(acc, 0.0f));
        }
        for (int o = 0; o < 32; ++o) {
          float acc = bB.asFloat()[o];
          for (int ic = 0; ic < 64; ++ic) acc += mid[ic] * halfBitsToFloat(wB.asHalfBits()[o * 64 + ic]);
          uint8_t q = static_cast<uint8_t>(std::clamp(roundEven(acc), 0.0f, 255.0f));
          skip0.at(h >> 1, w >> 1, o * 4 + (h & 1) * 2 + (w & 1)) = q;
        }
      }
    }

    // 2. Encoder
    auto runEnc = [&](const U8Tensor& in, const std::string& name) {
      auto s = conv3x3(in, nullptr, name + ".spat_conv");
      auto e = conv1x1(s, nullptr, name + ".expd_conv");
      auto p = conv1x1(e, &s, name + ".proj_conv");
      return maxPool2x2(p);
    };
    auto skip1   = runEnc(skip0, "enc0");
    auto skip2   = runEnc(skip1, "enc1");
    auto skip3   = runEnc(skip2, "enc2");
    auto enc3Out = runEnc(skip3, "enc3");

    // 3. Bottleneck
    auto enc4a = conv3x3(enc3Out, nullptr, "enc4a.spat_conv");
    auto enc4b = conv3x3(enc4a,   nullptr, "enc4b.spat_conv");
    U8Tensor fe[5];
    fe[4] = feConvShuffle(enc4b, "enc4b.fe_conv");

    // 4. Decoder
    auto runDec = [&](const U8Tensor& skip, const U8Tensor& up, const std::string& name, U8Tensor& feOut, bool hasProj) {
      auto s = conv3x3(skip, &up, name + ".spat_conv");
      auto e = conv1x1(s, nullptr, name + ".expd_conv");
      if (hasProj) {
        auto p = conv1x1(e, &s, name + ".proj_conv");
        feOut = feConvShuffle(p, name + ".fe_conv");
        return p;
      } else {
        feOut = feConvShuffle(e, name + ".fe_conv");
        return U8Tensor{};
      }
    };
    auto dec3Out = runDec(skip3, enc4b,   "dec3", fe[3], true);
    auto dec2Out = runDec(skip2, dec3Out, "dec2", fe[2], true);
    auto dec1Out = runDec(skip1, dec2Out, "dec1", fe[1], true);
    runDec(skip0, dec1Out, "dec0", fe[0], false);

    // 5. InputPyramid
    F4Image pyr[5];
    pyr[0] = { tileH, tileW, std::vector<std::array<float, 4>>(static_cast<size_t>(tileH) * tileW) };
    for (int h = 0; h < tileH; ++h) {
      int hc = std::min(h, H - 1);
      for (int w = 0; w < tileW; ++w) {
        int wc = std::min(w, W - 1);
        size_t base = (static_cast<size_t>(hc) * W + wc) * C;
        std::array<float, 4> px{ 0, 0, 0, 0 };
        for (int c = 0; c < C; ++c)
          px[c] = roundToHalf(std::clamp(nanToZero(inputs.color.data[base + c]), 0.0f, kHlfMax));
        pyr[0].at(h, w) = px;
      }
    }
    for (int lvl = 1; lvl < 5; ++lvl) {
      int lh = tileH >> lvl, lw = tileW >> lvl;
      pyr[lvl] = { lh, lw, std::vector<std::array<float, 4>>(static_cast<size_t>(lh) * lw) };
      for (int h = 0; h < lh; ++h) {
        for (int w = 0; w < lw; ++w) {
          for (int c = 0; c < 4; ++c) {
            float avg = 0.25f * (pyr[lvl-1].at(2*h, 2*w)[c] + pyr[lvl-1].at(2*h, 2*w+1)[c] +
                                 pyr[lvl-1].at(2*h+1, 2*w)[c] + pyr[lvl-1].at(2*h+1, 2*w+1)[c]);
            pyr[lvl].at(h, w)[c] = roundToHalf(avg);
          }
        }
      }
    }

    // 6. OutputFilter (L4 -> L0)
    F4Image filt[5];
    const int N = K * K;
    const int halo = K / 2;
    for (int lvl = 4; lvl >= 0; --lvl) {
      int lh = tileH >> lvl, lw = tileW >> lvl;
      int limH = (lvl == 0) ? H : lh;
      int limW = (lvl == 0) ? W : lw;
      if (lvl > 0) filt[lvl] = { lh, lw, std::vector<std::array<float, 4>>(static_cast<size_t>(lh) * lw) };

      for (int h = 0; h < limH; ++h) {
        for (int w = 0; w < limW; ++w) {
          float logits[25], weights[25];
          float maxL = -1e30f;
          for (int n = 0; n < N; ++n) {
            logits[n] = e3m4ToFloat(fe[lvl].at(h, w, n));
            maxL = std::max(maxL, logits[n]);
          }
          float sumW = 0.0f;
          for (int n = 0; n < N; ++n) { weights[n] = std::exp(logits[n] - maxL); sumW += weights[n]; }

          std::array<float, 4> val{ 0, 0, 0, 0 };
          for (int kh = 0; kh < K; ++kh) {
            int sh = std::clamp(h + kh - halo, 0, lh - 1);
            for (int kw = 0; kw < K; ++kw) {
              int sw = std::clamp(w + kw - halo, 0, lw - 1);
              float wt = weights[kh * K + kw] / sumW;
              for (int c = 0; c < C; ++c) val[c] += pyr[lvl].at(sh, sw)[c] * wt;
            }
          }

          if (lvl < 4) {
            int chDim = tileH >> (lvl + 1), cwDim = tileW >> (lvl + 1);
            float ul[4], uw[4], maxU = -1e30f, sumU = 0.0f;
            for (int u = 0; u < 4; ++u) { ul[u] = e3m4ToFloat(fe[lvl].at(h, w, N + u)); maxU = std::max(maxU, ul[u]); }
            for (int u = 0; u < 4; ++u) { uw[u] = std::exp(ul[u] - maxU); sumU += uw[u]; }
            int ch0 = (h - 1) >> 1;
            int cw0 = (w - 1) >> 1;
            std::array<float, 4> up{ 0, 0, 0, 0 };
            for (int j = 0; j < 2; ++j) {
              int ch = std::clamp(ch0 + j, 0, chDim - 1);
              for (int i = 0; i < 2; ++i) {
                int cw = std::clamp(cw0 + i, 0, cwDim - 1);
                float wt = uw[j * 2 + i] / sumU;
                for (int c = 0; c < C; ++c) up[c] += filt[lvl + 1].at(ch, cw)[c] * wt;
              }
            }
            float bw = sigmoid(e3m4ToFloat(fe[lvl].at(h, w, N + 4)));
            for (int c = 0; c < C; ++c) val[c] = val[c] + bw * (up[c] - val[c]);
          }

          if (lvl > 0) {
            for (int c = 0; c < 4; ++c) filt[lvl].at(h, w)[c] = roundToHalf(val[c]);
          } else {
            size_t base = (static_cast<size_t>(h) * W + w) * C;
            for (int c = 0; c < C; ++c) output.data[base + c] = roundToHalf(std::max(val[c], 0.0f));
          }
        }
      }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
};

CpuReferenceDenoiser::CpuReferenceDenoiser() : impl(std::make_unique<Impl>()) {}
CpuReferenceDenoiser::~CpuReferenceDenoiser() = default;

void CpuReferenceDenoiser::init(FilterMode mode, const std::string& tzaWeightsPath) {
  impl->mode = mode;
  impl->K = (mode == FilterMode::Temporal) ? 3 : 5;
  impl->tza = loadTzaFile(tzaWeightsPath);
}

double CpuReferenceDenoiser::execute(const FrameInputs& inputs, const ImageView& output) {
  return impl->execute(inputs, output);
}

void CpuReferenceDenoiser::resetHistory() {}

} // namespace oidn3_dx12
