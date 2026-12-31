// OIDN 3 Spatial 3x3 Quantized Convolution using DX12 SM 6.10 LinearAlgebra (dx::linalg::Matrix)
// Computes: optional UpsampleAdd(upSrc, src) -> Conv3x3 (U8xI8->I32 or FP8xFP8->F32)
//           -> float(acc) * scale + bias -> round-to-nearest-even -> clamp[0..255] -> U8/FP8 HWC.
//
// Weights layout: [9][OC][IC] ColumnMajor per 3x3 tap (converted on GPU via ConvertLinearAlgebraMatrix).
// Compile-time specialization:
//   USE_WAVE_SCOPE : Multi-wave 2D-halo LDS Wave32 path (else ThreadGroup)
//   USE_FP8        : FP8_E4M3FN weights/activations (else U8xI8->I32)
//   CONV3X3_UPSRC  : 0 = plain 3x3, 1 = fused UpsampleAdd(InUpSrc) + 3x3
//   CONV3X3_OC_TILE: 128 (default: 8-wave [256] or 4-wave [128]), 96 (6-wave [192], 0% wasted WMMAs for OC=96/192)
#if !defined(CONV3X3_UPSRC)
  #define CONV3X3_UPSRC 0
#endif
#if !defined(CONV3X3_OC_TILE)
  #define CONV3X3_OC_TILE 128
#endif
#include <dx/linalg.h>

using namespace dx::linalg;

cbuffer Conv3x3CB : register(b0) {
    uint H;
    uint W;
    uint IC;       // multiple of 16 (96, 128, 192)
    uint OC;       // multiple of 16 (96, 128, 192)
    uint hasUpSrc; // 1 = input is min(255, upSrc[y>>1, x>>1] + src[y, x])
    uint upH;
    uint upW;
    uint _pad0;
};

ByteAddressBuffer       InSrc    : register(t0); // [H][W][IC] U8/FP8 HWC
ByteAddressBuffer       InUpSrc  : register(t1); // [upH][upW][IC] U8/FP8 HWC (optional)
ByteAddressBuffer       Weights  : register(t2); // [9][OC][IC] I8/FP8 ColMajor per tap
StructuredBuffer<float> ScaleBuf : register(t3); // [OC]
StructuredBuffer<float> BiasBuf  : register(t4); // [OC]

RWByteAddressBuffer     OutDst   : register(u0); // [H][W][OC] U8/FP8 HWC

#if defined(USE_WAVE_SCOPE)

#if CONV3X3_OC_TILE == 96
  // 4 waves = 2 rowPairs x 2 OC-halves, each wave computes 2 rows x 48 OC (6 accumulators = 48 VGPRs, 0% waste!)
  #define NUM_OC_WAVES 2u
  #define K_TILES      3u
  #define TOTAL_WAVES  4u
  #define WG_THREADS   128
#elif defined(CONV3X3_8WAVE)
  // 8 waves = 2 rowPairs x 4 OC-quarters, each wave computes 2 rows x 32 OC (4 accumulators = 32 VGPRs)
  #define NUM_OC_WAVES 4u
  #define K_TILES      2u
  #define TOTAL_WAVES  8u
  #define WG_THREADS   256
#else
  // 4 waves = 2 rowPairs x 2 OC-halves, each wave computes 2 rows x 64 OC (8 accumulators = 64 VGPRs)
  #define NUM_OC_WAVES 2u
  #define K_TILES      4u
  #define TOTAL_WAVES  4u
  #define WG_THREADS   128
#endif

groupshared uint gsHalo[6 * 18 * 4]; // 6 rows x 18 cols x 16 bytes = 432 uints (1,728 bytes)
#if defined(USE_FP8)
groupshared float gsC[TOTAL_WAVES * 256];
#else
groupshared int   gsC[TOTAL_WAVES * 256];
#endif

uint satAddU8x4(uint s, uint u) {
    uint b0 = min(255u, (s & 0xFFu) + (u & 0xFFu));
    uint b1 = min(255u, ((s >> 8) & 0xFFu) + ((u >> 8) & 0xFFu));
    uint b2 = min(255u, ((s >> 16) & 0xFFu) + ((u >> 16) & 0xFFu));
    uint b3 = min(255u, ((s >> 24) & 0xFFu) + ((u >> 24) & 0xFFu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

void writeRow16(uint oy, uint x0, uint oc0, uint cIdxBase, uint lane, float4 sc, float4 bi) {
    if (oy < H && oc0 < OC) {
        uint dw = lane & 3u;
        uint cBase = dw * 4u;
        uint oBase = oc0 + cBase;
        [unroll]
        for (uint step = 0u; step < 2u; ++step) {
            uint i = lane + step * 32u;
            uint px = i >> 2;
            uint ox = x0 + px;
            if (ox < W) {
                uint baseIdx = cIdxBase + px * 16u + cBase;
#if defined(USE_FP8)
                float4 v4 = float4(gsC[baseIdx + 0u], gsC[baseIdx + 1u], gsC[baseIdx + 2u], gsC[baseIdx + 3u]) * sc + bi;
                uint packed = Convert<ComponentType::F8_E4M3FN, ComponentType::F32>(clamp(v4, 0.0f, 255.0f)).Data.x;
#else
                float4 v4 = float4(gsC[baseIdx + 0u], gsC[baseIdx + 1u], gsC[baseIdx + 2u], gsC[baseIdx + 3u]) * sc + bi;
                uint4 q4 = uint4(clamp(round(v4), 0.0f, 255.0f));
                uint packed = q4.x | (q4.y << 8) | (q4.z << 16) | (q4.w << 24);
#endif
                OutDst.Store((oy * W + ox) * OC + oBase, packed);
            }
        }
    }
}

[WaveSize(32)]
[numthreads(WG_THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    uint x0      = gid.x * 16u;
    uint y0      = gid.y * 4u;
    uint ocGroup = gid.z * uint(CONV3X3_OC_TILE);
    if (x0 >= W || y0 >= H || ocGroup >= OC) return;

    uint waveId  = gidx >> 5;
    uint lane    = gidx & 31u;
    uint rowPair = waveId / NUM_OC_WAVES;              // 0 => rows (0,1), 1 => rows (2,3)
    uint ocWave  = waveId - rowPair * NUM_OC_WAVES;    // 0 .. NUM_OC_WAVES-1
    uint ocBase  = ocGroup + ocWave * (K_TILES * 16u);

    // Precompute halo coordinates & buffer byte bases ONCE outside the ic0 loop!
    // 6x18 = 108 halo pixels <= WG_THREADS (128/192/256): each thread gidx<108 loads 1 full pixel (16B) via Load4!
    bool haloValid = (gidx < 108u);
    bool haloInBounds = false;
    uint haloSrcBase = 0u;
#if CONV3X3_UPSRC == 1
    uint haloUpBase  = 0u;
#endif
    if (haloValid) {
        uint ry = gidx / 18u;
        uint rx = gidx - ry * 18u;
        int ih = int(y0) + int(ry) - 1;
        int iw = int(x0) + int(rx) - 1;
        if (ih >= 0 && ih < int(H) && iw >= 0 && iw < int(W)) {
            haloInBounds = true;
            haloSrcBase = (uint(ih) * W + uint(iw)) * IC;
#if CONV3X3_UPSRC == 1
            haloUpBase  = (uint(ih >> 1) * upW + uint(iw >> 1)) * IC;
#endif
        }
    }

#if defined(USE_FP8)
    Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> acc0[K_TILES];
    Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> acc1[K_TILES];
    [unroll] for (uint k = 0u; k < K_TILES; ++k) {
        acc0[k] = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0.0f);
        acc1[k] = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0.0f);
    }
#else
    Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> acc0[K_TILES];
    Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> acc1[K_TILES];
    [unroll] for (uint k = 0u; k < K_TILES; ++k) {
        acc0[k] = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
        acc1[k] = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
    }
#endif

    for (uint ic0 = 0u; ic0 < IC; ic0 += 16u) {
        // Single 128-bit Load4 per halo pixel (no division/modulo inside loop!)
        if (haloValid) {
            uint4 val4 = uint4(0u, 0u, 0u, 0u);
            if (haloInBounds) {
                uint4 s4 = InSrc.Load4(haloSrcBase + ic0);
#if CONV3X3_UPSRC == 1
                uint4 u4 = InUpSrc.Load4(haloUpBase + ic0);
  #if defined(USE_FP8)
                float4 sf0 = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(s4.x)).Data;
                float4 uf0 = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(u4.x)).Data;
                val4.x = Convert<ComponentType::F8_E4M3FN, ComponentType::F32>(min(sf0 + uf0, 255.0f)).Data.x;
                float4 sf1 = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(s4.y)).Data;
                float4 uf1 = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(u4.y)).Data;
                val4.y = Convert<ComponentType::F8_E4M3FN, ComponentType::F32>(min(sf1 + uf1, 255.0f)).Data.x;
                float4 sf2 = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(s4.z)).Data;
                float4 uf2 = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(u4.z)).Data;
                val4.z = Convert<ComponentType::F8_E4M3FN, ComponentType::F32>(min(sf2 + uf2, 255.0f)).Data.x;
                float4 sf3 = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(s4.w)).Data;
                float4 uf3 = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(u4.w)).Data;
                val4.w = Convert<ComponentType::F8_E4M3FN, ComponentType::F32>(min(sf3 + uf3, 255.0f)).Data.x;
  #else
                val4.x = satAddU8x4(s4.x, u4.x);
                val4.y = satAddU8x4(s4.y, u4.y);
                val4.z = satAddU8x4(s4.z, u4.z);
                val4.w = satAddU8x4(s4.w, u4.w);
  #endif
#else
                val4 = s4;
#endif
            }
            uint hOff = gidx * 4u;
            gsHalo[hOff + 0u] = val4.x;
            gsHalo[hOff + 1u] = val4.y;
            gsHalo[hOff + 2u] = val4.z;
            gsHalo[hOff + 3u] = val4.w;
        }
        GroupMemoryBarrierWithGroupSync();

        // All 9 spatial taps reuse the 1.7 KB gsHalo with zero additional VRAM activation loads
        [unroll]
        for (uint kh = 0u; kh < 3u; ++kh) {
            [unroll]
            for (uint kw = 0u; kw < 3u; ++kw) {
                uint tap = kh * 3u + kw;
                uint r0  = rowPair * 2u + kh;
                uint r1  = r0 + 1u;
                uint off0 = (r0 * 18u + kw) * 16u;
                uint off1 = (r1 * 18u + kw) * 16u;
#if defined(USE_FP8)
                auto matA0 = Matrix<ComponentType::F8_E4M3FN, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                    gsHalo, off0, 16u, MatrixLayout::RowMajor);
                auto matA1 = Matrix<ComponentType::F8_E4M3FN, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                    gsHalo, off1, 16u, MatrixLayout::RowMajor);
#else
                auto matA0 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                    gsHalo, off0, 16u, MatrixLayout::RowMajor);
                auto matA1 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                    gsHalo, off1, 16u, MatrixLayout::RowMajor);
#endif
                uint tapBase = tap * OC * IC;
                [unroll]
                for (uint k = 0u; k < K_TILES; ++k) {
                    uint ocSafe = min(ocBase + k * 16u, OC - 16u);
                    uint wOff = tapBase + ocSafe * IC + ic0;
#if defined(USE_FP8)
                    auto matB = Matrix<ComponentType::F8_E4M3FN, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                        Weights, wOff, IC, MatrixLayout::ColMajor);
#else
                    auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                        Weights, wOff, IC, MatrixLayout::ColMajor);
#endif
                    acc0[k].MultiplyAccumulate(matA0, matB);
                    acc1[k].MultiplyAccumulate(matA1, matB);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint cIdxBase = waveId * 256u;
    uint oy0 = y0 + rowPair * 2u;
    uint oy1 = oy0 + 1u;
    uint dw = lane & 3u;
    [unroll]
    for (uint k = 0u; k < K_TILES; ++k) {
        uint oc0 = ocBase + k * 16u;
        uint oBase = min(oc0, OC - 16u) + dw * 4u;
        float4 sc = float4(ScaleBuf[oBase + 0u], ScaleBuf[oBase + 1u], ScaleBuf[oBase + 2u], ScaleBuf[oBase + 3u]);
        float4 bi = float4(BiasBuf[oBase + 0u],  BiasBuf[oBase + 1u],  BiasBuf[oBase + 2u],  BiasBuf[oBase + 3u]);

        acc0[k].Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();
        writeRow16(oy0, x0, oc0, cIdxBase, lane, sc, bi);
        GroupMemoryBarrier();

        acc1[k].Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();
        writeRow16(oy1, x0, oc0, cIdxBase, lane, sc, bi);
        GroupMemoryBarrier();
    }
}

#else // ThreadGroup scope (e.g. WARP 1.0.23)

groupshared uint gsA[16 * 4];
#if defined(USE_FP8)
groupshared float gsC[16 * 16];
#else
groupshared int   gsC[16 * 16];
#endif

[numthreads(32, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    uint p0  = gid.x * 16u;
    uint oc0 = gid.y * 16u;
    uint totalPixels = H * W;
    if (p0 >= totalPixels || oc0 >= OC) return;

#if defined(USE_FP8)
    auto acc = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, MatrixScope::ThreadGroup>::Splat(0.0f);
#else
    auto acc = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::ThreadGroup>::Splat(0);
#endif

    for (uint tap = 0u; tap < 9u; ++tap) {
        int kh = int(tap / 3u) - 1;
        int kw = int(tap % 3u) - 1;

        for (uint ic0 = 0u; ic0 < IC; ic0 += 16u) {
            for (uint i = gidx; i < 64u; i += 32u) {
                uint p  = i >> 2;
                uint dw = i & 3u;
                uint pIdx = p0 + p;
                uint val = 0u;
                if (pIdx < totalPixels) {
                    int ih = int(pIdx / W) + kh;
                    int iw = int(pIdx % W) + kw;
                    if (ih >= 0 && ih < int(H) && iw >= 0 && iw < int(W)) {
                        uint s = InSrc.Load((uint(ih) * W + uint(iw)) * IC + ic0 + dw * 4u);
                        if (hasUpSrc != 0u) {
                            uint u = InUpSrc.Load((uint(ih >> 1) * upW + uint(iw >> 1)) * IC + ic0 + dw * 4u);
#if defined(USE_FP8)
                            float4 sf = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(s)).Data;
                            float4 uf = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(u)).Data;
                            val = Convert<ComponentType::F8_E4M3FN, ComponentType::F32>(min(sf + uf, 255.0f)).Data.x;
#else
                            uint b0 = min(255u, (s & 0xFFu) + (u & 0xFFu));
                            uint b1 = min(255u, ((s >> 8) & 0xFFu) + ((u >> 8) & 0xFFu));
                            uint b2 = min(255u, ((s >> 16) & 0xFFu) + ((u >> 16) & 0xFFu));
                            uint b3 = min(255u, ((s >> 24) & 0xFFu) + ((u >> 24) & 0xFFu));
                            val = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
                        } else {
                            val = s;
                        }
                    }
                }
                gsA[i] = val;
            }
            GroupMemoryBarrierWithGroupSync();

            uint wOffBytes = (tap * OC + oc0) * IC + ic0;
#if defined(USE_FP8)
            auto matA = Matrix<ComponentType::F8_E4M3FN, 16, 16, MatrixUse::A, MatrixScope::ThreadGroup>::Load(
                gsA, 0u, 16u, MatrixLayout::RowMajor);
            auto matB = Matrix<ComponentType::F8_E4M3FN, 16, 16, MatrixUse::B, MatrixScope::ThreadGroup>::Load<16>(
                Weights, wOffBytes, IC, MatrixLayout::ColMajor);
#else
            auto matA = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::ThreadGroup>::Load(
                gsA, 0u, 16u, MatrixLayout::RowMajor);
            auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::ThreadGroup>::Load<16>(
                Weights, wOffBytes, IC, MatrixLayout::ColMajor);
#endif
            acc.MultiplyAccumulate(matA, matB);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    acc.Store(gsC, 0u, 16u, MatrixLayout::RowMajor);
    GroupMemoryBarrierWithGroupSync();

    for (uint i = gidx; i < 64u; i += 32u) {
        uint p  = i >> 2;
        uint dw = i & 3u;
        uint pIdx = p0 + p;
        if (pIdx < totalPixels) {
            uint cBase = dw * 4u;
#if defined(USE_FP8)
            float4 v4;
            v4.x = gsC[p * 16u + cBase + 0u] * ScaleBuf[oc0 + cBase + 0u] + BiasBuf[oc0 + cBase + 0u];
            v4.y = gsC[p * 16u + cBase + 1u] * ScaleBuf[oc0 + cBase + 1u] + BiasBuf[oc0 + cBase + 1u];
            v4.z = gsC[p * 16u + cBase + 2u] * ScaleBuf[oc0 + cBase + 2u] + BiasBuf[oc0 + cBase + 2u];
            v4.w = gsC[p * 16u + cBase + 3u] * ScaleBuf[oc0 + cBase + 3u] + BiasBuf[oc0 + cBase + 3u];
            uint packed = Convert<ComponentType::F8_E4M3FN, ComponentType::F32>(clamp(v4, 0.0f, 255.0f)).Data.x;
#else
            uint packed = 0u;
            [unroll]
            for (uint b = 0u; b < 4u; ++b) {
                uint o = cBase + b;
                float v = float(gsC[p * 16u + o]) * ScaleBuf[oc0 + o] + BiasBuf[oc0 + o];
                uint q = uint(clamp(round(v), 0.0f, 255.0f));
                packed |= (q << (b * 8u));
            }
#endif
            OutDst.Store(pIdx * OC + oc0 + dw * 4u, packed);
        }
    }
}

#endif
