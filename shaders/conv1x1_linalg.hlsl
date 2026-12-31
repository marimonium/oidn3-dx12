// OIDN 3 Pointwise 1x1 Quantized Convolution using DX12 SM 6.10 LinearAlgebra (dx::linalg::Matrix)
// Modes:
//   mode == 0: expd_conv / plain 1x1 -> scale/bias -> rnde -> clamp[0..255] -> U8/FP8 HWC
//   mode == 1: proj_conv + residual (adds Res[p, oc] * resScale before rnde + clamp[0..255])
//   mode == 2: fe_conv -> scale/bias -> E3M4 float8 -> 2x2 pixel_shuffle into [2H][2W][featCPadded]
//
// Weights layout: [OCPadded][IC] ColumnMajor (converted on GPU via ConvertLinearAlgebraMatrix).
// Wave32 path: 4-wave ThreadGroup [numthreads(128,1,1)]:
//   - TILE_OC_256 (OCPadded > 128): 32 pixels x 256 OC (4 waves x 32px x 64oc), reads InSrc ONCE!
//   - default     (OCPadded <= 128): 64 pixels x 128 OC (2 px-halves x 2 oc-halves, each wave 32px x 64oc)!
// Compile-time specialization for Wave32 path:
//   CONV1X1_MODE = 0 (plain expd), 1 (residual proj), 2 (fe_conv E3M4 + pixel_shuffle),
//   or -1 (dynamic runtime CBV mode, used for ThreadGroup / generic fallback).
#if !defined(CONV1X1_MODE)
  #define CONV1X1_MODE -1
#endif
#include <dx/linalg.h>
#include "common.hlsli"

using namespace dx::linalg;

cbuffer Conv1x1CB : register(b0) {
    uint H;
    uint W;
    uint IC;          // multiple of 16
    uint OC;          // logical output channels (for fe_conv: featC * 4)
    uint OCPadded;    // multiple of 16
    uint mode;        // 0=plain, 1=residual, 2=fe_conv (E3M4 + pixel_shuffle(2))
    uint featCPadded; // for mode 2: round_up(featC, 4)
    float resScale;   // for mode 1
};

ByteAddressBuffer       InSrc    : register(t0); // [H][W][IC] U8/FP8 HWC (+64 padding pixels)
ByteAddressBuffer       InRes    : register(t1); // [H][W][OC] U8/FP8 HWC (mode 1 only)
ByteAddressBuffer       Weights  : register(t2); // [OCPadded][IC] I8/FP8 ColMajor
StructuredBuffer<float> ScaleBuf : register(t3); // [OCPadded]
StructuredBuffer<float> BiasBuf  : register(t4); // [OCPadded]

RWByteAddressBuffer     OutDst   : register(u0);

#if defined(USE_WAVE_SCOPE)

#if defined(TILE_OC_256)
  // 8 waves [256]: 32 pixels x 256 OC (each wave 32px x 32oc = 4 accumulators = 32 VGPRs)
  #define C1X1_WAVES   8u
  #define C1X1_THREADS 256
  #define C1X1_K_TILES 2u
groupshared uint gsA[32 * 4]; // 32 pixels x 16 bytes = 128 uints (512 bytes)
#elif CONV1X1_MODE == 1
  // 8 waves [256]: 64 pixels x 128 OC (2 px-halves x 4 oc-quarters, each wave 32px x 32oc = 32 VGPRs)
  #define C1X1_WAVES   8u
  #define C1X1_THREADS 256
  #define C1X1_K_TILES 2u
groupshared uint gsA[64 * 4]; // 64 pixels x 16 bytes = 256 uints (1024 bytes)
#else
  // 4 waves [128]: 64 pixels x 128 OC (used by fe_conv mode 2 & fallback oc128)
  #define C1X1_WAVES   4u
  #define C1X1_THREADS 128
  #define C1X1_K_TILES 4u
groupshared uint gsA[64 * 4]; // 64 pixels x 16 bytes = 256 uints (1024 bytes)
#endif

#if defined(USE_FP8)
groupshared float gsC[C1X1_WAVES * 256];
#else
groupshared int   gsC[C1X1_WAVES * 256];
#endif

#if CONV1X1_MODE == 2
// Staging buffer for 2x2 pixel-shuffle coalesced global stores:
// 2 rowPairs x 2 output rows (gy=0,1) x 32 output cols x up to 8 dwords (32 bytes) = 1024 uints (4 KB)
groupshared uint gsShuffle[4 * 32 * 8];
#endif

void emitTile16x16(uint pTile, uint oc0, uint totalPixels, uint cIdxBase, uint lane, float4 sc, float4 bi) {
    if (oc0 >= OCPadded || pTile >= totalPixels) return;

#if CONV1X1_MODE == 0 || CONV1X1_MODE == 1
    {
        uint dw = lane & 3u;
        uint cBase = dw * 4u;
        uint oBase = oc0 + cBase;
        if (oBase < OC) {
            [unroll]
            for (uint step = 0u; step < 2u; ++step) {
                uint i = lane + step * 32u;
                uint p = i >> 2;
                uint pIdx = pTile + p;
                if (pIdx < totalPixels) {
                    uint baseIdx = cIdxBase + p * 16u + cBase;
                    float4 v4 = float4(gsC[baseIdx + 0u], gsC[baseIdx + 1u], gsC[baseIdx + 2u], gsC[baseIdx + 3u]) * sc + bi;
#if CONV1X1_MODE == 1
                    uint resWord = InRes.Load(pIdx * OC + oBase);
  #if defined(USE_FP8)
                    float4 rf = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(resWord)).Data;
                    v4 += rf * resScale;
  #else
                    float4 rf = float4(resWord & 0xFFu, (resWord >> 8) & 0xFFu,
                                       (resWord >> 16) & 0xFFu, (resWord >> 24) & 0xFFu);
                    v4 += rf * resScale;
  #endif
#endif
#if defined(USE_FP8)
                    uint packed = Convert<ComponentType::F8_E4M3FN, ComponentType::F32>(clamp(v4, 0.0f, 255.0f)).Data.x;
#else
                    uint4 q4 = uint4(clamp(round(v4), 0.0f, 255.0f));
                    uint packed = q4.x | (q4.y << 8) | (q4.z << 16) | (q4.w << 24);
#endif
                    OutDst.Store(pIdx * OC + oBase, packed);
                }
            }
        }
    }
#elif CONV1X1_MODE == 2
    // Stage 16 input pixels x 4 sub-pixels (2x2) x 4 feature channels into gsShuffle (LDS)
    // for subsequent 100%-coalesced linear global stores!
    // pTile here is unused; rowPair/ocHalf/k are handled directly in main() for zero division.
#else
    if (mode != 2u) {
        uint dw = lane & 3u;
        uint cBase = dw * 4u;
        uint oBase = oc0 + cBase;
        if (oBase < OC) {
            [unroll]
            for (uint step = 0u; step < 2u; ++step) {
                uint i = lane + step * 32u;
                uint p = i >> 2;
                uint pIdx = pTile + p;
                if (pIdx < totalPixels) {
                    uint baseIdx = cIdxBase + p * 16u + cBase;
                    float4 v4 = float4(gsC[baseIdx + 0u], gsC[baseIdx + 1u], gsC[baseIdx + 2u], gsC[baseIdx + 3u]) * sc + bi;
                    if (mode == 1u) {
                        uint resWord = InRes.Load(pIdx * OC + oBase);
#if defined(USE_FP8)
                        float4 rf = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(resWord)).Data;
                        v4 += rf * resScale;
#else
                        float4 rf = float4(resWord & 0xFFu, (resWord >> 8) & 0xFFu,
                                           (resWord >> 16) & 0xFFu, (resWord >> 24) & 0xFFu);
                        v4 += rf * resScale;
#endif
                    }
#if defined(USE_FP8)
                    uint packed = Convert<ComponentType::F8_E4M3FN, ComponentType::F32>(clamp(v4, 0.0f, 255.0f)).Data.x;
#else
                    uint4 q4 = uint4(clamp(round(v4), 0.0f, 255.0f));
                    uint packed = q4.x | (q4.y << 8) | (q4.z << 16) | (q4.w << 24);
#endif
                    OutDst.Store(pIdx * OC + oBase, packed);
                }
            }
        }
    } else {
        uint c0 = oc0 >> 2;
        uint outW = W * 2u;
        for (uint i = lane; i < 64u; i += 32u) {
            uint p = i >> 2;
            uint g = i & 3u;
            uint pIdx = pTile + p;
            if (pIdx < totalPixels && c0 < featCPadded) {
                uint h = pIdx / W;
                uint w = pIdx % W;
                uint oh = h * 2u + (g >> 1);
                uint ow = w * 2u + (g & 1u);

                uint packed = 0u;
                [unroll]
                for (uint fc = 0u; fc < 4u; ++fc) {
                    uint rawChLocal = fc * 4u + g;
                    uint rawChGlobal = oc0 + rawChLocal;
                    uint e3m4 = 0u;
                    if (rawChGlobal < OC) {
                        float v = float(gsC[cIdxBase + p * 16u + rawChLocal]) * ScaleBuf[rawChGlobal] + BiasBuf[rawChGlobal];
                        e3m4 = floatToE3M4Byte(v);
                    }
                    packed |= (e3m4 << (fc * 8u));
                }
                uint outByteOff = (oh * outW + ow) * featCPadded + c0;
                OutDst.Store(outByteOff, packed);
            }
        }
    }
#endif
}

[WaveSize(32)]
[numthreads(C1X1_THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    uint totalPixels = H * W;
    uint waveId = gidx >> 5;
    uint lane   = gidx & 31u;

#if CONV1X1_MODE == 2
    // 2D spatial tile: 4 rows x 16 cols (64 input pixels) x 128 OC
    uint x0      = gid.x * 16u;
    uint y0      = gid.y * 4u;
    uint ocGroup = gid.z * 128u;
    if (x0 >= W || y0 >= H || ocGroup >= OCPadded) return;
    uint rowPair = waveId >> 1;
    uint ocHalf  = waveId & 1u;
    uint aOff0   = rowPair * 512u;
    uint aOff1   = aOff0 + 256u;
    uint ocBase  = ocGroup + ocHalf * 64u;
#elif defined(TILE_OC_256)
    uint pGroup  = gid.x * 32u;
    uint ocGroup = gid.y * 256u;
    if (pGroup >= totalPixels || ocGroup >= OCPadded) return;
    uint p0      = pGroup;
    uint aOff0   = 0u;
    uint aOff1   = 256u;
    uint ocBase  = ocGroup + waveId * (C1X1_K_TILES * 16u);
#elif CONV1X1_MODE == 1
    uint pGroup  = gid.x * 64u;
    uint ocGroup = gid.y * 128u;
    if (pGroup >= totalPixels || ocGroup >= OCPadded) return;
    uint pHalf   = waveId >> 2;
    uint ocQtr   = waveId & 3u;
    uint p0      = pGroup + pHalf * 32u;
    uint aOff0   = pHalf * 512u;
    uint aOff1   = aOff0 + 256u;
    uint ocBase  = ocGroup + ocQtr * 32u;
#else
    uint pGroup  = gid.x * 64u;
    uint ocGroup = gid.y * 128u;
    if (pGroup >= totalPixels || ocGroup >= OCPadded) return;
    uint pHalf   = waveId >> 1;
    uint ocHalf  = waveId & 1u;
    uint p0      = pGroup + pHalf * 32u;
    uint aOff0   = pHalf * 512u;
    uint aOff1   = aOff0 + 256u;
    uint ocBase  = ocGroup + ocHalf * 64u;
#endif

#if defined(USE_FP8)
    Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> acc0[C1X1_K_TILES];
    Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> acc1[C1X1_K_TILES];
    [unroll] for (uint k = 0u; k < C1X1_K_TILES; ++k) {
        acc0[k] = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0.0f);
        acc1[k] = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0.0f);
    }
#else
    Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> acc0[C1X1_K_TILES];
    Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> acc1[C1X1_K_TILES];
    [unroll] for (uint k = 0u; k < C1X1_K_TILES; ++k) {
        acc0[k] = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
        acc1[k] = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
    }
#endif

    for (uint ic0 = 0u; ic0 < IC; ic0 += 16u) {
#if CONV1X1_MODE == 2
        // 64 pixels (4x16) x 16 bytes -> threads 0..63 each load 1 full pixel (16B) via Load4!
        if (gidx < 64u) {
            uint ry = gidx >> 4;
            uint rx = gidx & 15u;
            uint iy = y0 + ry;
            uint ix = x0 + rx;
            uint4 v4 = (iy < H && ix < W) ? InSrc.Load4((iy * W + ix) * IC + ic0) : uint4(0u, 0u, 0u, 0u);
            uint aIdx = gidx * 4u;
            gsA[aIdx + 0u] = v4.x;
            gsA[aIdx + 1u] = v4.y;
            gsA[aIdx + 2u] = v4.z;
            gsA[aIdx + 3u] = v4.w;
        }
#elif defined(TILE_OC_256)
        // 32 pixels x 16 bytes -> threads 0..31 each load 1 full pixel (16B) via Load4!
        if (gidx < 32u) {
            uint pIdx = pGroup + gidx;
            uint4 v4 = (pIdx < totalPixels) ? InSrc.Load4(pIdx * IC + ic0) : uint4(0u, 0u, 0u, 0u);
            uint aIdx = gidx * 4u;
            gsA[aIdx + 0u] = v4.x;
            gsA[aIdx + 1u] = v4.y;
            gsA[aIdx + 2u] = v4.z;
            gsA[aIdx + 3u] = v4.w;
        }
#else
        // 64 pixels x 16 bytes -> threads 0..63 each load 1 full pixel (16B) via Load4!
        if (gidx < 64u) {
            uint pIdx = pGroup + gidx;
            uint4 v4 = (pIdx < totalPixels) ? InSrc.Load4(pIdx * IC + ic0) : uint4(0u, 0u, 0u, 0u);
            uint aIdx = gidx * 4u;
            gsA[aIdx + 0u] = v4.x;
            gsA[aIdx + 1u] = v4.y;
            gsA[aIdx + 2u] = v4.z;
            gsA[aIdx + 3u] = v4.w;
        }
#endif
        GroupMemoryBarrierWithGroupSync();

#if defined(USE_FP8)
        auto matA0 = Matrix<ComponentType::F8_E4M3FN, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
            gsA, aOff0, 16u, MatrixLayout::RowMajor);
        auto matA1 = Matrix<ComponentType::F8_E4M3FN, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
            gsA, aOff1, 16u, MatrixLayout::RowMajor);
#else
        auto matA0 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
            gsA, aOff0, 16u, MatrixLayout::RowMajor);
        auto matA1 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
            gsA, aOff1, 16u, MatrixLayout::RowMajor);
#endif
        [unroll]
        for (uint k = 0u; k < C1X1_K_TILES; ++k) {
            uint ocSafe = min(ocBase + k * 16u, OCPadded - 16u);
#if defined(USE_FP8)
            auto matB = Matrix<ComponentType::F8_E4M3FN, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                Weights, ocSafe * IC + ic0, IC, MatrixLayout::ColMajor);
#else
            auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                Weights, ocSafe * IC + ic0, IC, MatrixLayout::ColMajor);
#endif
            acc0[k].MultiplyAccumulate(matA0, matB);
            acc1[k].MultiplyAccumulate(matA1, matB);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint cIdxBase = waveId * 256u;
#if CONV1X1_MODE == 2
    // LDS-aligned 2x2 pixel-shuffle + coalesced burst global store!
    // Each rowPair (Waves 0+1 for rows y0+0,y0+1; Waves 2+3 for rows y0+2,y0+3)
    // stages 2 output rows x 32 output cols x featDw dwords in gsShuffle, then writes
    // 100%-contiguous 128-byte coalesced bursts per wave to OutDst!
    uint featDw = featCPadded >> 2;
    uint outW   = W * 2u;
    uint g      = lane & 3u; // 0..3 subpixel (gy = g>>1, gx = g&1)
    uint gy     = g >> 1;
    uint gx     = g & 1u;
    uint validOutCols = min(32u, (W - x0) * 2u);
    uint validDws     = validOutCols * featDw;

    // Preload Scale/Bias for this lane's sub-pixel g across all 4 k tiles (hoisted across both rows!)
    float4 scK[4];
    float4 biK[4];
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        uint oc0 = ocBase + k * 16u;
        uint r0 = min(oc0 +  0u + g, OCPadded - 1u);
        uint r1 = min(oc0 +  4u + g, OCPadded - 1u);
        uint r2 = min(oc0 +  8u + g, OCPadded - 1u);
        uint r3 = min(oc0 + 12u + g, OCPadded - 1u);
        scK[k] = float4(ScaleBuf[r0], ScaleBuf[r1], ScaleBuf[r2], ScaleBuf[r3]);
        biK[k] = float4(BiasBuf[r0],  BiasBuf[r1],  BiasBuf[r2],  BiasBuf[r3]);
    }

    // Pass 0: input rows y0 + rowPair*2 (acc0)
    // Pass 1: input rows y0 + rowPair*2 + 1 (acc1)
    [unroll]
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint iy = y0 + rowPair * 2u + pass;
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint oc0 = ocBase + k * 16u;
            uint outDw = ocHalf * 4u + k;
            if (pass == 0u) {
                acc0[k].Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
            } else {
                acc1[k].Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
            }
            GroupMemoryBarrier();

            if (iy < H && outDw < featDw) {
                uint ldsRowBase = (rowPair * 2u + gy) * 32u * featDw;
                [unroll]
                for (uint step = 0u; step < 2u; ++step) {
                    uint i = lane + step * 32u;
                    uint p = i >> 2; // 0..15 input col
                    if (x0 + p < W) {
                        uint baseIdx = cIdxBase + p * 16u + g;
                        float4 v4 = float4(gsC[baseIdx + 0u], gsC[baseIdx + 4u],
                                           gsC[baseIdx + 8u], gsC[baseIdx + 12u]) * scK[k] + biK[k];
                        uint e0 = (oc0 +  0u + g < OC) ? floatToE3M4Byte(v4.x) : 0u;
                        uint e1 = (oc0 +  4u + g < OC) ? floatToE3M4Byte(v4.y) : 0u;
                        uint e2 = (oc0 +  8u + g < OC) ? floatToE3M4Byte(v4.z) : 0u;
                        uint e3 = (oc0 + 12u + g < OC) ? floatToE3M4Byte(v4.w) : 0u;
                        uint packed = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
                        uint outCol = p * 2u + gx;
                        gsShuffle[ldsRowBase + outCol * featDw + outDw] = packed;
                    }
                }
            }
            GroupMemoryBarrier();
        }

        // Wait for both ocHalf waves in each rowPair to finish staging gsShuffle
        GroupMemoryBarrierWithGroupSync();

        // Coalesced linear global store: ocHalf==0 writes gy=0 row, ocHalf==1 writes gy=1 row!
        if (iy < H) {
            uint oh = iy * 2u + ocHalf;
            uint ldsReadBase = (rowPair * 2u + ocHalf) * 32u * featDw;
            uint dstRowByteBase = (oh * outW + x0 * 2u) * featCPadded;
            for (uint d = lane; d < validDws; d += 32u) {
                OutDst.Store(dstRowByteBase + d * 4u, gsShuffle[ldsReadBase + d]);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
#else
    uint dw = lane & 3u;
    [unroll]
    for (uint k = 0u; k < C1X1_K_TILES; ++k) {
        uint oc0 = ocBase + k * 16u;
        uint oBase = min(oc0, OCPadded - 16u) + dw * 4u;
        float4 sc = float4(ScaleBuf[oBase + 0u], ScaleBuf[oBase + 1u], ScaleBuf[oBase + 2u], ScaleBuf[oBase + 3u]);
        float4 bi = float4(BiasBuf[oBase + 0u],  BiasBuf[oBase + 1u],  BiasBuf[oBase + 2u],  BiasBuf[oBase + 3u]);

        acc0[k].Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();
        emitTile16x16(p0, oc0, totalPixels, cIdxBase, lane, sc, bi);
        GroupMemoryBarrier();

        acc1[k].Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();
        emitTile16x16(p0 + 16u, oc0, totalPixels, cIdxBase, lane, sc, bi);
        GroupMemoryBarrier();
    }
#endif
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
    if (p0 >= totalPixels || oc0 >= OCPadded) return;

#if defined(USE_FP8)
    auto acc = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, MatrixScope::ThreadGroup>::Splat(0.0f);
#else
    auto acc = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::ThreadGroup>::Splat(0);
#endif

    uint ic0 = 0u;
    do {
        for (uint i = gidx; i < 64u; i += 32u) {
            uint p  = i >> 2;
            uint dw = i & 3u;
            uint pIdx = p0 + p;
            gsA[i] = (pIdx < totalPixels) ? InSrc.Load(pIdx * IC + ic0 + dw * 4u) : 0u;
        }
        GroupMemoryBarrierWithGroupSync();

#if defined(USE_FP8)
        auto matA = Matrix<ComponentType::F8_E4M3FN, 16, 16, MatrixUse::A, MatrixScope::ThreadGroup>::Load(
            gsA, 0u, 16u, MatrixLayout::RowMajor);
        auto matB = Matrix<ComponentType::F8_E4M3FN, 16, 16, MatrixUse::B, MatrixScope::ThreadGroup>::Load<16>(
            Weights, oc0 * IC + ic0, IC, MatrixLayout::ColMajor);
#else
        auto matA = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::ThreadGroup>::Load(
            gsA, 0u, 16u, MatrixLayout::RowMajor);
        auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::ThreadGroup>::Load<16>(
            Weights, oc0 * IC + ic0, IC, MatrixLayout::ColMajor);
#endif
        acc.MultiplyAccumulate(matA, matB);
        GroupMemoryBarrierWithGroupSync();
        ic0 += 16u;
    } while (ic0 < IC);

    acc.Store(gsC, 0u, 16u, MatrixLayout::RowMajor);
    GroupMemoryBarrierWithGroupSync();

    if (mode != 2u) {
        for (uint i = gidx; i < 64u; i += 32u) {
            uint p  = i >> 2;
            uint dw = i & 3u;
            uint pIdx = p0 + p;
            uint oBase = oc0 + dw * 4u;
            if (pIdx < totalPixels && oBase < OC) {
                uint resWord = (mode == 1u) ? InRes.Load(pIdx * OC + oBase) : 0u;
#if defined(USE_FP8)
                uint cBase = dw * 4u;
                float4 v4;
                v4.x = gsC[p * 16u + cBase + 0u] * ScaleBuf[oBase + 0u] + BiasBuf[oBase + 0u];
                v4.y = gsC[p * 16u + cBase + 1u] * ScaleBuf[oBase + 1u] + BiasBuf[oBase + 1u];
                v4.z = gsC[p * 16u + cBase + 2u] * ScaleBuf[oBase + 2u] + BiasBuf[oBase + 2u];
                v4.w = gsC[p * 16u + cBase + 3u] * ScaleBuf[oBase + 3u] + BiasBuf[oBase + 3u];
                if (mode == 1u) {
                    float4 rf = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(resWord)).Data;
                    v4 += rf * resScale;
                }
                uint packed = Convert<ComponentType::F8_E4M3FN, ComponentType::F32>(clamp(v4, 0.0f, 255.0f)).Data.x;
#else
                uint packed = 0u;
                [unroll]
                for (uint b = 0u; b < 4u; ++b) {
                    uint o = dw * 4u + b;
                    float v = float(gsC[p * 16u + o]) * ScaleBuf[oc0 + o] + BiasBuf[oc0 + o];
                    if (mode == 1u) {
                        uint rByte = (resWord >> (b * 8u)) & 0xFFu;
                        v += float(rByte) * resScale;
                    }
                    uint q = uint(clamp(round(v), 0.0f, 255.0f));
                    packed |= (q << (b * 8u));
                }
#endif
                OutDst.Store(pIdx * OC + oBase, packed);
            }
        }
    } else {
        uint c0 = oc0 >> 2;
        uint outW = W * 2u;
        for (uint i = gidx; i < 64u; i += 32u) {
            uint p = i >> 2;
            uint g = i & 3u;
            uint pIdx = p0 + p;
            if (pIdx < totalPixels && c0 < featCPadded) {
                uint h = pIdx / W;
                uint w = pIdx % W;
                uint oh = h * 2u + (g >> 1);
                uint ow = w * 2u + (g & 1u);

                uint packed = 0u;
                [unroll]
                for (uint fc = 0u; fc < 4u; ++fc) {
                    uint rawChLocal = fc * 4u + g;
                    uint rawChGlobal = oc0 + rawChLocal;
                    uint e3m4 = 0u;
                    if (rawChGlobal < OC) {
                        float v = float(gsC[p * 16u + rawChLocal]) * ScaleBuf[rawChGlobal] + BiasBuf[rawChGlobal];
                        e3m4 = floatToE3M4Byte(v);
                    }
                    packed |= (e3m4 << (fc * 8u));
                }
                uint outByteOff = (oh * outW + ow) * featCPadded + c0;
                OutDst.Store(outByteOff, packed);
            }
        }
    }
}

#endif
