// OIDN 3 Spatial 3x3 Quantized Convolution using DX12 SM 6.10 LinearAlgebra (dx::linalg::Matrix)
// Computes: optional UpsampleAdd(upSrc, src) -> Conv3x3 (U8xI8->I32)
//           -> float(acc) * scale + bias -> round-to-nearest-even -> clamp[0..255] -> U8 HWC.
//
// Weights layout: [9][OC][IC] ColumnMajor per 3x3 tap (converted on GPU via ConvertLinearAlgebraMatrix).
// Compile-time specialization:
//   USE_WAVE_SCOPE   : Multi-wave 2D-halo LDS Wave32 path (else ThreadGroup)
//   CONV3X3_UPSRC    : 0 = plain 3x3, 1 = fused UpsampleAdd(InUpSrc) + 3x3
//   CONV3X3_OC_TILE  : 128 (16-wave [512]), 96 (12-wave [384], 0% wasted WMMAs for OC=96/192)
//   CONV3X3_STATIC_IC: 0 = dynamic CB IC, or compile-time constant (e.g. 32 for enc0, 128 for enc1/dec0/dec1)
//   CONV3X3_STATIC_OC: 0 = dynamic CB OC, or compile-time constant (e.g. 128)
#if !defined(CONV3X3_UPSRC)
  #define CONV3X3_UPSRC 0
#endif
#if !defined(CONV3X3_OC_TILE)
  #define CONV3X3_OC_TILE 128
#endif
#if !defined(CONV3X3_STATIC_IC)
  #define CONV3X3_STATIC_IC 0
#endif
#if !defined(CONV3X3_STATIC_OC)
  #define CONV3X3_STATIC_OC 0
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

ByteAddressBuffer       InSrc    : register(t0); // [H][W][IC] U8 HWC
ByteAddressBuffer       InUpSrc  : register(t1); // [upH][upW][IC] U8 HWC (optional)
ByteAddressBuffer       Weights  : register(t2); // [9][OC][IC] I8 ColMajor per tap
StructuredBuffer<float> ScaleBuf : register(t3); // [OC]
StructuredBuffer<float> BiasBuf  : register(t4); // [OC]

RWByteAddressBuffer     OutDst   : register(u0); // [H][W][OC] U8 HWC

#if defined(USE_WAVE_SCOPE)

#if CONV3X3_STATIC_IC > 0
  #define C3_IC uint(CONV3X3_STATIC_IC)
#else
  #define C3_IC IC
#endif
#if CONV3X3_STATIC_OC > 0
  #define C3_OC uint(CONV3X3_STATIC_OC)
#else
  #define C3_OC OC
#endif

#if CONV3X3_OC_TILE == 96
  // 12 waves [384] (3x4 SIMDs balanced) = 2 rowQuads (4 rows each) x 6 OC-sixths (16 OC each)
  // Each wave computes 4 rows x 16 OC = 4 accumulators (32 VGPRs), 4 WMMAs per matB load, 0% waste!
  #define NUM_OC_WAVES 6u
  #define TOTAL_WAVES  12u
  #define WG_THREADS   384
#elif CONV3X3_OC_TILE == 64
  // 8 waves [256] (Lite-A OC=64) = 2 rowQuads (4 rows each) x 4 OC-quarters (16 OC each)
  // Each wave computes 4 rows x 16 OC = 4 accumulators (32 VGPRs), 4 WMMAs per matB load, 0% waste!
  #define NUM_OC_WAVES 4u
  #define TOTAL_WAVES  8u
  #define WG_THREADS   256
#elif CONV3X3_OC_TILE == 48
  // 6 waves [192] (Lite-B OC=48) = 2 rowQuads (4 rows each) x 3 OC-thirds (16 OC each)
  // Each wave computes 4 rows x 16 OC = 4 accumulators (32 VGPRs), 4 WMMAs per matB load, 0% waste!
  #define NUM_OC_WAVES 3u
  #define TOTAL_WAVES  6u
  #define WG_THREADS   192
#else
  // 16 waves [512] (4x4 SIMDs balanced) = 2 rowQuads (4 rows each) x 8 OC-eighths (16 OC each)
  // Each wave computes 4 rows x 16 OC = 4 accumulators (32 VGPRs), 4 WMMAs per matB load, 0% waste!
  #define NUM_OC_WAVES 8u
  #define TOTAL_WAVES  16u
  #define WG_THREADS   512
#endif

// 2 K-slices x 10 rows x 18 cols x 16 bytes = 1,440 uints (5,760 bytes)
// 360 active threads load 32 contiguous bytes/pixel per ic0+=32 step -> 2x fewer barriers & 2x coalescing!
groupshared uint gsHalo[2 * 10 * 18 * 4];
groupshared int  gsC[TOTAL_WAVES * 256];

uint satAddU8x4(uint s, uint u) {
    uint b0 = min(255u, (s & 0xFFu) + (u & 0xFFu));
    uint b1 = min(255u, ((s >> 8) & 0xFFu) + ((u >> 8) & 0xFFu));
    uint b2 = min(255u, ((s >> 16) & 0xFFu) + ((u >> 16) & 0xFFu));
    uint b3 = min(255u, ((s >> 24) & 0xFFu) + ((u >> 24) & 0xFFu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

[WaveSize(32)]
[numthreads(WG_THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    uint x0      = gid.x * 16u;
    uint y0      = gid.y * 8u;
#if CONV3X3_STATIC_OC == CONV3X3_OC_TILE
    if (x0 >= W || y0 >= H) return;
    uint ocGroup = 0u;
#else
    uint ocGroup = gid.z * uint(CONV3X3_OC_TILE);
    if (x0 >= W || y0 >= H || ocGroup >= C3_OC) return;
#endif

    uint waveId  = gidx >> 5;
    uint lane    = gidx & 31u;
    uint rowQuad = (waveId >= NUM_OC_WAVES) ? 1u : 0u; // 0 => rows (0..3), 1 => rows (4..7)
    uint ocWave  = waveId - rowQuad * NUM_OC_WAVES;    // 0 .. NUM_OC_WAVES-1
#if CONV3X3_STATIC_OC == CONV3X3_OC_TILE
    uint oc0 = ocWave * 16u;
    uint ocSafe = oc0;
#else
    uint oc0     = ocGroup + ocWave * 16u;
    uint ocSafe  = min(oc0, C3_OC - 16u);
#endif

    auto acc0 = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
    auto acc1 = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
    auto acc2 = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
    auto acc3 = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);

    uint tapBytes   = C3_OC * 16u;
    uint sliceBytes = 9u * tapBytes;
    uint ocBytes    = ocSafe * 16u;
    uint baseRow    = rowQuad * 4u;

#if CONV3X3_STATIC_IC == 32
    // Single-pass IC=32 specialization (enc0.spat_conv): zero K-loop, zero live halo-address VGPRs across WMMA!
    {
        if (gidx < 360u) {
            uint haloPix = gidx >> 1;
            uint haloSub = gidx & 1u;
            uint ry = haloPix / 18u;
            uint rx = haloPix - ry * 18u;
            int ih = int(y0) + int(ry) - 1;
            int iw = int(x0) + int(rx) - 1;
            uint4 val4 = uint4(0u, 0u, 0u, 0u);
            if (ih >= 0 && ih < int(H) && iw >= 0 && iw < int(W)) {
                uint srcOff = (uint(ih) * W + uint(iw)) * 32u + haloSub * 16u;
                uint4 s4 = InSrc.Load4(srcOff);
  #if CONV3X3_UPSRC == 1
                uint upOff = (uint(ih >> 1) * upW + uint(iw >> 1)) * 32u + haloSub * 16u;
                uint4 u4 = InUpSrc.Load4(upOff);
                val4.x = satAddU8x4(s4.x, u4.x);
                val4.y = satAddU8x4(s4.y, u4.y);
                val4.z = satAddU8x4(s4.z, u4.z);
                val4.w = satAddU8x4(s4.w, u4.w);
  #else
                val4 = s4;
  #endif
            }
            uint haloDstOff = (haloSub * 180u + haloPix) * 4u;
            gsHalo[haloDstOff + 0u] = val4.x;
            gsHalo[haloDstOff + 1u] = val4.y;
            gsHalo[haloDstOff + 2u] = val4.z;
            gsHalo[haloDstOff + 3u] = val4.w;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint sub = 0u; sub < 2u; ++sub) {
        uint haloByteBase = sub * (180u * 16u);
        uint sliceBase = sub * sliceBytes + ocBytes;
        [unroll]
        for (uint kw = 0u; kw < 3u; ++kw) {
            uint o0 = haloByteBase + ((baseRow + 0u) * 18u + kw) * 16u;
            uint o1 = haloByteBase + ((baseRow + 1u) * 18u + kw) * 16u;
            uint o2 = haloByteBase + ((baseRow + 2u) * 18u + kw) * 16u;
            uint o3 = haloByteBase + ((baseRow + 3u) * 18u + kw) * 16u;
            uint o4 = haloByteBase + ((baseRow + 4u) * 18u + kw) * 16u;
            uint o5 = haloByteBase + ((baseRow + 5u) * 18u + kw) * 16u;

            auto m0 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(gsHalo, o0, 16u, MatrixLayout::RowMajor);
            auto m1 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(gsHalo, o1, 16u, MatrixLayout::RowMajor);
            auto m2 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(gsHalo, o2, 16u, MatrixLayout::RowMajor);
            auto m3 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(gsHalo, o3, 16u, MatrixLayout::RowMajor);
            // kh = 0
            {
                auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                    Weights, sliceBase + kw * tapBytes, 16u, MatrixLayout::ColMajor);
                acc0.MultiplyAccumulate(m0, matB);
                acc1.MultiplyAccumulate(m1, matB);
                acc2.MultiplyAccumulate(m2, matB);
                acc3.MultiplyAccumulate(m3, matB);
            }
            // kh = 1 (reuses m1, m2, m3; loads only row 4 into m0!)
            m0 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(gsHalo, o4, 16u, MatrixLayout::RowMajor);
            {
                auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                    Weights, sliceBase + (3u + kw) * tapBytes, 16u, MatrixLayout::ColMajor);
                acc0.MultiplyAccumulate(m1, matB);
                acc1.MultiplyAccumulate(m2, matB);
                acc2.MultiplyAccumulate(m3, matB);
                acc3.MultiplyAccumulate(m0, matB);
            }
            // kh = 2 (reuses m2, m3, m0; loads only row 5 into m1!)
            m1 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(gsHalo, o5, 16u, MatrixLayout::RowMajor);
            {
                auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                    Weights, sliceBase + (6u + kw) * tapBytes, 16u, MatrixLayout::ColMajor);
                acc0.MultiplyAccumulate(m2, matB);
                acc1.MultiplyAccumulate(m3, matB);
                acc2.MultiplyAccumulate(m0, matB);
                acc3.MultiplyAccumulate(m1, matB);
            }
        }
    }
#else
    // 10x18 = 180 halo pixels x 2 K-slices (32B/pixel) = 360 threads <= WG_THREADS (384/512)!
    // Even threads load sub=0 (+0B), odd threads load sub=1 (+16B) for contiguous 32B/pixel bursts.
    bool haloValid = (gidx < 360u);
    bool haloInBounds = false;
    uint haloPix = gidx >> 1;
    uint haloSub = gidx & 1u;
    uint haloSrcBase = 0u;
  #if CONV3X3_UPSRC == 1
    uint haloUpBase  = 0u;
  #endif
    if (haloValid) {
        uint ry = haloPix / 18u;
        uint rx = haloPix - ry * 18u;
        int ih = int(y0) + int(ry) - 1;
        int iw = int(x0) + int(rx) - 1;
        if (ih >= 0 && ih < int(H) && iw >= 0 && iw < int(W)) {
            haloInBounds = true;
            haloSrcBase = (uint(ih) * W + uint(iw)) * C3_IC + haloSub * 16u;
  #if CONV3X3_UPSRC == 1
            haloUpBase  = (uint(ih >> 1) * upW + uint(iw >> 1)) * C3_IC + haloSub * 16u;
  #endif
        }
    }
    uint haloDstOff = (haloSub * 180u + haloPix) * 4u;

    [loop]
    for (uint ic0 = 0u; ic0 < C3_IC; ic0 += 32u) {
  #if WG_THREADS < 360
        for (uint hg = gidx; hg < 360u; hg += uint(WG_THREADS)) {
            uint hPix = hg >> 1;
            uint hSub = hg & 1u;
            uint ry   = hPix / 18u;
            uint rx   = hPix - ry * 18u;
            int ih    = int(y0) + int(ry) - 1;
            int iw    = int(x0) + int(rx) - 1;
            uint4 val4 = uint4(0u, 0u, 0u, 0u);
            if ((ic0 + hSub * 16u) < C3_IC && ih >= 0 && ih < int(H) && iw >= 0 && iw < int(W)) {
                uint4 s4 = InSrc.Load4((uint(ih) * W + uint(iw)) * C3_IC + hSub * 16u + ic0);
    #if CONV3X3_UPSRC == 1
                uint4 u4 = InUpSrc.Load4((uint(ih >> 1) * upW + uint(iw >> 1)) * C3_IC + hSub * 16u + ic0);
                val4.x = satAddU8x4(s4.x, u4.x);
                val4.y = satAddU8x4(s4.y, u4.y);
                val4.z = satAddU8x4(s4.z, u4.z);
                val4.w = satAddU8x4(s4.w, u4.w);
    #else
                val4 = s4;
    #endif
            }
            uint dstOff = (hSub * 180u + hPix) * 4u;
            gsHalo[dstOff + 0u] = val4.x;
            gsHalo[dstOff + 1u] = val4.y;
            gsHalo[dstOff + 2u] = val4.z;
            gsHalo[dstOff + 3u] = val4.w;
        }
  #else
        if (haloValid) {
            uint4 val4 = uint4(0u, 0u, 0u, 0u);
            if (haloInBounds && (ic0 + haloSub * 16u) < C3_IC) {
                uint4 s4 = InSrc.Load4(haloSrcBase + ic0);
  #if CONV3X3_UPSRC == 1
                uint4 u4 = InUpSrc.Load4(haloUpBase + ic0);
                val4.x = satAddU8x4(s4.x, u4.x);
                val4.y = satAddU8x4(s4.y, u4.y);
                val4.z = satAddU8x4(s4.z, u4.z);
                val4.w = satAddU8x4(s4.w, u4.w);
  #else
                val4 = s4;
  #endif
            }
            gsHalo[haloDstOff + 0u] = val4.x;
            gsHalo[haloDstOff + 1u] = val4.y;
            gsHalo[haloDstOff + 2u] = val4.z;
            gsHalo[haloDstOff + 3u] = val4.w;
        }
  #endif
        GroupMemoryBarrierWithGroupSync();

        // Process both 16-channel K-slices from gsHalo before the next barrier!
        [unroll]
        for (uint sub = 0u; sub < 2u; ++sub) {
            if (ic0 + sub * 16u >= C3_IC) break;
            uint haloByteBase = sub * (180u * 16u);
            uint sliceBase = ((ic0 >> 4) + sub) * sliceBytes + ocBytes;
            [unroll]
            for (uint kw = 0u; kw < 3u; ++kw) {
                uint o0 = haloByteBase + ((baseRow + 0u) * 18u + kw) * 16u;
                uint o1 = haloByteBase + ((baseRow + 1u) * 18u + kw) * 16u;
                uint o2 = haloByteBase + ((baseRow + 2u) * 18u + kw) * 16u;
                uint o3 = haloByteBase + ((baseRow + 3u) * 18u + kw) * 16u;
                uint o4 = haloByteBase + ((baseRow + 4u) * 18u + kw) * 16u;
                uint o5 = haloByteBase + ((baseRow + 5u) * 18u + kw) * 16u;

                auto m0 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(gsHalo, o0, 16u, MatrixLayout::RowMajor);
                auto m1 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(gsHalo, o1, 16u, MatrixLayout::RowMajor);
                auto m2 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(gsHalo, o2, 16u, MatrixLayout::RowMajor);
                auto m3 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(gsHalo, o3, 16u, MatrixLayout::RowMajor);
                // kh = 0
                {
                    auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                        Weights, sliceBase + kw * tapBytes, 16u, MatrixLayout::ColMajor);
                    acc0.MultiplyAccumulate(m0, matB);
                    acc1.MultiplyAccumulate(m1, matB);
                    acc2.MultiplyAccumulate(m2, matB);
                    acc3.MultiplyAccumulate(m3, matB);
                }
                // kh = 1 (reuses m1, m2, m3; loads only row 4 into m0!)
                m0 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(gsHalo, o4, 16u, MatrixLayout::RowMajor);
                {
                    auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                        Weights, sliceBase + (3u + kw) * tapBytes, 16u, MatrixLayout::ColMajor);
                    acc0.MultiplyAccumulate(m1, matB);
                    acc1.MultiplyAccumulate(m2, matB);
                    acc2.MultiplyAccumulate(m3, matB);
                    acc3.MultiplyAccumulate(m0, matB);
                }
                // kh = 2 (reuses m2, m3, m0; loads only row 5 into m1!)
                m1 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(gsHalo, o5, 16u, MatrixLayout::RowMajor);
                {
                    auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                        Weights, sliceBase + (6u + kw) * tapBytes, 16u, MatrixLayout::ColMajor);
                    acc0.MultiplyAccumulate(m2, matB);
                    acc1.MultiplyAccumulate(m3, matB);
                    acc2.MultiplyAccumulate(m0, matB);
                    acc3.MultiplyAccumulate(m1, matB);
                }
            }
        }
        if (ic0 + 32u < C3_IC) GroupMemoryBarrierWithGroupSync();
    }
#endif

    uint cIdxBase = waveId * 256u;
    uint dw = lane & 3u;
    uint cBase = dw * 4u;
    uint oBase = ocSafe + cBase;
    float4 sc = float4(ScaleBuf[oBase + 0u], ScaleBuf[oBase + 1u], ScaleBuf[oBase + 2u], ScaleBuf[oBase + 3u]);
    float4 bi = float4(BiasBuf[oBase + 0u],  BiasBuf[oBase + 1u],  BiasBuf[oBase + 2u],  BiasBuf[oBase + 3u]);

#if CONV3X3_OC_TILE == 96 || CONV3X3_OC_TILE == 48
    // OC=96/48: wave-local epilogue avoids cross-WG sync & non-power-of-two division
    uint oy0 = y0 + baseRow;
    [unroll]
    for (uint r = 0u; r < 4u; ++r) {
        if (r == 0u)      acc0.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        else if (r == 1u) acc1.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        else if (r == 2u) acc2.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        else              acc3.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();

        uint oy = oy0 + r;
        if (oy < H && oc0 < OC) {
            [unroll]
            for (uint step = 0u; step < 2u; ++step) {
                uint px = (lane + step * 32u) >> 2;
                uint ox = x0 + px;
                if (ox < W) {
                    uint baseIdx = cIdxBase + px * 16u + cBase;
                    float4 v4 = float4(gsC[baseIdx + 0u], gsC[baseIdx + 1u], gsC[baseIdx + 2u], gsC[baseIdx + 3u]) * sc + bi;
                    uint4 q4 = uint4(clamp(round(v4), 0.0f, 255.0f));
                    uint packed = q4.x | (q4.y << 8) | (q4.z << 16) | (q4.w << 24);
                    OutDst.Store((oy * W + ox) * OC + oc0 + cBase, packed);
                }
            }
        }
        if (r < 3u) GroupMemoryBarrier();
    }
#else
    // OC=128 (16 waves): wave-local quantize -> 2-barrier 16KB gsC staging -> 100%-active 512-thread Store4!
    // Cuts WG barriers from 7 -> 2 and eliminates idle threads during OutDst.Store4 with 0 extra LDS.
    uint q[4][2];
    [unroll]
    for (uint r = 0u; r < 4u; ++r) {
        if (r == 0u)      acc0.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        else if (r == 1u) acc1.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        else if (r == 2u) acc2.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        else              acc3.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();

        [unroll]
        for (uint step = 0u; step < 2u; ++step) {
            uint px = (lane + step * 32u) >> 2;
            uint baseIdx = cIdxBase + px * 16u + cBase;
            float4 v4 = float4(gsC[baseIdx + 0u], gsC[baseIdx + 1u], gsC[baseIdx + 2u], gsC[baseIdx + 3u]) * sc + bi;
            uint4 q4 = uint4(clamp(round(v4), 0.0f, 255.0f));
            q[r][step] = q4.x | (q4.y << 8) | (q4.z << 16) | (q4.w << 24);
        }
        if (r < 3u) GroupMemoryBarrier();
    }
    GroupMemoryBarrierWithGroupSync();

    uint ocLocalDw = ocWave * 4u + dw;
    [unroll]
    for (uint r = 0u; r < 4u; ++r) {
  #if CONV3X3_OC_TILE == 64
        uint rowOff = (baseRow + r) * 256u;
        [unroll]
        for (uint step = 0u; step < 2u; ++step) {
            uint px = (lane + step * 32u) >> 2;
            gsC[rowOff + px * 16u + ocLocalDw] = asint(q[r][step]);
        }
  #else
        uint rowOff = (baseRow + r) * 512u;
        [unroll]
        for (uint step = 0u; step < 2u; ++step) {
            uint px = (lane + step * 32u) >> 2;
            gsC[rowOff + px * 32u + ocLocalDw] = asint(q[r][step]);
        }
  #endif
    }
    GroupMemoryBarrierWithGroupSync();

  #if CONV3X3_OC_TILE == 64
    [unroll]
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint qIdx = gidx + pass * 256u;
        uint row  = qIdx >> 6;
        uint rem  = qIdx & 63u;
        uint px   = rem >> 2;
        uint c16  = (rem & 3u) << 4;
        uint oy   = y0 + row;
        uint ox   = x0 + px;
        if (oy < H && ox < W && (ocGroup + c16) < C3_OC) {
            uint sOff = qIdx * 4u;
            OutDst.Store4((oy * W + ox) * C3_OC + ocGroup + c16,
                uint4(asuint(gsC[sOff + 0u]), asuint(gsC[sOff + 1u]),
                      asuint(gsC[sOff + 2u]), asuint(gsC[sOff + 3u])));
        }
    }
  #else
    [unroll]
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint qIdx = gidx + pass * 512u;
        uint row  = qIdx >> 7;
        uint rem  = qIdx & 127u;
        uint px   = rem >> 3;
        uint c16  = (rem & 7u) << 4;
        uint oy   = y0 + row;
        uint ox   = x0 + px;
  #if CONV3X3_STATIC_OC == CONV3X3_OC_TILE
        if (oy < H && ox < W) {
            uint sOff = qIdx * 4u;
            OutDst.Store4((oy * W + ox) * C3_OC + c16,
                uint4(asuint(gsC[sOff + 0u]), asuint(gsC[sOff + 1u]),
                      asuint(gsC[sOff + 2u]), asuint(gsC[sOff + 3u])));
        }
  #else
        if (oy < H && ox < W && (ocGroup + c16) < C3_OC) {
            uint sOff = qIdx * 4u;
            OutDst.Store4((oy * W + ox) * C3_OC + ocGroup + c16,
                uint4(asuint(gsC[sOff + 0u]), asuint(gsC[sOff + 1u]),
                      asuint(gsC[sOff + 2u]), asuint(gsC[sOff + 3u])));
        }
  #endif
    }
  #endif
#endif
}

#else // ThreadGroup scope (e.g. WARP 1.0.23)

groupshared uint gsA[16 * 4];
groupshared int  gsC[16 * 16];

[numthreads(32, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    uint p0  = gid.x * 16u;
    uint oc0 = gid.y * 16u;
    uint totalPixels = H * W;
    if (p0 >= totalPixels || oc0 >= OC) return;

    auto acc = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::ThreadGroup>::Splat(0);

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
                            uint b0 = min(255u, (s & 0xFFu) + (u & 0xFFu));
                            uint b1 = min(255u, ((s >> 8) & 0xFFu) + ((u >> 8) & 0xFFu));
                            uint b2 = min(255u, ((s >> 16) & 0xFFu) + ((u >> 16) & 0xFFu));
                            uint b3 = min(255u, ((s >> 24) & 0xFFu) + ((u >> 24) & 0xFFu));
                            val = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                        } else {
                            val = s;
                        }
                    }
                }
                gsA[i] = val;
            }
            GroupMemoryBarrierWithGroupSync();

            uint wOffBytes = (((ic0 >> 4) * 9u + tap) * OC + oc0) * 16u;
            auto matA = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::ThreadGroup>::Load(
                gsA, 0u, 16u, MatrixLayout::RowMajor);
            auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::ThreadGroup>::Load<16>(
                Weights, wOffBytes, 16u, MatrixLayout::ColMajor);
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
            uint packed = 0u;
            [unroll]
            for (uint b = 0u; b < 4u; ++b) {
                uint o = cBase + b;
                float v = float(gsC[p * 16u + o]) * ScaleBuf[oc0 + o] + BiasBuf[oc0 + o];
                uint q = uint(clamp(round(v), 0.0f, 255.0f));
                packed |= (q << (b * 8u));
            }
            OutDst.Store(pIdx * OC + oc0 + dw * 4u, packed);
        }
    }
}

#endif
