// OIDN 3 Fused 1x1 Quantized Convolution (+ Residual + MaxPool2x2 / FeConv E3M4 PixelShuffle)
// using DX12 SM 6.10 LinearAlgebra (dx::linalg::Matrix, Wave32, U8 x I8 -> I32).
//
// Eliminates intermediate VRAM round-trips for bufTmpExpd (100-134 MB at 1080p),
// bufTmpProj (50 MB), and redundant residual reads (bufTmpSpat) by keeping the
// 2x16 pixel (32 px) tiles resident in LDS (+16B row padding to avoid bank conflicts).
//
// ThreadGroup configurations (tuned for RDNA 4 VGPR & LDS occupancy):
//   FUSE_MC == 192 : 4 Waves [128] (IC=OC=96,  EXPD_K_TILES=3, 10.5 KB LDS -> 2-buffer gsMid+gsC)
//   FUSE_MC == 256 : 8 Waves [256] (IC=OC=128, EXPD_K_TILES=2, 16.5 KB LDS -> 2-buffer gsMid+gsC, 7 WGs/WGP)
//   Stage 0 loads InSrc directly into gsC (eliminating gsIn); Stage 2 proj/pool/shuffle alias into gsMid.
//   Encoder (FUSE_TYPE==0) caches its 4/6-word residual from gsC in VGPRs (zero Stage 2 InSrc re-reads);
//   Decoder (FUSE_TYPE==2) reads its small L2-hot residual from InSrc in Stage 2 (zero extra VGPR pressure).
//
// Compile-time specializations:
//   FUSE_TYPE = 0 : Encoder (expd_conv -> proj_conv + res -> maxpool2x2)
//   FUSE_TYPE = 1 : Dec0    (expd_conv -> fe_conv E3M4 + 2x2 pixel_shuffle)
//   FUSE_TYPE = 2 : Dec1..3 (expd_conv -> proj_conv + res [OutDst0] -> fe_conv E3M4 + 2x2 pixel_shuffle [OutDst1])
//   FUSE_MC   = 192 (IC=OC=96) or 256 (IC=OC=128)
#if !defined(FUSE_TYPE)
  #define FUSE_TYPE 0
#endif
#if !defined(FUSE_MC)
  #define FUSE_MC 256
#endif

#include <dx/linalg.h>
#include "common.hlsli"

using namespace dx::linalg;

cbuffer Conv1x1FusedCB : register(b0) {
    uint H;
    uint W;
    uint IC;          // 96 (FUSE_MC==192) or 128 (FUSE_MC==256)
    uint MC;          // 192 or 256
    uint OC;          // proj OC (96 or 128)
    uint feOC;        // logical fe OC (120 or 56) for FUSE_TYPE==1,2
    uint feOCPadded;  // round_up(feOC, 16) (128 or 64)
    uint featCPadded; // round_up(feOC/4, 4) (32 or 16)
    float resScale;   // proj residual_scale
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

ByteAddressBuffer       InSrc     : register(t0); // [H][W][IC] U8 HWC
ByteAddressBuffer       ExpdW     : register(t1); // [MC][IC] I8 ColMajor
StructuredBuffer<float> ExpdScale : register(t2); // [MC]
StructuredBuffer<float> ExpdBias  : register(t3); // [MC]
ByteAddressBuffer       ProjW     : register(t4); // [OC][MC] I8 ColMajor (or FeW when FUSE_TYPE==1)
StructuredBuffer<float> ProjScale : register(t5); // [OC] (or FeScale when FUSE_TYPE==1)
StructuredBuffer<float> ProjBias  : register(t6); // [OC] (or FeBias when FUSE_TYPE==1)
ByteAddressBuffer       FeW       : register(t7); // [feOCPadded][OC] I8 ColMajor (FUSE_TYPE==2)
StructuredBuffer<float> FeScale   : register(t8); // [feOCPadded] (FUSE_TYPE==2)
StructuredBuffer<float> FeBias    : register(t9); // [feOCPadded] (FUSE_TYPE==2)

RWByteAddressBuffer     OutDst0   : register(u0); // OutPooled (0), OutFe (1), OutProj (2)
RWByteAddressBuffer     OutDst1   : register(u1); // OutFe (2)

#if FUSE_MC == 96
  // Lite-B Encoder (IC=OC=48, MC=96): 6 waves [192] = 2 rows x 3 oc-thirds (16 OC each), 0% waste!
  #define FUSE_IC      48u
  #define FUSE_IC_DW   12u
  #define FUSE_IC_Q    3u    // 48 / 16 bytes
  #define FUSE_IC_STR  64u   // +16B (+4 dw) LDS padding to avoid bank conflicts
  #define FUSE_IC_SDW  16u
  #define FUSE_MC_U    96u
  #define FUSE_MC_DW   24u
  #define FUSE_MC_STR  112u  // +16B (+4 dw) LDS padding
  #define FUSE_MC_SDW  28u
  #define PROJ_K_TILES 1u    // 6 waves = 2 rows x 3 oc-thirds x 16 OC = 48 OC
  #define FUSE_WAVES   6u
  #define FUSE_THREADS 192
  #define EXPD_K_TILES 1u    // 6 waves x 16 OC = 96
#elif FUSE_MC == 128
  #define FUSE_IC      64u
  #define FUSE_IC_DW   16u
  #define FUSE_IC_Q    4u    // 64 / 16 bytes
  #define FUSE_IC_STR  80u   // +16B (+4 dw) LDS padding to avoid bank conflicts
  #define FUSE_IC_SDW  20u
  #define FUSE_MC_U    128u
  #define FUSE_MC_DW   32u
  #define FUSE_MC_STR  144u  // +16B (+4 dw) LDS padding
  #define FUSE_MC_SDW  36u
  #define PROJ_K_TILES 2u    // 4 waves x 32 OC = 64 OC (2 rows x 2 ocHalf)
  #if FUSE_TYPE == 1
    // Dec0 (feOCPadded=128): 8 waves [256] -> 12.5 KB LDS, reuses existing Stage 2 verbatim!
    #define FUSE_WAVES   8u
    #define FUSE_THREADS 256
    #define EXPD_K_TILES 1u  // 8 waves x 16 OC = 128
  #else
    // Enc0 / Dec1 / Dec2: 4 waves [128] -> 8.5 KB LDS!
    #define FUSE_WAVES   4u
    #define FUSE_THREADS 128
    #define EXPD_K_TILES 2u  // 4 waves x 32 OC = 128
  #endif
#elif FUSE_MC == 192
  #define FUSE_IC      96u
  #define FUSE_IC_DW   24u
  #define FUSE_IC_Q    6u    // 96 / 16 bytes
  #define FUSE_IC_STR  112u  // +16B (+4 dw) LDS padding to avoid bank conflicts
  #define FUSE_IC_SDW  28u
  #define FUSE_MC_U    192u
  #define FUSE_MC_DW   48u
  #define FUSE_MC_STR  208u  // +16B (+4 dw) LDS padding
  #define FUSE_MC_SDW  52u
  #define PROJ_K_TILES 3u    // 4 waves x 48 OC = 96 OC (2 rows x 2 ocHalf)
  #define FUSE_WAVES   4u
  #define FUSE_THREADS 128
  #define EXPD_K_TILES 3u    // 4 waves x 48 OC = 192
#else
  #define FUSE_IC      128u
  #define FUSE_IC_DW   32u
  #define FUSE_IC_Q    8u    // 128 / 16 bytes
  #define FUSE_IC_STR  144u  // +16B (+4 dw) LDS padding (eliminates 16-way bank conflicts!)
  #define FUSE_IC_SDW  36u
  #define FUSE_MC_U    256u
  #define FUSE_MC_DW   64u
  #define FUSE_MC_STR  272u  // +16B (+4 dw) LDS padding (eliminates 16-way bank conflicts!)
  #define FUSE_MC_SDW  68u
  #define FUSE_WAVES   8u
  #define FUSE_THREADS 256
  #define EXPD_K_TILES 2u    // 8 waves x 32 OC = 256 (32 VGPRs)
#endif

// LDS working buffers for 32 pixels (2 rows x 16 cols) — ONLY 2 buffers (gsMid + gsC) for ALL fused types!
//   - FUSE_MC == 192 (4 waves): 6.5 KB gsMid + 4.0 KB gsC = 10.5 KB total LDS (down from 17.5-18.0 KB -> -42%!)
//   - FUSE_MC == 256 (8 waves): 8.5 KB gsMid + 8.0 KB gsC = 16.5 KB total LDS (down from 19.0-25.5 KB -> 7 WGs/WGP!)
//   - Stage 0 loads InSrc (3.5/4.5 KB) directly into gsC (4.0/8.0 KB); FUSE_TYPE==0 caches residual in VGPRs,
//     while FUSE_TYPE==2 reads small L2-hot InSrc in Stage 2 to avoid VGPR occupancy cliffs.
//   - Stage 2 proj / epilogue staging (gsProj / gsPool / gsShuffle) all alias into gsMid after Stage 2 reads it!
groupshared uint gsMid[32 * FUSE_MC_SDW];  // 6.5 KB (MC=192) or 8.5 KB (MC=256)
groupshared int  gsC[FUSE_WAVES * 256];    // 4.0 KB (4W) or 8.0 KB (8W); aliases gsIn during Stage 0/1 K-loop!

uint maxU8x4(uint a, uint b) {
    uint b0 = max(a & 0xFFu, b & 0xFFu);
    uint b1 = max((a >> 8) & 0xFFu, (b >> 8) & 0xFFu);
    uint b2 = max((a >> 16) & 0xFFu, (b >> 16) & 0xFFu);
    uint b3 = max((a >> 24) & 0xFFu, (b >> 24) & 0xFFu);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

uint quantize4(float4 v4) {
    uint4 q4 = uint4(clamp(round(v4), 0.0f, 255.0f));
    return q4.x | (q4.y << 8) | (q4.z << 16) | (q4.w << 24);
}

float4 unpackRes4(uint resWord) {
    return float4(resWord & 0xFFu, (resWord >> 8) & 0xFFu,
                  (resWord >> 16) & 0xFFu, (resWord >> 24) & 0xFFu);
}

[WaveSize(32)]
[numthreads(FUSE_THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    uint x0 = gid.x * 16u;
    uint y0 = gid.y * 2u;
    if (x0 >= W || y0 >= H) return;

    uint waveId   = gidx >> 5;
    uint lane     = gidx & 31u;
    uint cIdxBase = waveId * 256u;
    uint dw       = lane & 3u;

    // -------------------------------------------------------------------------
    // Stage 0: Coalesced 128-bit load of 32 pixels (2x16) x IC bytes directly into gsC
    // -------------------------------------------------------------------------
    {
        const uint totalQ = 32u * FUSE_IC_Q; // 192 (IC=96) or 256 (IC=128)
        for (uint q = gidx; q < totalQ; q += uint(FUSE_THREADS)) {
  #if FUSE_MC == 192
            uint pix = q / 6u;
            uint c16 = (q - pix * 6u) * 16u;
  #elif FUSE_MC == 96
            uint pix = q / 3u;
            uint c16 = (q - pix * 3u) * 16u;
  #elif FUSE_MC == 128
            uint pix = q >> 2;
            uint c16 = (q & 3u) << 4;
  #else
            uint pix = q >> 3;
            uint c16 = (q & 7u) << 4;
  #endif
            uint ry = pix >> 4;
            uint rx = pix & 15u;
            uint iy = y0 + ry;
            uint ix = x0 + rx;
            uint4 v4 = (iy < H && ix < W) ? InSrc.Load4((iy * W + ix) * FUSE_IC + c16) : uint4(0u, 0u, 0u, 0u);
            uint dstOff = pix * FUSE_IC_SDW + (c16 >> 2);
            gsC[dstOff + 0u] = asint(v4.x);
            gsC[dstOff + 1u] = asint(v4.y);
            gsC[dstOff + 2u] = asint(v4.z);
            gsC[dstOff + 3u] = asint(v4.w);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // -------------------------------------------------------------------------
    // Stage 1: expd_conv (32 px x IC from gsC -> 32 px x MC in gsMid)
    // -------------------------------------------------------------------------
#if FUSE_TYPE == 0
  #if FUSE_MC == 192 || FUSE_MC == 128 || FUSE_MC == 96
    uint resCached[PROJ_K_TILES][2];
  #else
    uint resCached0[2];
    uint resCached1[2];
  #endif
#endif
    {
        uint expdOcBase = waveId * (EXPD_K_TILES * 16u);
        Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> acc0[EXPD_K_TILES];
        Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> acc1[EXPD_K_TILES];
        [unroll] for (uint k = 0u; k < EXPD_K_TILES; ++k) {
            acc0[k] = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
            acc1[k] = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
        }

        [loop]
        for (uint ic0 = 0u; ic0 < FUSE_IC; ic0 += 16u) {
            auto matA0 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                gsC, ic0, FUSE_IC_STR, MatrixLayout::RowMajor);
            auto matA1 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                gsC, 16u * FUSE_IC_STR + ic0, FUSE_IC_STR, MatrixLayout::RowMajor);
            [unroll]
            for (uint k = 0u; k < EXPD_K_TILES; ++k) {
                uint oc0 = expdOcBase + k * 16u;
                auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                    ExpdW, ((ic0 >> 4) * FUSE_MC_U + oc0) * 16u, 16u, MatrixLayout::ColMajor);
                acc0[k].MultiplyAccumulate(matA0, matB);
                acc1[k].MultiplyAccumulate(matA1, matB);
            }
        }

        // Encoder (FUSE_TYPE==0) has plenty of VGPR headroom and huge InSrc (265 MB on enc0):
        // cache each lane's 4 (MC=256) or 6 (MC=192) residual words from gsC in VGPRs -> zero InSrc re-reads!
        // Decoder (FUSE_TYPE==2) has 3 stages (tighter VGPR budget) and small L2-hot InSrc -> read InSrc in Stage 2!
#if FUSE_TYPE == 0
  #if FUSE_MC == 192 || FUSE_MC == 128 || FUSE_MC == 96
        {
    #if FUSE_MC == 96
            uint row        = waveId / 3u;
            uint ocThird    = waveId - row * 3u;
            uint rowPixBase = row * 16u;
            uint ocBase     = ocThird * 16u;
    #else
            uint rowPixBase = (waveId >> 1) * 16u;
            uint ocBase     = (waveId & 1u) * (PROJ_K_TILES * 16u);
    #endif
            [unroll]
            for (uint k = 0u; k < PROJ_K_TILES; ++k) {
                uint oDw = (ocBase + k * 16u + dw * 4u) >> 2;
                [unroll]
                for (uint step = 0u; step < 2u; ++step) {
                    uint p = (lane + step * 32u) >> 2;
                    resCached[k][step] = asuint(gsC[(rowPixBase + p) * FUSE_IC_SDW + oDw]);
                }
            }
        }
  #else
        {
            uint oDw = (waveId * 16u + dw * 4u) >> 2;
            [unroll]
            for (uint step = 0u; step < 2u; ++step) {
                uint p = (lane + step * 32u) >> 2;
                resCached0[step] = asuint(gsC[p * FUSE_IC_SDW + oDw]);
                resCached1[step] = asuint(gsC[(16u + p) * FUSE_IC_SDW + oDw]);
            }
        }
  #endif
#endif
        // All waves finished reading gsIn from gsC -> now safely reuse gsC for accumulator drain!
        GroupMemoryBarrierWithGroupSync();

        // Quantize Stage 1 accumulators directly into gsMid (zero VRAM traffic!)
        uint cBase = dw * 4u;
        [unroll]
        for (uint k = 0u; k < EXPD_K_TILES; ++k) {
            uint oc0   = expdOcBase + k * 16u;
            uint oBase = oc0 + cBase;
            uint oDw   = oBase >> 2;
            float4 sc  = float4(ExpdScale[oBase + 0u], ExpdScale[oBase + 1u], ExpdScale[oBase + 2u], ExpdScale[oBase + 3u]);
            float4 bi  = float4(ExpdBias[oBase + 0u],  ExpdBias[oBase + 1u],  ExpdBias[oBase + 2u],  ExpdBias[oBase + 3u]);

            acc0[k].Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll]
            for (uint step = 0u; step < 2u; ++step) {
                uint p = (lane + step * 32u) >> 2;
                uint b = cIdxBase + p * 16u + cBase;
                float4 v4 = float4(gsC[b + 0u], gsC[b + 1u], gsC[b + 2u], gsC[b + 3u]) * sc + bi;
                gsMid[p * FUSE_MC_SDW + oDw] = quantize4(v4);
            }
            GroupMemoryBarrier();

            acc1[k].Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll]
            for (uint step = 0u; step < 2u; ++step) {
                uint p = (lane + step * 32u) >> 2;
                uint b = cIdxBase + p * 16u + cBase;
                float4 v4 = float4(gsC[b + 0u], gsC[b + 1u], gsC[b + 2u], gsC[b + 3u]) * sc + bi;
                gsMid[(16u + p) * FUSE_MC_SDW + oDw] = quantize4(v4);
            }
            GroupMemoryBarrier();
        }
    }
    GroupMemoryBarrierWithGroupSync();

#if FUSE_TYPE == 0
    // =========================================================================
    // FUSE_TYPE == 0: Encoder Stage 2 (proj_conv + VGPR-cached residual + maxpool2x2)
    // =========================================================================
  #if FUSE_MC == 192 || FUSE_MC == 128 || FUSE_MC == 96
    // 4 waves (MC=192/128) or 6 waves (MC=96): each wave computes 1 row x (PROJ_K_TILES * 16) OC
    {
    #if FUSE_MC == 96
        uint row    = waveId / 3u;
        uint ocPart = waveId - row * 3u;
        uint ocBase = ocPart * 16u;
    #else
        uint row    = waveId >> 1;
        uint ocHalf = waveId & 1u;
        uint ocBase = ocHalf * (PROJ_K_TILES * 16u);
    #endif
        uint aRowOff = row * 16u * FUSE_MC_STR;
        Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> acc[PROJ_K_TILES];
        [unroll] for (uint k = 0u; k < PROJ_K_TILES; ++k)
            acc[k] = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);

        [loop]
        for (uint mc0 = 0u; mc0 < FUSE_MC_U; mc0 += 16u) {
            auto matA = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                gsMid, aRowOff + mc0, FUSE_MC_STR, MatrixLayout::RowMajor);
            [unroll]
            for (uint k = 0u; k < PROJ_K_TILES; ++k) {
                uint oc0 = ocBase + k * 16u;
                auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                    ProjW, ((mc0 >> 4) * FUSE_IC + oc0) * 16u, 16u, MatrixLayout::ColMajor);
                acc[k].MultiplyAccumulate(matA, matB);
            }
        }

        // All waves finished reading gsMid -> reuse gsMid[0..895] as gsProj!
        GroupMemoryBarrierWithGroupSync();

        uint cBase = dw * 4u;
        uint rowPixBase = row * 16u;
        [unroll]
        for (uint k = 0u; k < PROJ_K_TILES; ++k) {
            uint oc0   = ocBase + k * 16u;
            uint oBase = oc0 + cBase;
            uint oDw   = oBase >> 2;
            float4 sc  = float4(ProjScale[oBase + 0u], ProjScale[oBase + 1u], ProjScale[oBase + 2u], ProjScale[oBase + 3u]);
            float4 bi  = float4(ProjBias[oBase + 0u],  ProjBias[oBase + 1u],  ProjBias[oBase + 2u],  ProjBias[oBase + 3u]);

            acc[k].Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll]
            for (uint step = 0u; step < 2u; ++step) {
                uint p = (lane + step * 32u) >> 2;
                uint b = cIdxBase + p * 16u + cBase;
                uint pixIdx = rowPixBase + p;
                float4 v4 = float4(gsC[b + 0u], gsC[b + 1u], gsC[b + 2u], gsC[b + 3u]) * sc + bi;
                v4 += unpackRes4(resCached[k][step]) * resScale;
                gsMid[pixIdx * FUSE_IC_SDW + oDw] = quantize4(v4);
            }
            GroupMemoryBarrier();
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Coalesced 2x2 MaxPool directly from gsMid (aliased gsProj) -> OutDst0 ([H/2][W/2][96])
    {
        uint oy   = y0 >> 1;
        uint outH = H >> 1;
        uint outW = W >> 1;
        uint ox0  = x0 >> 1;
        if (oy < outH && ox0 < outW) {
            uint validCols = min(8u, outW - ox0);
            uint validDws  = validCols * FUSE_IC_DW;
            uint dstRowByteBase = (oy * outW + ox0) * FUSE_IC;
            for (uint d = gidx; d < validDws; d += uint(FUSE_THREADS)) {
                uint oxL = d / FUSE_IC_DW;
                uint cDw = d - oxL * FUSE_IC_DW;
                uint v00 = gsMid[( 0u + oxL * 2u + 0u) * FUSE_IC_SDW + cDw];
                uint v01 = gsMid[( 0u + oxL * 2u + 1u) * FUSE_IC_SDW + cDw];
                uint v10 = gsMid[(16u + oxL * 2u + 0u) * FUSE_IC_SDW + cDw];
                uint v11 = gsMid[(16u + oxL * 2u + 1u) * FUSE_IC_SDW + cDw];
                OutDst0.Store(dstRowByteBase + d * 4u, maxU8x4(maxU8x4(v00, v01), maxU8x4(v10, v11)));
            }
        }
    }
  #else // FUSE_MC == 256 (8 waves, OC=128)
    // Wave w (0..7) computes BOTH rows for oc0 = w*16 (16 VGPRs), register 2x2 maxpool -> gsMid!
    {
        uint oc0 = waveId * 16u;
        auto acc0 = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
        auto acc1 = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);

        [loop]
        for (uint mc0 = 0u; mc0 < FUSE_MC_U; mc0 += 16u) {
            auto matA0 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                gsMid, mc0, FUSE_MC_STR, MatrixLayout::RowMajor);
            auto matA1 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                gsMid, 16u * FUSE_MC_STR + mc0, FUSE_MC_STR, MatrixLayout::RowMajor);
            auto matB  = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                ProjW, ((mc0 >> 4) * FUSE_IC + oc0) * 16u, 16u, MatrixLayout::ColMajor);
            acc0.MultiplyAccumulate(matA0, matB);
            acc1.MultiplyAccumulate(matA1, matB);
        }
        // All waves finished reading gsMid -> reuse gsMid[0..255] as 1 KB coalesced pool staging!
        GroupMemoryBarrierWithGroupSync();

        uint cBase = dw * 4u;
        uint oBase = oc0 + cBase;
        uint oDw   = oBase >> 2;
        float4 sc  = float4(ProjScale[oBase + 0u], ProjScale[oBase + 1u], ProjScale[oBase + 2u], ProjScale[oBase + 3u]);
        float4 bi  = float4(ProjBias[oBase + 0u],  ProjBias[oBase + 1u],  ProjBias[oBase + 2u],  ProjBias[oBase + 3u]);

        uint q0[2];
        acc0.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();
        [unroll]
        for (uint step = 0u; step < 2u; ++step) {
            uint p = (lane + step * 32u) >> 2;
            uint b = cIdxBase + p * 16u + cBase;
            float4 v4 = float4(gsC[b + 0u], gsC[b + 1u], gsC[b + 2u], gsC[b + 3u]) * sc + bi;
            v4 += unpackRes4(resCached0[step]) * resScale;
            q0[step] = quantize4(v4);
        }
        GroupMemoryBarrier();

        uint q1[2];
        acc1.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();
        [unroll]
        for (uint step = 0u; step < 2u; ++step) {
            uint p = (lane + step * 32u) >> 2;
            uint b = cIdxBase + p * 16u + cBase;
            float4 v4 = float4(gsC[b + 0u], gsC[b + 1u], gsC[b + 2u], gsC[b + 3u]) * sc + bi;
            v4 += unpackRes4(resCached1[step]) * resScale;
            q1[step] = quantize4(v4);
        }

        uint m0  = maxU8x4(q0[0], q1[0]);
        uint m1  = maxU8x4(q0[1], q1[1]);
        uint m0R = WaveReadLaneAt(m0, lane | 4u);
        uint m1R = WaveReadLaneAt(m1, lane | 4u);
        if ((lane & 4u) == 0u) {
            uint oxL = lane >> 3; // 0..3
            gsMid[(oxL + 0u) * FUSE_IC_DW + oDw] = maxU8x4(m0, m0R);
            gsMid[(oxL + 4u) * FUSE_IC_DW + oDw] = maxU8x4(m1, m1R);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    {
        uint oy   = y0 >> 1;
        uint outH = H >> 1;
        uint outW = W >> 1;
        uint ox0  = x0 >> 1;
        if (oy < outH && ox0 < outW) {
            uint validCols = min(8u, outW - ox0);
            uint validDws  = validCols * FUSE_IC_DW;
            if (gidx < validDws) {
                OutDst0.Store((oy * outW + ox0) * FUSE_IC + gidx * 4u, gsMid[gidx]);
            }
        }
    }
  #endif

#elif FUSE_TYPE == 1
    // =========================================================================
    // FUSE_TYPE == 1: Dec0 Stage 2 (fe_conv E3M4 + LDS-aligned 2x2 pixel_shuffle)
    // 8 waves [256], IC=128, MC=256, feOCPadded<=128, 16.5 KB total LDS (7 WGs/WGP)
    // Note: ProjW/ProjScale/ProjBias bind FeW/FeScale/FeBias for FUSE_TYPE==1.
    // =========================================================================
    {
        uint oc0 = waveId * 16u;
        auto acc0 = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
        auto acc1 = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);

        if (oc0 < feOCPadded) {
            [loop]
            for (uint mc0 = 0u; mc0 < FUSE_MC_U; mc0 += 16u) {
                auto matA0 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                    gsMid, mc0, FUSE_MC_STR, MatrixLayout::RowMajor);
                auto matA1 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                    gsMid, 16u * FUSE_MC_STR + mc0, FUSE_MC_STR, MatrixLayout::RowMajor);
                auto matB  = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                    ProjW, ((mc0 >> 4) * feOCPadded + oc0) * 16u, 16u, MatrixLayout::ColMajor);
                acc0.MultiplyAccumulate(matA0, matB);
                acc1.MultiplyAccumulate(matA1, matB);
            }
        }
        // All waves finished reading gsMid -> reuse gsMid[0..511] as 2 KB gsShuffle!
        GroupMemoryBarrierWithGroupSync();

        uint featDw = featCPadded >> 2;
        uint outW   = W * 2u;
        uint g      = lane & 3u;
        uint gy     = g >> 1;
        uint gx     = g & 1u;
        uint validOutCols = min(32u, (W - x0) * 2u);
        uint validDws     = validOutCols * featDw;
        uint validQ       = validDws >> 2;

        uint r0 = min(oc0 +  0u + g, feOCPadded - 1u);
        uint r1 = min(oc0 +  4u + g, feOCPadded - 1u);
        uint r2 = min(oc0 +  8u + g, feOCPadded - 1u);
        uint r3 = min(oc0 + 12u + g, feOCPadded - 1u);
        float4 sc = float4(ProjScale[r0], ProjScale[r1], ProjScale[r2], ProjScale[r3]);
        float4 bi = float4(ProjBias[r0],  ProjBias[r1],  ProjBias[r2],  ProjBias[r3]);

        [unroll]
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint iy = y0 + pass;
            if (pass == 0u) acc0.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
            else            acc1.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();

            if (iy < H && waveId < featDw) {
                uint ldsRowBase = gy * 32u * featDw;
                [unroll]
                for (uint step = 0u; step < 2u; ++step) {
                    uint p = (lane + step * 32u) >> 2;
                    if (x0 + p < W) {
                        uint b = cIdxBase + p * 16u + g;
                        float4 v4 = float4(gsC[b + 0u], gsC[b + 4u], gsC[b + 8u], gsC[b + 12u]) * sc + bi;
                        uint e0 = (oc0 +  0u + g < feOC) ? floatToE3M4Byte(v4.x) : 0u;
                        uint e1 = (oc0 +  4u + g < feOC) ? floatToE3M4Byte(v4.y) : 0u;
                        uint e2 = (oc0 +  8u + g < feOC) ? floatToE3M4Byte(v4.z) : 0u;
                        uint e3 = (oc0 + 12u + g < feOC) ? floatToE3M4Byte(v4.w) : 0u;
                        uint packed = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
                        gsMid[ldsRowBase + (p * 2u + gx) * featDw + waveId] = packed;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();

            // Coalesced 128-bit Store4 flush: threads 0..127 -> gy=0 row, threads 128..255 -> gy=1 row
            if (iy < H) {
                uint subRow = gidx >> 7;  // 0 or 1
                uint tid    = gidx & 127u;
                uint oh     = iy * 2u + subRow;
                uint ldsReadBase    = subRow * 32u * featDw;
                uint dstRowByteBase = (oh * outW + x0 * 2u) * featCPadded;
                if (tid < validQ) {
                    uint sOff = ldsReadBase + tid * 4u;
                    OutDst0.Store4(dstRowByteBase + tid * 16u,
                        uint4(gsMid[sOff + 0u], gsMid[sOff + 1u],
                              gsMid[sOff + 2u], gsMid[sOff + 3u]));
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

#elif FUSE_TYPE == 2
    // =========================================================================
    // FUSE_TYPE == 2: Dec1..3 Stage 2 (proj_conv + res -> gsProj & OutDst0)
    //                         Stage 3 (fe_conv from gsProj -> gsMid(shuffle) -> OutDst1)
    // =========================================================================
  #if FUSE_MC == 192 || FUSE_MC == 128
    // Stage 2 (4 waves): waveId = row * 2 + ocHalf -> 1 row x (PROJ_K_TILES * 16) OC
    {
        uint row    = waveId >> 1;
        uint ocHalf = waveId & 1u;
        uint ocBase = ocHalf * (PROJ_K_TILES * 16u);
        uint aRowOff = row * 16u * FUSE_MC_STR;
        Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> acc[PROJ_K_TILES];
        [unroll] for (uint k = 0u; k < PROJ_K_TILES; ++k)
            acc[k] = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);

        [loop]
        for (uint mc0 = 0u; mc0 < FUSE_MC_U; mc0 += 16u) {
            auto matA = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                gsMid, aRowOff + mc0, FUSE_MC_STR, MatrixLayout::RowMajor);
            [unroll]
            for (uint k = 0u; k < PROJ_K_TILES; ++k) {
                uint oc0 = ocBase + k * 16u;
                auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                    ProjW, ((mc0 >> 4) * FUSE_IC + oc0) * 16u, 16u, MatrixLayout::ColMajor);
                acc[k].MultiplyAccumulate(matA, matB);
            }
        }

        // All waves finished reading gsMid -> reuse gsMid[0..895] (3.5 KB) as gsProj!
        GroupMemoryBarrierWithGroupSync();

        uint cBase = dw * 4u;
        uint rowPixBase = row * 16u;
        uint iyRow = y0 + row;
        [unroll]
        for (uint k = 0u; k < PROJ_K_TILES; ++k) {
            uint oc0   = ocBase + k * 16u;
            uint oBase = oc0 + cBase;
            uint oDw   = oBase >> 2;
            float4 sc  = float4(ProjScale[oBase + 0u], ProjScale[oBase + 1u], ProjScale[oBase + 2u], ProjScale[oBase + 3u]);
            float4 bi  = float4(ProjBias[oBase + 0u],  ProjBias[oBase + 1u],  ProjBias[oBase + 2u],  ProjBias[oBase + 3u]);

            acc[k].Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll]
            for (uint step = 0u; step < 2u; ++step) {
                uint p = (lane + step * 32u) >> 2;
                uint b = cIdxBase + p * 16u + cBase;
                uint pixIdx = rowPixBase + p;
                uint ix = x0 + p;
                uint resW = (iyRow < H && ix < W) ? InSrc.Load((iyRow * W + ix) * FUSE_IC + oBase) : 0u;
                float4 v4 = float4(gsC[b + 0u], gsC[b + 1u], gsC[b + 2u], gsC[b + 3u]) * sc + bi;
                v4 += unpackRes4(resW) * resScale;
                gsMid[pixIdx * FUSE_IC_SDW + oDw] = quantize4(v4);
            }
            GroupMemoryBarrier();
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Coalesced 128-bit Store4 of gsMid (aliased gsProj) -> OutDst0 (bufDec1Out / bufDec2Out / bufDec3Out)
    {
        const uint totalQ = 32u * FUSE_IC_Q;
        for (uint q = gidx; q < totalQ; q += uint(FUSE_THREADS)) {
  #if FUSE_MC == 96
  // Lite-B Encoder (IC=OC=48, MC=96): 6 waves [192] = 2 rows x 3 oc-thirds (16 OC each), 0% waste!
  #define FUSE_IC      48u
  #define FUSE_IC_DW   12u
  #define FUSE_IC_Q    3u    // 48 / 16 bytes
  #define FUSE_IC_STR  64u   // +16B (+4 dw) LDS padding to avoid bank conflicts
  #define FUSE_IC_SDW  16u
  #define FUSE_MC_U    96u
  #define FUSE_MC_DW   24u
  #define FUSE_MC_STR  112u  // +16B (+4 dw) LDS padding
  #define FUSE_MC_SDW  28u
  #define PROJ_K_TILES 1u    // 6 waves = 2 rows x 3 oc-thirds x 16 OC = 48 OC
  #define FUSE_WAVES   6u
  #define FUSE_THREADS 192
  #define EXPD_K_TILES 1u    // 6 waves x 16 OC = 96
#elif FUSE_MC == 128
            uint pix = q >> 2;
            uint c16 = (q & 3u) << 4;
  #else
            uint pix = q / 6u;
            uint c16 = (q - pix * 6u) * 16u;
  #endif
            uint ry  = pix >> 4;
            uint rx  = pix & 15u;
            uint iy  = y0 + ry;
            uint ix  = x0 + rx;
            if (iy < H && ix < W) {
                uint sOff = pix * FUSE_IC_SDW + (c16 >> 2);
                OutDst0.Store4((iy * W + ix) * FUSE_IC + c16,
                    uint4(gsMid[sOff + 0u], gsMid[sOff + 1u], gsMid[sOff + 2u], gsMid[sOff + 3u]));
            }
        }
    }

    // Stage 3: fe_conv from gsMid (aliased gsProj, IC=96 -> feOCPadded=64 or 128) -> gsMid(shuffle) -> OutDst1
    {
        Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> acc0[2];
        Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> acc1[2];
        [unroll] for (uint k = 0u; k < 2u; ++k) {
            acc0[k] = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
            acc1[k] = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
        }

        [loop]
        for (uint ic0 = 0u; ic0 < FUSE_IC; ic0 += 16u) {
            auto matA0 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                gsMid, ic0, FUSE_IC_STR, MatrixLayout::RowMajor);
            auto matA1 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                gsMid, 16u * FUSE_IC_STR + ic0, FUSE_IC_STR, MatrixLayout::RowMajor);
            [unroll]
            for (uint k = 0u; k < 2u; ++k) {
                uint oc0 = (waveId + k * 4u) * 16u;
                if (oc0 < feOCPadded) {
                    auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                        FeW, ((ic0 >> 4) * feOCPadded + oc0) * 16u, 16u, MatrixLayout::ColMajor);
                    acc0[k].MultiplyAccumulate(matA0, matB);
                    acc1[k].MultiplyAccumulate(matA1, matB);
                }
            }
        }
        // All waves finished reading proj from gsMid -> reuse gsMid[0..511] as gsShuffle!
        GroupMemoryBarrierWithGroupSync();

        uint featDw = featCPadded >> 2;
        uint outW   = W * 2u;
        uint g      = lane & 3u;
        uint gy     = g >> 1;
        uint gx     = g & 1u;
        uint validOutCols = min(32u, (W - x0) * 2u);
        uint validDws     = validOutCols * featDw;
        uint validQ       = validDws >> 2;

        float4 scK[2];
        float4 biK[2];
        [unroll]
        for (uint k = 0u; k < 2u; ++k) {
            uint oc0 = (waveId + k * 4u) * 16u;
            uint r0 = min(oc0 +  0u + g, feOCPadded - 1u);
            uint r1 = min(oc0 +  4u + g, feOCPadded - 1u);
            uint r2 = min(oc0 +  8u + g, feOCPadded - 1u);
            uint r3 = min(oc0 + 12u + g, feOCPadded - 1u);
            scK[k] = float4(FeScale[r0], FeScale[r1], FeScale[r2], FeScale[r3]);
            biK[k] = float4(FeBias[r0],  FeBias[r1],  FeBias[r2],  FeBias[r3]);
        }

        [unroll]
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint iy = y0 + pass;
            [unroll]
            for (uint k = 0u; k < 2u; ++k) {
                uint outDw = waveId + k * 4u;
                uint oc0   = outDw * 16u;
                if (outDw < featDw) {
                    if (pass == 0u) acc0[k].Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
                    else            acc1[k].Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
                    GroupMemoryBarrier();
                    if (iy < H) {
                        uint ldsRowBase = gy * 32u * featDw;
                        [unroll]
                        for (uint step = 0u; step < 2u; ++step) {
                            uint p = (lane + step * 32u) >> 2;
                            if (x0 + p < W) {
                                uint b = cIdxBase + p * 16u + g;
                                float4 v4 = float4(gsC[b + 0u], gsC[b + 4u], gsC[b + 8u], gsC[b + 12u]) * scK[k] + biK[k];
                                uint e0 = (oc0 +  0u + g < feOC) ? floatToE3M4Byte(v4.x) : 0u;
                                uint e1 = (oc0 +  4u + g < feOC) ? floatToE3M4Byte(v4.y) : 0u;
                                uint e2 = (oc0 +  8u + g < feOC) ? floatToE3M4Byte(v4.z) : 0u;
                                uint e3 = (oc0 + 12u + g < feOC) ? floatToE3M4Byte(v4.w) : 0u;
                                uint packed = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
                                gsMid[ldsRowBase + (p * 2u + gx) * featDw + outDw] = packed;
                            }
                        }
                    }
                    GroupMemoryBarrier();
                }
            }
            GroupMemoryBarrierWithGroupSync();

            if (iy < H) {
                uint subRow = gidx >> 6;  // 0 or 1
                uint tid    = gidx & 63u;
                uint oh     = iy * 2u + subRow;
                uint ldsReadBase    = subRow * 32u * featDw;
                uint dstRowByteBase = (oh * outW + x0 * 2u) * featCPadded;
                if (tid < validQ) {
                    uint sOff = ldsReadBase + tid * 4u;
                    OutDst1.Store4(dstRowByteBase + tid * 16u,
                        uint4(gsMid[sOff + 0u], gsMid[sOff + 1u],
                              gsMid[sOff + 2u], gsMid[sOff + 3u]));
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
  #else // FUSE_MC == 256 (dec1: 8 waves, OC=128)
    // Stage 2: Wave w (0..7) computes BOTH rows for oc0 = w*16 -> gsProj
    {
        uint oc0 = waveId * 16u;
        auto acc0 = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
        auto acc1 = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);

        [loop]
        for (uint mc0 = 0u; mc0 < FUSE_MC_U; mc0 += 16u) {
            auto matA0 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                gsMid, mc0, FUSE_MC_STR, MatrixLayout::RowMajor);
            auto matA1 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                gsMid, 16u * FUSE_MC_STR + mc0, FUSE_MC_STR, MatrixLayout::RowMajor);
            auto matB  = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                ProjW, ((mc0 >> 4) * FUSE_IC + oc0) * 16u, 16u, MatrixLayout::ColMajor);
            acc0.MultiplyAccumulate(matA0, matB);
            acc1.MultiplyAccumulate(matA1, matB);
        }

        // All waves finished reading gsMid -> reuse gsMid[0..1151] (4.5 KB) as gsProj!
        GroupMemoryBarrierWithGroupSync();

        uint cBase = dw * 4u;
        uint oBase = oc0 + cBase;
        uint oDw   = oBase >> 2;
        float4 sc  = float4(ProjScale[oBase + 0u], ProjScale[oBase + 1u], ProjScale[oBase + 2u], ProjScale[oBase + 3u]);
        float4 bi  = float4(ProjBias[oBase + 0u],  ProjBias[oBase + 1u],  ProjBias[oBase + 2u],  ProjBias[oBase + 3u]);

        acc0.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();
        [unroll]
        for (uint step = 0u; step < 2u; ++step) {
            uint p = (lane + step * 32u) >> 2;
            uint b = cIdxBase + p * 16u + cBase;
            uint ix = x0 + p;
            uint resW = (y0 < H && ix < W) ? InSrc.Load((y0 * W + ix) * FUSE_IC + oBase) : 0u;
            float4 v4 = float4(gsC[b + 0u], gsC[b + 1u], gsC[b + 2u], gsC[b + 3u]) * sc + bi;
            v4 += unpackRes4(resW) * resScale;
            gsMid[p * FUSE_IC_SDW + oDw] = quantize4(v4);
        }
        GroupMemoryBarrier();

        acc1.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();
        uint y1 = y0 + 1u;
        [unroll]
        for (uint step = 0u; step < 2u; ++step) {
            uint p = (lane + step * 32u) >> 2;
            uint b = cIdxBase + p * 16u + cBase;
            uint ix = x0 + p;
            uint resW = (y1 < H && ix < W) ? InSrc.Load((y1 * W + ix) * FUSE_IC + oBase) : 0u;
            float4 v4 = float4(gsC[b + 0u], gsC[b + 1u], gsC[b + 2u], gsC[b + 3u]) * sc + bi;
            v4 += unpackRes4(resW) * resScale;
            gsMid[(16u + p) * FUSE_IC_SDW + oDw] = quantize4(v4);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Coalesced 128-bit Store4 of gsMid (aliased gsProj) -> OutDst0 (bufDec1Out)
    {
        uint pix = gidx >> 3;
        uint c16 = (gidx & 7u) << 4;
        uint ry  = pix >> 4;
        uint rx  = pix & 15u;
        uint iy  = y0 + ry;
        uint ix  = x0 + rx;
        if (iy < H && ix < W) {
            uint sOff = pix * FUSE_IC_SDW + (c16 >> 2);
            OutDst0.Store4((iy * W + ix) * FUSE_IC + c16,
                uint4(gsMid[sOff + 0u], gsMid[sOff + 1u], gsMid[sOff + 2u], gsMid[sOff + 3u]));
        }
    }

    // Stage 3: fe_conv from gsMid (aliased gsProj, IC=128 -> feOCPadded=64 or 128) -> gsMid(shuffle) -> OutDst1
    {
        uint oc0 = waveId * 16u;
        auto acc0 = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);
        auto acc1 = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>::Splat(0);

        if (oc0 < feOCPadded) {
            [loop]
            for (uint ic0 = 0u; ic0 < FUSE_IC; ic0 += 16u) {
                auto matA0 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                    gsMid, ic0, FUSE_IC_STR, MatrixLayout::RowMajor);
                auto matA1 = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, MatrixScope::Wave>::Load(
                    gsMid, 16u * FUSE_IC_STR + ic0, FUSE_IC_STR, MatrixLayout::RowMajor);
                auto matB  = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave>::Load<16>(
                    FeW, ((ic0 >> 4) * feOCPadded + oc0) * 16u, 16u, MatrixLayout::ColMajor);
                acc0.MultiplyAccumulate(matA0, matB);
                acc1.MultiplyAccumulate(matA1, matB);
            }
        }
        // All waves finished reading proj from gsMid -> reuse gsMid[0..511] as gsShuffle!
        GroupMemoryBarrierWithGroupSync();

        uint featDw = featCPadded >> 2;
        uint outW   = W * 2u;
        uint g      = lane & 3u;
        uint gy     = g >> 1;
        uint gx     = g & 1u;
        uint validOutCols = min(32u, (W - x0) * 2u);
        uint validDws     = validOutCols * featDw;
        uint validQ       = validDws >> 2;

        uint r0 = min(oc0 +  0u + g, feOCPadded - 1u);
        uint r1 = min(oc0 +  4u + g, feOCPadded - 1u);
        uint r2 = min(oc0 +  8u + g, feOCPadded - 1u);
        uint r3 = min(oc0 + 12u + g, feOCPadded - 1u);
        float4 sc = float4(FeScale[r0], FeScale[r1], FeScale[r2], FeScale[r3]);
        float4 bi = float4(FeBias[r0],  FeBias[r1],  FeBias[r2],  FeBias[r3]);

        [unroll]
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint iy = y0 + pass;
            if (pass == 0u) acc0.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
            else            acc1.Store(gsC, cIdxBase, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();

            if (iy < H && waveId < featDw) {
                uint ldsRowBase = gy * 32u * featDw;
                [unroll]
                for (uint step = 0u; step < 2u; ++step) {
                    uint p = (lane + step * 32u) >> 2;
                    if (x0 + p < W) {
                        uint b = cIdxBase + p * 16u + g;
                        float4 v4 = float4(gsC[b + 0u], gsC[b + 4u], gsC[b + 8u], gsC[b + 12u]) * sc + bi;
                        uint e0 = (oc0 +  0u + g < feOC) ? floatToE3M4Byte(v4.x) : 0u;
                        uint e1 = (oc0 +  4u + g < feOC) ? floatToE3M4Byte(v4.y) : 0u;
                        uint e2 = (oc0 +  8u + g < feOC) ? floatToE3M4Byte(v4.z) : 0u;
                        uint e3 = (oc0 + 12u + g < feOC) ? floatToE3M4Byte(v4.w) : 0u;
                        uint packed = e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
                        gsMid[ldsRowBase + (p * 2u + gx) * featDw + waveId] = packed;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();

            if (iy < H) {
                uint subRow = gidx >> 7;
                uint tid    = gidx & 127u;
                uint oh     = iy * 2u + subRow;
                uint ldsReadBase    = subRow * 32u * featDw;
                uint dstRowByteBase = (oh * outW + x0 * 2u) * featCPadded;
                if (tid < validQ) {
                    uint sOff = ldsReadBase + tid * 4u;
                    OutDst1.Store4(dstRowByteBase + tid * 16u,
                        uint4(gsMid[sOff + 0u], gsMid[sOff + 1u],
                              gsMid[sOff + 2u], gsMid[sOff + 3u]));
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
  #endif
#endif
}
