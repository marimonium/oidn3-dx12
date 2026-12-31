// OIDN 3 InputEmbed using DirectX 12 SM 6.10 LinearAlgebra (dx::linalg::Matrix)
// Computes: fe_input assembly -> conv_a (F16 1x1 + ReLU) -> conv_b (F16 1x1 + ReLU)
//           -> round-to-nearest-even + clamp[0..255] -> 2x2 pixel-unshuffle into HWC uint8 tensor.
// Supports both Spatial (IC=16 padded from 9, MC=64, OC=32 -> 128 unshuffled)
// and Temporal (IC=32 padded from 26, MC=64, OC=32 -> 128 unshuffled).

// Compile-time specialization:
//   EMBED_TEMPORAL = 0 (Spatial: 16ch, no Catmull-Rom warp/regs),
//                    1 (Temporal: 32ch + 16-tap Catmull-Rom history warp),
//                   -1 (dynamic runtime CBV temporal flag)
#if !defined(EMBED_TEMPORAL)
  #define EMBED_TEMPORAL -1
#endif
#include <dx/linalg.h>
#include "common.hlsli"

using namespace dx::linalg;

#if defined(USE_WAVE_SCOPE)
  #define LINALG_SCOPE MatrixScope::Wave
  #define WAVE_SIZE_ATTR [WaveSize(32)]
  // 1 wave [32] x 3.25 KB (gsIn/gsMid aliased + +8 half stride padding on gsMid + K-sliced F16 weights)
  #define EMBED_WAVES 1u
  #define EMBED_THREADS 32
  #define EMBED_BARRIER() GroupMemoryBarrier()
#else
  #define LINALG_SCOPE MatrixScope::ThreadGroup
  #define WAVE_SIZE_ATTR
  #define EMBED_WAVES 1u
  #define EMBED_THREADS 32
  #define EMBED_BARRIER() GroupMemoryBarrierWithGroupSync()
#endif

cbuffer EmbedCB : register(b0) {
    uint imgW;        // output logical width
    uint imgH;        // output logical height
    uint srcW;        // input logical width (== imgW for spatial)
    uint srcH;        // input logical height (== imgH for spatial)
    uint tileW;       // padded tile width (multiple of 32)
    uint tileH;       // padded tile height (multiple of 32)
    uint imgC;        // color channel count (1..4)
    uint inCPadded;   // 16 (spatial) or 32 (temporal)
    uint temporal;    // 0 = spatial, 1 = temporal
    uint hasAlbedo;
    uint hasNormal;
    uint useAutoExp;
    float fixedExposure;
    float normScale;  // 1.0 / PU::forward(65504.0)
    float jitterX;
    float jitterY;
    float invScaleX;
    float invScaleY;
    float upscaleX;
    float upscaleY;
    float motionScaleX;
    float motionScaleY;
    uint _pad0;
    uint _pad1;
};

StructuredBuffer<float>  InColor       : register(t0);
StructuredBuffer<float>  InAlbedo      : register(t1);
StructuredBuffer<float>  InNormal      : register(t2);
StructuredBuffer<float>  InSpecAlbedo  : register(t3);
StructuredBuffer<float>  InRoughness   : register(t4);
StructuredBuffer<float>  InMotionBack  : register(t5);
StructuredBuffer<float4> InDilatedMDS  : register(t6);
StructuredBuffer<float4> InHistOutput  : register(t7);
StructuredBuffer<float4> InHistHidden  : register(t8);
StructuredBuffer<float>  InAutoExp     : register(t9);
ByteAddressBuffer        WeightA       : register(t10); // [inCPadded][64] F16 ColMajor (GPU-converted)
StructuredBuffer<float>  BiasA         : register(t11); // [64] F32
ByteAddressBuffer        WeightB       : register(t12); // [64][32] F16 ColMajor (GPU-converted)
StructuredBuffer<float>  BiasB         : register(t13); // [32] F32

RWByteAddressBuffer      OutEmbed      : register(u0); // [tileH/2][tileW/2][128] U8 HWC
RWStructuredBuffer<float4> OutWarpedPrev : register(u1); // [imgH][imgW] F32(rounded F16)
RWStructuredBuffer<float4> OutWarpedHid  : register(u2); // [imgH][imgW] F32(rounded F16)

// Each wave processes a 2x8 full-res pixel patch = 16 pixels = 1x4 half-res (unshuffled) pixels.
// Wave32 path uses 4 waves [numthreads(128,1,1)] -> 2x32 full-res = 1x16 half-res per WG,
// sharing WeightA/WeightB in L0/L1 and writing 512B per wave via 128-bit Store4.
// Alias gsIn (0.5/1 KB) and gsMid (16 x 72 halfs = 2.25 KB, +8 half pad kills 16-way bank conflicts!)
// into a single gsWork buffer per wave, plus gsAcc (1 KB) -> only 3.25 KB/wave (13 KB for 4 waves)!
#if EMBED_TEMPORAL == 0
  #define GS_IN_STRIDE 16u
#else
  #define GS_IN_STRIDE 32u
#endif
#define GS_MID_STRIDE 72u
groupshared float16_t gsWork[EMBED_WAVES * 16 * GS_MID_STRIDE]; // 2.25 KB/wave (holds gsIn then gsMid)
groupshared float     gsAcc[EMBED_WAVES * 16 * 16];             // 1.0 KB/wave (also stages gsOutPacked via asfloat)

float3 loadColor3(int h, int w) {
    uint base = (uint(h) * srcW + uint(w)) * imgC;
    float r = InColor[base];
    float g = (imgC > 1u) ? InColor[base + 1u] : r;
    float b = (imgC > 2u) ? InColor[base + 2u] : g;
    return float3(r, g, b);
}

float3 loadRGB(StructuredBuffer<float> buf, int h, int w) {
    uint base = (uint(h) * srcW + uint(w)) * 3u;
    return float3(buf[base], buf[base + 1u], buf[base + 2u]);
}

WAVE_SIZE_ATTR
[numthreads(EMBED_THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
#if defined(USE_WAVE_SCOPE)
    uint waveId = gidx >> 5;
    uint lane   = gidx & 31u;
    uint wh0    = (gid.x * EMBED_WAVES + waveId) * 4u;
#else
    uint waveId = 0u;
    uint lane   = gidx;
    uint wh0    = gid.x * 4u;
#endif
    uint hh    = gid.y;
    uint halfH = tileH >> 1;
    uint halfW = tileW >> 1;
    if (hh >= halfH || wh0 >= halfW) return;

    uint workWaveBase = waveId * (16u * GS_MID_STRIDE);
    uint accWaveBase  = waveId * 256u;

    float exposureScale = (useAutoExp != 0u) ? InAutoExp[0] : fixedExposure;

    // 1. Assemble fe_input for 16 full-res pixels (2 rows x 8 cols) into gsWork
    if (lane < 16u) {
        uint r = lane >> 3;        // 0 or 1
        uint c = lane & 7u;        // 0..7
        uint hDst = hh * 2u + r;
        uint wDst = wh0 * 2u + c;
        uint inPixBase = workWaveBase + lane * GS_IN_STRIDE;

        // Zero initialize
        [unroll]
        for (uint k = 0; k < GS_IN_STRIDE; ++k)
            gsWork[inPixBase + k] = float16_t(0.0h);

        if (hDst < imgH && wDst < imgW) {
#if EMBED_TEMPORAL == 0
            {
                float3 col = clamp(nanToZero3(loadColor3(int(hDst), int(wDst)) * exposureScale), 0.0f, OIDN_FLT_MAX);
                col = puForwardNorm(col, normScale);
                gsWork[inPixBase + 0u] = float16_t(col.x);
                gsWork[inPixBase + 1u] = float16_t(col.y);
                gsWork[inPixBase + 2u] = float16_t(col.z);

                uint ch = 3u;
                if (hasAlbedo != 0u) {
                    float3 alb = clamp(nanToZero3(loadRGB(InAlbedo, int(hDst), int(wDst))), 0.0f, 1.0f);
                    gsWork[inPixBase + ch + 0u] = float16_t(alb.x);
                    gsWork[inPixBase + ch + 1u] = float16_t(alb.y);
                    gsWork[inPixBase + ch + 2u] = float16_t(alb.z);
                    ch += 3u;
                }
                if (hasNormal != 0u) {
                    float3 nrm = clamp(nanToZero3(loadRGB(InNormal, int(hDst), int(wDst))), -1.0f, 1.0f) * 0.5f + 0.5f;
                    gsWork[inPixBase + ch + 0u] = float16_t(nrm.x);
                    gsWork[inPixBase + ch + 1u] = float16_t(nrm.y);
                    gsWork[inPixBase + ch + 2u] = float16_t(nrm.z);
                }
            }
#elif EMBED_TEMPORAL == 1
            {
                float wSrcF = (float(wDst) + 0.5f) * invScaleX + jitterX;
                float hSrcF = (float(hDst) + 0.5f) * invScaleY + jitterY;
                float wSrcFl = floor(wSrcF);
                float hSrcFl = floor(hSrcF);
                int wSrc = clamp(int(wSrcFl), 0, int(srcW) - 1);
                int hSrc = clamp(int(hSrcFl), 0, int(srcH) - 1);

                float3 col = clamp(nanToZero3(loadColor3(hSrc, wSrc) * exposureScale), 0.0f, OIDN_FLT_MAX);
                col = puForwardNorm(col, normScale);
                float3 dalb = clamp(nanToZero3(loadRGB(InAlbedo, hSrc, wSrc)), 0.0f, 1.0f);
                float3 salb = clamp(nanToZero3(loadRGB(InSpecAlbedo, hSrc, wSrc)), 0.0f, 1.0f);
                float3 nrm  = clamp(nanToZero3(loadRGB(InNormal, hSrc, wSrc)), -1.0f, 1.0f) * 0.5f + 0.5f;
                float  rgh  = clamp(nanToZero(InRoughness[uint(hSrc) * srcW + uint(wSrc)]), 0.0f, 1.0f);

                float4 mds = InDilatedMDS[uint(hSrc) * srcW + uint(wSrc)];
                uint mvIdx = (uint(hSrc) * srcW + uint(wSrc)) * 3u;
                float rawMx = clamp(nanToZero(InMotionBack[mvIdx + 0u] * motionScaleX), -OIDN_HLF_MAX, OIDN_HLF_MAX);
                float rawMy = clamp(nanToZero(InMotionBack[mvIdx + 1u] * motionScaleY), -OIDN_HLF_MAX, OIDN_HLF_MAX);
                float spX = rawMx * upscaleX;
                float spY = rawMy * upscaleY;
                float speed = sqrt(spX * spX + spY * spY);

                float wPrev = float(wDst) + mds.x * upscaleX;
                float hPrev = float(hDst) + mds.y * upscaleY;
                float wPF = floor(wPrev);
                float hPF = floor(hPrev);
                int wFl = int(wPF);
                int hFl = int(hPF);
                float ww[4], hw[4];
                catmullRomWeights(wPrev - wPF, ww);
                catmullRomWeights(hPrev - hPF, hw);

                float4 sumOut = 0.0f, minOut = 0.0f, maxOut = 0.0f;
                float4 sumHid = 0.0f, minHid = 0.0f, maxHid = 0.0f;
                [unroll]
                for (int kh = 0; kh < 4; ++kh) {
                    int ty = hFl + kh - 1;
                    bool yIn = (ty >= 0 && ty < int(imgH));
                    float wy = yIn ? hw[kh] : 0.0f;
                    [unroll]
                    for (int kw = 0; kw < 4; ++kw) {
                        int tx = wFl + kw - 1;
                        bool inside = yIn && (tx >= 0 && tx < int(imgW));
                        float wt = inside ? (ww[kw] * wy) : 0.0f;
                        float4 vOut = inside ? InHistOutput[uint(ty) * imgW + uint(tx)] : float4(0,0,0,0);
                        float4 vHid = inside ? InHistHidden[uint(ty) * imgW + uint(tx)] : float4(0,0,0,0);
                        sumOut += vOut * wt;
                        sumHid += vHid * wt;
                        bool inner = (kh == 1 || kh == 2) && (kw == 1 || kw == 2);
                        if (kh == 1 && kw == 1) {
                            minOut = maxOut = vOut;
                            minHid = maxHid = vHid;
                        } else if (inner) {
                            minOut = min(minOut, vOut); maxOut = max(maxOut, vOut);
                            minHid = min(minHid, vHid); maxHid = max(maxHid, vHid);
                        }
                    }
                }
                sumOut = clamp(sumOut, minOut, maxOut);
                sumHid = clamp(sumHid, minHid, maxHid);

                uint pixIdx = hDst * imgW + wDst;
                OutWarpedPrev[pixIdx] = float4(roundToHalf(sumOut.x), roundToHalf(sumOut.y), roundToHalf(sumOut.z), roundToHalf(sumOut.w));
                OutWarpedHid[pixIdx]  = float4(roundToHalf(sumHid.x), roundToHalf(sumHid.y), roundToHalf(sumHid.z), roundToHalf(sumHid.w));

                float3 pOut3 = float3(sumOut.x, (imgC > 1u) ? sumOut.y : sumOut.x, (imgC > 2u) ? sumOut.z : ((imgC > 1u) ? sumOut.y : sumOut.x));
                pOut3 = puForwardNorm(clamp(nanToZero3(pOut3 * exposureScale), 0.0f, OIDN_FLT_MAX), normScale);

                gsWork[inPixBase +  0u] = float16_t(col.x);  gsWork[inPixBase +  1u] = float16_t(col.y);  gsWork[inPixBase +  2u] = float16_t(col.z);
                gsWork[inPixBase +  3u] = float16_t(dalb.x); gsWork[inPixBase +  4u] = float16_t(dalb.y); gsWork[inPixBase +  5u] = float16_t(dalb.z);
                gsWork[inPixBase +  6u] = float16_t(salb.x); gsWork[inPixBase +  7u] = float16_t(salb.y); gsWork[inPixBase +  8u] = float16_t(salb.z);
                gsWork[inPixBase +  9u] = float16_t(nrm.x);  gsWork[inPixBase + 10u] = float16_t(nrm.y);  gsWork[inPixBase + 11u] = float16_t(nrm.z);
                gsWork[inPixBase + 12u] = float16_t(rgh);
                gsWork[inPixBase + 13u] = float16_t(mds.z);
                gsWork[inPixBase + 14u] = float16_t(mds.w);
                gsWork[inPixBase + 15u] = float16_t(wSrcF - wSrcFl);
                gsWork[inPixBase + 16u] = float16_t(hSrcF - hSrcFl);
                gsWork[inPixBase + 17u] = float16_t(saturate(speed));
                gsWork[inPixBase + 18u] = float16_t(saturate(speed * (1.0f / 64.0f)));
                gsWork[inPixBase + 19u] = float16_t(pOut3.x); gsWork[inPixBase + 20u] = float16_t(pOut3.y); gsWork[inPixBase + 21u] = float16_t(pOut3.z);
                gsWork[inPixBase + 22u] = float16_t(sumHid.x); gsWork[inPixBase + 23u] = float16_t(sumHid.y);
                gsWork[inPixBase + 24u] = float16_t(sumHid.z); gsWork[inPixBase + 25u] = float16_t(sumHid.w);
            }
#else
            if (temporal == 0u) {
                float3 col = clamp(nanToZero3(loadColor3(int(hDst), int(wDst)) * exposureScale), 0.0f, OIDN_FLT_MAX);
                col = puForwardNorm(col, normScale);
                gsWork[inPixBase + 0u] = float16_t(col.x);
                gsWork[inPixBase + 1u] = float16_t(col.y);
                gsWork[inPixBase + 2u] = float16_t(col.z);

                uint ch = 3u;
                if (hasAlbedo != 0u) {
                    float3 alb = clamp(nanToZero3(loadRGB(InAlbedo, int(hDst), int(wDst))), 0.0f, 1.0f);
                    gsWork[inPixBase + ch + 0u] = float16_t(alb.x);
                    gsWork[inPixBase + ch + 1u] = float16_t(alb.y);
                    gsWork[inPixBase + ch + 2u] = float16_t(alb.z);
                    ch += 3u;
                }
                if (hasNormal != 0u) {
                    float3 nrm = clamp(nanToZero3(loadRGB(InNormal, int(hDst), int(wDst))), -1.0f, 1.0f) * 0.5f + 0.5f;
                    gsWork[inPixBase + ch + 0u] = float16_t(nrm.x);
                    gsWork[inPixBase + ch + 1u] = float16_t(nrm.y);
                    gsWork[inPixBase + ch + 2u] = float16_t(nrm.z);
                }
            } else {
                float wSrcF = (float(wDst) + 0.5f) * invScaleX + jitterX;
                float hSrcF = (float(hDst) + 0.5f) * invScaleY + jitterY;
                float wSrcFl = floor(wSrcF);
                float hSrcFl = floor(hSrcF);
                int wSrc = clamp(int(wSrcFl), 0, int(srcW) - 1);
                int hSrc = clamp(int(hSrcFl), 0, int(srcH) - 1);

                float3 col = clamp(nanToZero3(loadColor3(hSrc, wSrc) * exposureScale), 0.0f, OIDN_FLT_MAX);
                col = puForwardNorm(col, normScale);
                float3 dalb = clamp(nanToZero3(loadRGB(InAlbedo, hSrc, wSrc)), 0.0f, 1.0f);
                float3 salb = clamp(nanToZero3(loadRGB(InSpecAlbedo, hSrc, wSrc)), 0.0f, 1.0f);
                float3 nrm  = clamp(nanToZero3(loadRGB(InNormal, hSrc, wSrc)), -1.0f, 1.0f) * 0.5f + 0.5f;
                float  rgh  = clamp(nanToZero(InRoughness[uint(hSrc) * srcW + uint(wSrc)]), 0.0f, 1.0f);

                float4 mds = InDilatedMDS[uint(hSrc) * srcW + uint(wSrc)];
                uint mvIdx = (uint(hSrc) * srcW + uint(wSrc)) * 3u;
                float rawMx = clamp(nanToZero(InMotionBack[mvIdx + 0u] * motionScaleX), -OIDN_HLF_MAX, OIDN_HLF_MAX);
                float rawMy = clamp(nanToZero(InMotionBack[mvIdx + 1u] * motionScaleY), -OIDN_HLF_MAX, OIDN_HLF_MAX);
                float spX = rawMx * upscaleX;
                float spY = rawMy * upscaleY;
                float speed = sqrt(spX * spX + spY * spY);

                float wPrev = float(wDst) + mds.x * upscaleX;
                float hPrev = float(hDst) + mds.y * upscaleY;
                float wPF = floor(wPrev);
                float hPF = floor(hPrev);
                int wFl = int(wPF);
                int hFl = int(hPF);
                float ww[4], hw[4];
                catmullRomWeights(wPrev - wPF, ww);
                catmullRomWeights(hPrev - hPF, hw);

                float4 sumOut = 0.0f, minOut = 0.0f, maxOut = 0.0f;
                float4 sumHid = 0.0f, minHid = 0.0f, maxHid = 0.0f;
                [unroll]
                for (int kh = 0; kh < 4; ++kh) {
                    int ty = hFl + kh - 1;
                    bool yIn = (ty >= 0 && ty < int(imgH));
                    float wy = yIn ? hw[kh] : 0.0f;
                    [unroll]
                    for (int kw = 0; kw < 4; ++kw) {
                        int tx = wFl + kw - 1;
                        bool inside = yIn && (tx >= 0 && tx < int(imgW));
                        float wt = inside ? (ww[kw] * wy) : 0.0f;
                        float4 vOut = inside ? InHistOutput[uint(ty) * imgW + uint(tx)] : float4(0,0,0,0);
                        float4 vHid = inside ? InHistHidden[uint(ty) * imgW + uint(tx)] : float4(0,0,0,0);
                        sumOut += vOut * wt;
                        sumHid += vHid * wt;
                        bool inner = (kh == 1 || kh == 2) && (kw == 1 || kw == 2);
                        if (kh == 1 && kw == 1) {
                            minOut = maxOut = vOut;
                            minHid = maxHid = vHid;
                        } else if (inner) {
                            minOut = min(minOut, vOut); maxOut = max(maxOut, vOut);
                            minHid = min(minHid, vHid); maxHid = max(maxHid, vHid);
                        }
                    }
                }
                sumOut = clamp(sumOut, minOut, maxOut);
                sumHid = clamp(sumHid, minHid, maxHid);

                uint pixIdx = hDst * imgW + wDst;
                OutWarpedPrev[pixIdx] = float4(roundToHalf(sumOut.x), roundToHalf(sumOut.y), roundToHalf(sumOut.z), roundToHalf(sumOut.w));
                OutWarpedHid[pixIdx]  = float4(roundToHalf(sumHid.x), roundToHalf(sumHid.y), roundToHalf(sumHid.z), roundToHalf(sumHid.w));

                float3 pOut3 = float3(sumOut.x, (imgC > 1u) ? sumOut.y : sumOut.x, (imgC > 2u) ? sumOut.z : ((imgC > 1u) ? sumOut.y : sumOut.x));
                pOut3 = puForwardNorm(clamp(nanToZero3(pOut3 * exposureScale), 0.0f, OIDN_FLT_MAX), normScale);

                gsWork[inPixBase +  0u] = float16_t(col.x);  gsWork[inPixBase +  1u] = float16_t(col.y);  gsWork[inPixBase +  2u] = float16_t(col.z);
                gsWork[inPixBase +  3u] = float16_t(dalb.x); gsWork[inPixBase +  4u] = float16_t(dalb.y); gsWork[inPixBase +  5u] = float16_t(dalb.z);
                gsWork[inPixBase +  6u] = float16_t(salb.x); gsWork[inPixBase +  7u] = float16_t(salb.y); gsWork[inPixBase +  8u] = float16_t(salb.z);
                gsWork[inPixBase +  9u] = float16_t(nrm.x);  gsWork[inPixBase + 10u] = float16_t(nrm.y);  gsWork[inPixBase + 11u] = float16_t(nrm.z);
                gsWork[inPixBase + 12u] = float16_t(rgh);
                gsWork[inPixBase + 13u] = float16_t(mds.z);
                gsWork[inPixBase + 14u] = float16_t(mds.w);
                gsWork[inPixBase + 15u] = float16_t(wSrcF - wSrcFl);
                gsWork[inPixBase + 16u] = float16_t(hSrcF - hSrcFl);
                gsWork[inPixBase + 17u] = float16_t(saturate(speed));
                gsWork[inPixBase + 18u] = float16_t(saturate(speed * (1.0f / 64.0f)));
                gsWork[inPixBase + 19u] = float16_t(pOut3.x); gsWork[inPixBase + 20u] = float16_t(pOut3.y); gsWork[inPixBase + 21u] = float16_t(pOut3.z);
                gsWork[inPixBase + 22u] = float16_t(sumHid.x); gsWork[inPixBase + 23u] = float16_t(sumHid.y);
                gsWork[inPixBase + 24u] = float16_t(sumHid.z); gsWork[inPixBase + 25u] = float16_t(sumHid.w);
            }
#endif
        }
    }
    EMBED_BARRIER();

    // 2. conv_a: [16 x inCPadded] F16 * [inCPadded x 64] F16 (K-sliced stride=32B) -> accA[4] in registers
    Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE> accA[4];
    [unroll] for (uint k = 0u; k < 4u; ++k)
        accA[k] = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE>::Splat(0.0f);

#if EMBED_TEMPORAL == 0
    {
        auto matA = Matrix<ComponentType::F16, 16, 16, MatrixUse::A, LINALG_SCOPE>::Load(
            gsWork, workWaveBase, 16u, MatrixLayout::RowMajor);
        [unroll] for (uint k = 0u; k < 4u; ++k) {
            uint ocTile = k * 16u;
            uint wOffBytes = (ocTile * 16u) * 2u;
            auto matB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, LINALG_SCOPE>::Load<16>(
                WeightA, wOffBytes, 16u * 2u, MatrixLayout::ColMajor);
            accA[k].MultiplyAccumulate(matA, matB);
        }
    }
#elif EMBED_TEMPORAL == 1
    [unroll] for (uint icTile = 0u; icTile < 32u; icTile += 16u) {
        auto matA = Matrix<ComponentType::F16, 16, 16, MatrixUse::A, LINALG_SCOPE>::Load(
            gsWork, workWaveBase + icTile, 32u, MatrixLayout::RowMajor);
        [unroll] for (uint k = 0u; k < 4u; ++k) {
            uint ocTile = k * 16u;
            uint wOffBytes = (((icTile >> 4) * 64u) + ocTile) * 16u * 2u;
            auto matB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, LINALG_SCOPE>::Load<16>(
                WeightA, wOffBytes, 16u * 2u, MatrixLayout::ColMajor);
            accA[k].MultiplyAccumulate(matA, matB);
        }
    }
#else
    for (uint icTile = 0u; icTile < inCPadded; icTile += 16u) {
        auto matA = Matrix<ComponentType::F16, 16, 16, MatrixUse::A, LINALG_SCOPE>::Load(
            gsWork, workWaveBase + icTile, 32u, MatrixLayout::RowMajor);
        [unroll] for (uint k = 0u; k < 4u; ++k) {
            uint ocTile = k * 16u;
            uint wOffBytes = (((icTile >> 4) * 64u) + ocTile) * 16u * 2u;
            auto matB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, LINALG_SCOPE>::Load<16>(
                WeightA, wOffBytes, 16u * 2u, MatrixLayout::ColMajor);
            accA[k].MultiplyAccumulate(matA, matB);
        }
    }
#endif
    EMBED_BARRIER(); // gsIn in gsWork is now dead -> reuse gsWork as padded gsMid (stride=72 halfs)!

    uint oLane = lane & 15u;
    [unroll] for (uint k = 0u; k < 4u; ++k) {
        uint ocTile = k * 16u;
        accA[k].Store(gsAcc, accWaveBase, 16u, MatrixLayout::RowMajor);
        EMBED_BARRIER();
        float bA = BiasA[ocTile + oLane];
        for (uint i = lane; i < 256u; i += 32u) {
            uint p = i >> 4;
            uint o = i & 15u;
            float v = max(gsAcc[accWaveBase + i] + bA, 0.0f);
            gsWork[workWaveBase + p * GS_MID_STRIDE + ocTile + o] = float16_t(v);
        }
        EMBED_BARRIER();
    }

    // 3. conv_b: [16 x 64] F16 * [64 x 32] F16 (K-sliced stride=32B) -> accB[2] in registers
    Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE> accB[2];
    accB[0] = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE>::Splat(0.0f);
    accB[1] = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE>::Splat(0.0f);
    [unroll] for (uint icTile = 0u; icTile < 64u; icTile += 16u) {
        auto matA = Matrix<ComponentType::F16, 16, 16, MatrixUse::A, LINALG_SCOPE>::Load(
            gsWork, workWaveBase + icTile, GS_MID_STRIDE, MatrixLayout::RowMajor);
        [unroll] for (uint k = 0u; k < 2u; ++k) {
            uint ocTile = k * 16u;
            uint wOffBytes = (((icTile >> 4) * 32u) + ocTile) * 16u * 2u;
            auto matB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, LINALG_SCOPE>::Load<16>(
                WeightB, wOffBytes, 16u * 2u, MatrixLayout::ColMajor);
            accB[k].MultiplyAccumulate(matA, matB);
        }
    }

    // Quantize & unshuffle into registers, then stage in gsAcc[0..127] (reused!) for coalesced Store4!
    uint packed0[2];
    uint packed1[2];
    [unroll] for (uint k = 0u; k < 2u; ++k) {
        uint ocTile = k * 16u;
        accB[k].Store(gsAcc, accWaveBase, 16u, MatrixLayout::RowMajor);
        EMBED_BARRIER();

        float b = BiasB[ocTile + oLane];
        [unroll] for (uint step = 0u; step < 2u; ++step) {
            uint u = (lane + step * 32u) >> 4; // 0..3 half-res column
            float f00 = gsAcc[accWaveBase + (0u * 8u + (u * 2u + 0u)) * 16u + oLane] + b;
            float f01 = gsAcc[accWaveBase + (0u * 8u + (u * 2u + 1u)) * 16u + oLane] + b;
            float f10 = gsAcc[accWaveBase + (1u * 8u + (u * 2u + 0u)) * 16u + oLane] + b;
            float f11 = gsAcc[accWaveBase + (1u * 8u + (u * 2u + 1u)) * 16u + oLane] + b;

            uint v00 = uint(clamp(round(f00), 0.0f, 255.0f));
            uint v01 = uint(clamp(round(f01), 0.0f, 255.0f));
            uint v10 = uint(clamp(round(f10), 0.0f, 255.0f));
            uint v11 = uint(clamp(round(f11), 0.0f, 255.0f));
            uint pk = v00 | (v01 << 8) | (v10 << 16) | (v11 << 24);
            if (k == 0u) packed0[step] = pk;
            else         packed1[step] = pk;
        }
        EMBED_BARRIER();
    }

    // Reuse gsAcc[accWaveBase .. +127] as gsOutPacked (0 extra LDS!)
    [unroll] for (uint step = 0u; step < 2u; ++step) {
        uint u = (lane + step * 32u) >> 4;
        gsAcc[accWaveBase + u * 32u +  0u + oLane] = asfloat(packed0[step]);
        gsAcc[accWaveBase + u * 32u + 16u + oLane] = asfloat(packed1[step]);
    }
    EMBED_BARRIER();

    // 4. Write 4 half-res pixels (512 bytes = 32 uint4s -> 1 coalesced Store4 per lane!)
    {
        uint u   = lane >> 3;  // 0..3 half-res pixel
        uint dw4 = lane & 7u;  // 0..7 uint4 within 128B pixel
        uint wh  = wh0 + u;
        if (wh < halfW) {
            uint srcIdx = accWaveBase + u * 32u + dw4 * 4u;
            uint4 pack4 = uint4(asuint(gsAcc[srcIdx + 0u]), asuint(gsAcc[srcIdx + 1u]),
                                asuint(gsAcc[srcIdx + 2u]), asuint(gsAcc[srcIdx + 3u]));
            uint byteOff = ((hh * halfW + wh) * 128u) + dw4 * 16u;
            OutEmbed.Store4(byteOff, pack4);
        }
    }
}
