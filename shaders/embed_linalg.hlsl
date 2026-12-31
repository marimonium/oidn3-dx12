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
#if EMBED_TEMPORAL == 0
  #define GS_IN_STRIDE 16u
#else
  #define GS_IN_STRIDE 32u
#endif
groupshared float16_t gsIn[EMBED_WAVES * 16 * GS_IN_STRIDE];
groupshared float16_t gsMid[EMBED_WAVES * 16 * 64];
groupshared float     gsAcc[EMBED_WAVES * 16 * 16];
groupshared uint      gsOutPacked[EMBED_WAVES * 4 * 32]; // 128 uints per wave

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
#if defined(USE_WAVE_SCOPE) && (EMBED_WAVES > 1u)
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

    uint inWaveBase  = waveId * (16u * GS_IN_STRIDE);
    uint midWaveBase = waveId * (16u * 64u);
    uint accWaveBase = waveId * 256u;
    uint outWaveBase = waveId * 128u;

    float exposureScale = (useAutoExp != 0u) ? InAutoExp[0] : fixedExposure;

    // 1. Assemble fe_input for 16 full-res pixels (2 rows x 8 cols) using lanes 0..15
    if (lane < 16u) {
        uint r = lane >> 3;        // 0 or 1
        uint c = lane & 7u;        // 0..7
        uint hDst = hh * 2u + r;
        uint wDst = wh0 * 2u + c;
        uint inPixBase = inWaveBase + lane * GS_IN_STRIDE;

        // Zero initialize
        [unroll]
        for (uint k = 0; k < GS_IN_STRIDE; ++k)
            gsIn[inPixBase + k] = float16_t(0.0h);

        if (hDst < imgH && wDst < imgW) {
#if EMBED_TEMPORAL == 0
            {
                float3 col = clamp(nanToZero3(loadColor3(int(hDst), int(wDst)) * exposureScale), 0.0f, OIDN_FLT_MAX);
                col = puForwardNorm(col, normScale);
                gsIn[inPixBase + 0u] = float16_t(col.x);
                gsIn[inPixBase + 1u] = float16_t(col.y);
                gsIn[inPixBase + 2u] = float16_t(col.z);

                uint ch = 3u;
                if (hasAlbedo != 0u) {
                    float3 alb = clamp(nanToZero3(loadRGB(InAlbedo, int(hDst), int(wDst))), 0.0f, 1.0f);
                    gsIn[inPixBase + ch + 0u] = float16_t(alb.x);
                    gsIn[inPixBase + ch + 1u] = float16_t(alb.y);
                    gsIn[inPixBase + ch + 2u] = float16_t(alb.z);
                    ch += 3u;
                }
                if (hasNormal != 0u) {
                    float3 nrm = clamp(nanToZero3(loadRGB(InNormal, int(hDst), int(wDst))), -1.0f, 1.0f) * 0.5f + 0.5f;
                    gsIn[inPixBase + ch + 0u] = float16_t(nrm.x);
                    gsIn[inPixBase + ch + 1u] = float16_t(nrm.y);
                    gsIn[inPixBase + ch + 2u] = float16_t(nrm.z);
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

                gsIn[inPixBase +  0u] = float16_t(col.x);  gsIn[inPixBase +  1u] = float16_t(col.y);  gsIn[inPixBase +  2u] = float16_t(col.z);
                gsIn[inPixBase +  3u] = float16_t(dalb.x); gsIn[inPixBase +  4u] = float16_t(dalb.y); gsIn[inPixBase +  5u] = float16_t(dalb.z);
                gsIn[inPixBase +  6u] = float16_t(salb.x); gsIn[inPixBase +  7u] = float16_t(salb.y); gsIn[inPixBase +  8u] = float16_t(salb.z);
                gsIn[inPixBase +  9u] = float16_t(nrm.x);  gsIn[inPixBase + 10u] = float16_t(nrm.y);  gsIn[inPixBase + 11u] = float16_t(nrm.z);
                gsIn[inPixBase + 12u] = float16_t(rgh);
                gsIn[inPixBase + 13u] = float16_t(mds.z);
                gsIn[inPixBase + 14u] = float16_t(mds.w);
                gsIn[inPixBase + 15u] = float16_t(wSrcF - wSrcFl);
                gsIn[inPixBase + 16u] = float16_t(hSrcF - hSrcFl);
                gsIn[inPixBase + 17u] = float16_t(saturate(speed));
                gsIn[inPixBase + 18u] = float16_t(saturate(speed * (1.0f / 64.0f)));
                gsIn[inPixBase + 19u] = float16_t(pOut3.x); gsIn[inPixBase + 20u] = float16_t(pOut3.y); gsIn[inPixBase + 21u] = float16_t(pOut3.z);
                gsIn[inPixBase + 22u] = float16_t(sumHid.x); gsIn[inPixBase + 23u] = float16_t(sumHid.y);
                gsIn[inPixBase + 24u] = float16_t(sumHid.z); gsIn[inPixBase + 25u] = float16_t(sumHid.w);
            }
#else
            if (temporal == 0u) {
                float3 col = clamp(nanToZero3(loadColor3(int(hDst), int(wDst)) * exposureScale), 0.0f, OIDN_FLT_MAX);
                col = puForwardNorm(col, normScale);
                gsIn[inPixBase + 0u] = float16_t(col.x);
                gsIn[inPixBase + 1u] = float16_t(col.y);
                gsIn[inPixBase + 2u] = float16_t(col.z);

                uint ch = 3u;
                if (hasAlbedo != 0u) {
                    float3 alb = clamp(nanToZero3(loadRGB(InAlbedo, int(hDst), int(wDst))), 0.0f, 1.0f);
                    gsIn[inPixBase + ch + 0u] = float16_t(alb.x);
                    gsIn[inPixBase + ch + 1u] = float16_t(alb.y);
                    gsIn[inPixBase + ch + 2u] = float16_t(alb.z);
                    ch += 3u;
                }
                if (hasNormal != 0u) {
                    float3 nrm = clamp(nanToZero3(loadRGB(InNormal, int(hDst), int(wDst))), -1.0f, 1.0f) * 0.5f + 0.5f;
                    gsIn[inPixBase + ch + 0u] = float16_t(nrm.x);
                    gsIn[inPixBase + ch + 1u] = float16_t(nrm.y);
                    gsIn[inPixBase + ch + 2u] = float16_t(nrm.z);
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

                gsIn[inPixBase +  0u] = float16_t(col.x);  gsIn[inPixBase +  1u] = float16_t(col.y);  gsIn[inPixBase +  2u] = float16_t(col.z);
                gsIn[inPixBase +  3u] = float16_t(dalb.x); gsIn[inPixBase +  4u] = float16_t(dalb.y); gsIn[inPixBase +  5u] = float16_t(dalb.z);
                gsIn[inPixBase +  6u] = float16_t(salb.x); gsIn[inPixBase +  7u] = float16_t(salb.y); gsIn[inPixBase +  8u] = float16_t(salb.z);
                gsIn[inPixBase +  9u] = float16_t(nrm.x);  gsIn[inPixBase + 10u] = float16_t(nrm.y);  gsIn[inPixBase + 11u] = float16_t(nrm.z);
                gsIn[inPixBase + 12u] = float16_t(rgh);
                gsIn[inPixBase + 13u] = float16_t(mds.z);
                gsIn[inPixBase + 14u] = float16_t(mds.w);
                gsIn[inPixBase + 15u] = float16_t(wSrcF - wSrcFl);
                gsIn[inPixBase + 16u] = float16_t(hSrcF - hSrcFl);
                gsIn[inPixBase + 17u] = float16_t(saturate(speed));
                gsIn[inPixBase + 18u] = float16_t(saturate(speed * (1.0f / 64.0f)));
                gsIn[inPixBase + 19u] = float16_t(pOut3.x); gsIn[inPixBase + 20u] = float16_t(pOut3.y); gsIn[inPixBase + 21u] = float16_t(pOut3.z);
                gsIn[inPixBase + 22u] = float16_t(sumHid.x); gsIn[inPixBase + 23u] = float16_t(sumHid.y);
                gsIn[inPixBase + 24u] = float16_t(sumHid.z); gsIn[inPixBase + 25u] = float16_t(sumHid.w);
            }
#endif
        }
    }
    EMBED_BARRIER();

    // 2. conv_a: [16 x inCPadded] F16 * [inCPadded x 64] F16 -> [16 x 64] F32 + BiasA -> ReLU -> F16 gsMid
    Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE> accA[4];
    [unroll] for (uint k = 0u; k < 4u; ++k)
        accA[k] = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE>::Splat(0.0f);

#if EMBED_TEMPORAL == 0
    {
        auto matA = Matrix<ComponentType::F16, 16, 16, MatrixUse::A, LINALG_SCOPE>::Load(
            gsIn, inWaveBase, 16u, MatrixLayout::RowMajor);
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
            gsIn, inWaveBase + icTile, 32u, MatrixLayout::RowMajor);
        [unroll] for (uint k = 0u; k < 4u; ++k) {
            uint ocTile = k * 16u;
            uint wOffBytes = (ocTile * 32u + icTile) * 2u;
            auto matB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, LINALG_SCOPE>::Load<16>(
                WeightA, wOffBytes, 32u * 2u, MatrixLayout::ColMajor);
            accA[k].MultiplyAccumulate(matA, matB);
        }
    }
#else
    for (uint icTile = 0u; icTile < inCPadded; icTile += 16u) {
        auto matA = Matrix<ComponentType::F16, 16, 16, MatrixUse::A, LINALG_SCOPE>::Load(
            gsIn, inWaveBase + icTile, 32u, MatrixLayout::RowMajor);
        [unroll] for (uint k = 0u; k < 4u; ++k) {
            uint ocTile = k * 16u;
            uint wOffBytes = (ocTile * inCPadded + icTile) * 2u;
            auto matB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, LINALG_SCOPE>::Load<16>(
                WeightA, wOffBytes, inCPadded * 2u, MatrixLayout::ColMajor);
            accA[k].MultiplyAccumulate(matA, matB);
        }
    }
#endif
    [unroll] for (uint k = 0u; k < 4u; ++k) {
        uint ocTile = k * 16u;
        accA[k].Store(gsAcc, accWaveBase, 16u, MatrixLayout::RowMajor);
        EMBED_BARRIER();
        float bA = BiasA[ocTile + (lane & 15u)];
        for (uint i = lane; i < 256u; i += 32u) {
            uint p = i >> 4;
            uint o = i & 15u;
            float v = max(gsAcc[accWaveBase + i] + bA, 0.0f);
            gsMid[midWaveBase + p * 64u + ocTile + o] = float16_t(v);
        }
        EMBED_BARRIER();
    }

    // 3. conv_b: [16 x 64] F16 * [64 x 32] F16 -> [16 x 32] F32 + BiasB -> round + clamp[0..255] -> 2x2 pixel-unshuffle
    Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE> accB[2];
    accB[0] = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE>::Splat(0.0f);
    accB[1] = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE>::Splat(0.0f);
    [unroll] for (uint icTile = 0u; icTile < 64u; icTile += 16u) {
        auto matA = Matrix<ComponentType::F16, 16, 16, MatrixUse::A, LINALG_SCOPE>::Load(
            gsMid, midWaveBase + icTile, 64u, MatrixLayout::RowMajor);
        [unroll] for (uint k = 0u; k < 2u; ++k) {
            uint ocTile = k * 16u;
            uint wOffBytes = (ocTile * 64u + icTile) * 2u;
            auto matB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, LINALG_SCOPE>::Load<16>(
                WeightB, wOffBytes, 64u * 2u, MatrixLayout::ColMajor);
            accB[k].MultiplyAccumulate(matA, matB);
        }
    }
    [unroll] for (uint k = 0u; k < 2u; ++k) {
        uint ocTile = k * 16u;
        accB[k].Store(gsAcc, accWaveBase, 16u, MatrixLayout::RowMajor);
        EMBED_BARRIER();

        uint o = lane & 15u;
        uint ch = ocTile + o;
        float b = BiasB[ch];
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint u = idx >> 4; // 0..3 half-res column
            float f00 = gsAcc[accWaveBase + (0u * 8u + (u * 2u + 0u)) * 16u + o] + b;
            float f01 = gsAcc[accWaveBase + (0u * 8u + (u * 2u + 1u)) * 16u + o] + b;
            float f10 = gsAcc[accWaveBase + (1u * 8u + (u * 2u + 0u)) * 16u + o] + b;
            float f11 = gsAcc[accWaveBase + (1u * 8u + (u * 2u + 1u)) * 16u + o] + b;

#if defined(USE_FP8)
            float4 v4 = clamp(float4(f00, f01, f10, f11), 0.0f, 255.0f);
            uint packed = Convert<ComponentType::F8_E4M3FN, ComponentType::F32>(v4).Data.x;
#else
            uint v00 = uint(clamp(round(f00), 0.0f, 255.0f));
            uint v01 = uint(clamp(round(f01), 0.0f, 255.0f));
            uint v10 = uint(clamp(round(f10), 0.0f, 255.0f));
            uint v11 = uint(clamp(round(f11), 0.0f, 255.0f));
            uint packed = v00 | (v01 << 8) | (v10 << 16) | (v11 << 24);
#endif
            gsOutPacked[outWaveBase + u * 32u + ch] = packed;
        }
        EMBED_BARRIER();
    }

    // 4. Write 4 half-res pixels (512 bytes = 32 uint4s -> 1 coalesced Store4 per lane!)
    {
        uint u   = lane >> 3;  // 0..3 half-res pixel
        uint dw4 = lane & 7u;  // 0..7 uint4 within 128B pixel
        uint wh  = wh0 + u;
        if (wh < halfW) {
            uint srcIdx = outWaveBase + u * 32u + dw4 * 4u;
            uint4 pack4 = uint4(gsOutPacked[srcIdx + 0u], gsOutPacked[srcIdx + 1u],
                                gsOutPacked[srcIdx + 2u], gsOutPacked[srcIdx + 3u]);
            uint byteOff = ((hh * halfW + wh) * 128u) + dw4 * 16u;
            OutEmbed.Store4(byteOff, pack4);
        }
    }
}
