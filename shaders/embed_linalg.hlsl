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
#if !defined(EMBED_MID_C)
  #define EMBED_MID_C 64
#endif
#if !defined(EMBED_OUT_C)
  #define EMBED_OUT_C 32
#endif
#include <dx/linalg.h>
#include "common.hlsli"

using namespace dx::linalg;

#if defined(USE_THREAD_MULOPT)
  #define WAVE_SIZE_ATTR [WaveSize(32)]
  #define EMBED_WAVES 4u
  #define EMBED_THREADS 128
#elif defined(USE_WAVE_SCOPE)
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
StructuredBuffer<float4>               InDilatedMDS  : register(t6);
StructuredBuffer<vector<float16_t, 4>> InHistOutput  : register(t7); // [imgH][imgW] native FP16x4 (8B/px)
StructuredBuffer<vector<float16_t, 4>> InHistHidden  : register(t8); // [imgH][imgW] native FP16x4 (8B/px)
StructuredBuffer<float>                InAutoExp     : register(t9);
ByteAddressBuffer        WeightA       : register(t10); // [inCPadded][64] F16 ColMajor or [64][inCPadded] MulOptimal
#if defined(USE_THREAD_MULOPT)
ByteAddressBuffer        BiasA         : register(t11); // [64] F32 (VectorRef)
ByteAddressBuffer        WeightB       : register(t12); // [32][64] F16 MulOptimal
ByteAddressBuffer        BiasB         : register(t13); // [32] F32 (VectorRef)
#else
StructuredBuffer<float>  BiasA         : register(t11); // [64] F32
ByteAddressBuffer        WeightB       : register(t12); // [64][32] F16 ColMajor (GPU-converted)
StructuredBuffer<float>  BiasB         : register(t13); // [32] F32
#endif

RWByteAddressBuffer                      OutEmbed      : register(u0); // [tileH/2][tileW/2][128] U8 HWC
RWStructuredBuffer<vector<float16_t, 4>> OutWarpedPrev : register(u1); // [imgH][imgW] native FP16x4 (8B/px)
RWStructuredBuffer<vector<float16_t, 4>> OutWarpedHid  : register(u2); // [imgH][imgW] native FP16x4 (8B/px)

// Each wave processes a 2x8 full-res pixel patch = 16 pixels = 1x4 half-res (unshuffled) pixels.
// Wave32 path uses 4 waves [numthreads(128,1,1)] -> 2x32 full-res = 1x16 half-res per WG,
// sharing WeightA/WeightB in L0/L1 and writing 512B per wave via 128-bit Store4.
// Alias gsIn (0.5/1 KB) and gsMid (16 x 72 halfs = 2.25 KB, +8 half pad kills 16-way bank conflicts!)
// into a single gsWork buffer per wave, plus gsAcc (1 KB) -> only 3.25 KB/wave (13 KB for 4 waves)!
#if defined(USE_THREAD_MULOPT)
// Only 1 KB/wave (4 KB total) to pack 2x2 pixel-unshuffle into contiguous 512B Store4 bursts!
groupshared uint gsPack[EMBED_WAVES * 256];

uint4 transpose4x4Bytes(uint q0, uint q1, uint q2, uint q3) {
    uint c0 = ((q0 >>  0) & 0xFFu) | (((q1 >>  0) & 0xFFu) << 8) | (((q2 >>  0) & 0xFFu) << 16) | (((q3 >>  0) & 0xFFu) << 24);
    uint c1 = ((q0 >>  8) & 0xFFu) | (((q1 >>  8) & 0xFFu) << 8) | (((q2 >>  8) & 0xFFu) << 16) | (((q3 >>  8) & 0xFFu) << 24);
    uint c2 = ((q0 >> 16) & 0xFFu) | (((q1 >> 16) & 0xFFu) << 8) | (((q2 >> 16) & 0xFFu) << 16) | (((q3 >> 16) & 0xFFu) << 24);
    uint c3 = ((q0 >> 24) & 0xFFu) | (((q1 >> 24) & 0xFFu) << 8) | (((q2 >> 24) & 0xFFu) << 16) | (((q3 >> 24) & 0xFFu) << 24);
    return uint4(c0, c1, c2, c3);
}
#else
#if EMBED_TEMPORAL == 0
  #define GS_IN_STRIDE 16u
#else
  #define GS_IN_STRIDE 32u
#endif
#define GS_MID_STRIDE (uint(EMBED_MID_C) + 8u)
groupshared float16_t gsWork[EMBED_WAVES * 16 * GS_MID_STRIDE]; // holds gsIn then gsMid
groupshared float     gsAcc[EMBED_WAVES * 16 * 16];             // 1.0 KB/wave (also stages gsOutPacked via asfloat)
#endif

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
#if defined(USE_THREAD_MULOPT)
    // MatrixScope::Thread + MatrixLayout::MulOptimal (Cooperative Vector):
    //   1 thread = 1 full-res pixel (ALL 32 lanes active, 0 idle lanes, 0 LDS for activations!)
    //   4 waves [128] = 32 half-res pixels (64x2 full-res pixels) per WG.
    uint waveId = gidx >> 5;
    uint lane   = gidx & 31u;
    uint u      = lane >> 2;  // 0..7 half-res pixel within wave
    uint sub    = lane & 3u;  // 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)
    uint wh0    = (gid.x * EMBED_WAVES + waveId) * 8u;
    uint hh     = gid.y;
    uint halfH  = tileH >> 1;
    uint halfW  = tileW >> 1;
    if (hh >= halfH || wh0 >= halfW) return;

    float exposureScale = (useAutoExp != 0u) ? InAutoExp[0] : fixedExposure;
    uint hDst = hh * 2u + (sub >> 1);
    uint wDst = (wh0 + u) * 2u + (sub & 1u);

  #if EMBED_TEMPORAL == 0
    vector<float16_t, 16> x = (float16_t)0.0h;
    if (hDst < imgH && wDst < imgW) {
        float3 col = clamp(nanToZero3(loadColor3(int(hDst), int(wDst)) * exposureScale), 0.0f, OIDN_FLT_MAX);
        col = puForwardNorm(col, normScale);
        x[0] = float16_t(col.x); x[1] = float16_t(col.y); x[2] = float16_t(col.z);
        uint ch = 3u;
        if (hasAlbedo != 0u) {
            float3 alb = clamp(nanToZero3(loadRGB(InAlbedo, int(hDst), int(wDst))), 0.0f, 1.0f);
            x[ch + 0u] = float16_t(alb.x); x[ch + 1u] = float16_t(alb.y); x[ch + 2u] = float16_t(alb.z);
            ch += 3u;
        }
        if (hasNormal != 0u) {
            float3 nrm = clamp(nanToZero3(loadRGB(InNormal, int(hDst), int(wDst))), -1.0f, 1.0f) * 0.5f + 0.5f;
            x[ch + 0u] = float16_t(nrm.x); x[ch + 1u] = float16_t(nrm.y); x[ch + 2u] = float16_t(nrm.z);
        }
    }
    using MatA = Matrix<ComponentType::F16, EMBED_MID_C, 16, MatrixUse::A, MatrixScope::Thread>;
  #else
    vector<float16_t, 32> x = (float16_t)0.0h;
    if (hDst < imgH && wDst < imgW) {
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
                float4 vOut = inside ? float4(InHistOutput[uint(ty) * imgW + uint(tx)]) : float4(0,0,0,0);
                float4 vHid = inside ? float4(InHistHidden[uint(ty) * imgW + uint(tx)]) : float4(0,0,0,0);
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
        OutWarpedPrev[pixIdx] = vector<float16_t, 4>(sumOut);
        OutWarpedHid[pixIdx]  = vector<float16_t, 4>(sumHid);

        float3 pOut3 = float3(sumOut.x, (imgC > 1u) ? sumOut.y : sumOut.x, (imgC > 2u) ? sumOut.z : ((imgC > 1u) ? sumOut.y : sumOut.x));
        pOut3 = puForwardNorm(clamp(nanToZero3(pOut3 * exposureScale), 0.0f, OIDN_FLT_MAX), normScale);

        x[ 0] = float16_t(col.x);  x[ 1] = float16_t(col.y);  x[ 2] = float16_t(col.z);
        x[ 3] = float16_t(dalb.x); x[ 4] = float16_t(dalb.y); x[ 5] = float16_t(dalb.z);
        x[ 6] = float16_t(salb.x); x[ 7] = float16_t(salb.y); x[ 8] = float16_t(salb.z);
        x[ 9] = float16_t(nrm.x);  x[10] = float16_t(nrm.y);  x[11] = float16_t(nrm.z);
        x[12] = float16_t(rgh);
        x[13] = float16_t(mds.z);
        x[14] = float16_t(mds.w);
        x[15] = float16_t(wSrcF - wSrcFl);
        x[16] = float16_t(hSrcF - hSrcFl);
        x[17] = float16_t(saturate(speed));
        x[18] = float16_t(saturate(speed * (1.0f / 64.0f)));
        x[19] = float16_t(pOut3.x); x[20] = float16_t(pOut3.y); x[21] = float16_t(pOut3.z);
        x[22] = float16_t(sumHid.x); x[23] = float16_t(sumHid.y);
        x[24] = float16_t(sumHid.z); x[25] = float16_t(sumHid.w);
    }
    using MatA = Matrix<ComponentType::F16, EMBED_MID_C, 32, MatrixUse::A, MatrixScope::Thread>;
  #endif

    // conv_a + ReLU directly in registers via MulOptimal (F16 output avoids AMD RDNA 4 fdot2 bug on F32 output)
    MatA matA = MatA::Load<MatrixLayout::MulOptimal>(WeightA, 0u, 0u);
    vector<float16_t, EMBED_MID_C> midRaw = Multiply<float16_t>(matA, x);
    vector<float16_t, EMBED_MID_C> mid;
    [unroll] for (uint i = 0u; i < uint(EMBED_MID_C); ++i) mid[i] = float16_t(max(float(midRaw[i]) + asfloat(BiasA.Load(i * 4u)), 0.0f));

    // conv_b directly in registers via MulOptimal!
    using MatB = Matrix<ComponentType::F16, EMBED_OUT_C, EMBED_MID_C, MatrixUse::A, MatrixScope::Thread>;
    MatB matB = MatB::Load<MatrixLayout::MulOptimal>(WeightB, 0u, 0u);
    vector<float16_t, EMBED_OUT_C> outRaw = Multiply<float16_t>(matB, mid);
    vector<float, EMBED_OUT_C> outF;
    [unroll] for (uint i = 0u; i < uint(EMBED_OUT_C); ++i) outF[i] = float(outRaw[i]) + asfloat(BiasB.Load(i * 4u));

    // Pack quantized bytes into (EMBED_OUT_C/4) uints -> gsPack -> contiguous Store4!
    uint waveBase = waveId * (8u * uint(EMBED_OUT_C));
    [unroll] for (uint k = 0u; k < uint(EMBED_OUT_C / 4); ++k) {
        uint b0 = uint(clamp(round(outF[k * 4u + 0u]), 0.0f, 255.0f));
        uint b1 = uint(clamp(round(outF[k * 4u + 1u]), 0.0f, 255.0f));
        uint b2 = uint(clamp(round(outF[k * 4u + 2u]), 0.0f, 255.0f));
        uint b3 = uint(clamp(round(outF[k * 4u + 3u]), 0.0f, 255.0f));
        gsPack[waveBase + u * uint(EMBED_OUT_C) + k * 4u + sub] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    GroupMemoryBarrier();

  #if EMBED_OUT_C == 16
    uint c4 = lane & 3u;
    uint uOut = lane >> 2;
    uint wh = wh0 + uOut;
    if (wh < halfW) {
        uint bOff = waveBase + uOut * 16u + c4 * 4u;
        uint4 pack4 = transpose4x4Bytes(gsPack[bOff + 0u], gsPack[bOff + 1u],
                                        gsPack[bOff + 2u], gsPack[bOff + 3u]);
        OutEmbed.Store4(((hh * halfW + wh) * 64u) + c4 * 16u, pack4);
    }
  #else
    uint c8 = lane & 7u;
    [unroll] for (uint m = 0u; m < 2u; ++m) {
        uint uOut = m * 4u + (lane >> 3);
        uint wh   = wh0 + uOut;
        if (wh < halfW) {
            uint bOff = waveBase + uOut * 32u + c8 * 4u;
            uint4 pack4 = transpose4x4Bytes(gsPack[bOff + 0u], gsPack[bOff + 1u],
                                            gsPack[bOff + 2u], gsPack[bOff + 3u]);
            OutEmbed.Store4(((hh * halfW + wh) * 128u) + c8 * 16u, pack4);
        }
    }
  #endif
    return;
#else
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
                        float4 vOut = inside ? float4(InHistOutput[uint(ty) * imgW + uint(tx)]) : float4(0,0,0,0);
                        float4 vHid = inside ? float4(InHistHidden[uint(ty) * imgW + uint(tx)]) : float4(0,0,0,0);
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
                OutWarpedPrev[pixIdx] = vector<float16_t, 4>(sumOut);
                OutWarpedHid[pixIdx]  = vector<float16_t, 4>(sumHid);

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
                        float4 vOut = inside ? float4(InHistOutput[uint(ty) * imgW + uint(tx)]) : float4(0,0,0,0);
                        float4 vHid = inside ? float4(InHistHidden[uint(ty) * imgW + uint(tx)]) : float4(0,0,0,0);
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
                OutWarpedPrev[pixIdx] = vector<float16_t, 4>(sumOut);
                OutWarpedHid[pixIdx]  = vector<float16_t, 4>(sumHid);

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

    // 2. conv_a: [16 x inCPadded] F16 * [inCPadded x EMBED_MID_C] F16 (K-sliced stride=32B) -> accA in registers
  #define EMB_A_TILES (EMBED_MID_C / 16)
    Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE> accA[EMB_A_TILES];
    [unroll] for (uint k = 0u; k < uint(EMB_A_TILES); ++k)
        accA[k] = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE>::Splat(0.0f);

#if EMBED_TEMPORAL == 0
    {
        auto matA = Matrix<ComponentType::F16, 16, 16, MatrixUse::A, LINALG_SCOPE>::Load(
            gsWork, workWaveBase, 16u, MatrixLayout::RowMajor);
        [unroll] for (uint k = 0u; k < uint(EMB_A_TILES); ++k) {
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
        [unroll] for (uint k = 0u; k < uint(EMB_A_TILES); ++k) {
            uint ocTile = k * 16u;
            uint wOffBytes = (((icTile >> 4) * uint(EMBED_MID_C)) + ocTile) * 16u * 2u;
            auto matB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, LINALG_SCOPE>::Load<16>(
                WeightA, wOffBytes, 16u * 2u, MatrixLayout::ColMajor);
            accA[k].MultiplyAccumulate(matA, matB);
        }
    }
#else
    for (uint icTile = 0u; icTile < inCPadded; icTile += 16u) {
        auto matA = Matrix<ComponentType::F16, 16, 16, MatrixUse::A, LINALG_SCOPE>::Load(
            gsWork, workWaveBase + icTile, 32u, MatrixLayout::RowMajor);
        [unroll] for (uint k = 0u; k < uint(EMB_A_TILES); ++k) {
            uint ocTile = k * 16u;
            uint wOffBytes = (((icTile >> 4) * uint(EMBED_MID_C)) + ocTile) * 16u * 2u;
            auto matB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, LINALG_SCOPE>::Load<16>(
                WeightA, wOffBytes, 16u * 2u, MatrixLayout::ColMajor);
            accA[k].MultiplyAccumulate(matA, matB);
        }
    }
#endif
    EMBED_BARRIER(); // gsIn in gsWork is now dead -> reuse gsWork as padded gsMid!

    uint oLane = lane & 15u;
    [unroll] for (uint k = 0u; k < uint(EMB_A_TILES); ++k) {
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

    // 3. conv_b: [16 x EMBED_MID_C] F16 * [EMBED_MID_C x EMBED_OUT_C] F16 (K-sliced stride=32B) -> accB in registers
  #define EMB_B_TILES (EMBED_OUT_C / 16)
    Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE> accB[EMB_B_TILES];
    [unroll] for (uint k = 0u; k < uint(EMB_B_TILES); ++k)
        accB[k] = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE>::Splat(0.0f);
    [unroll] for (uint icTile = 0u; icTile < uint(EMBED_MID_C); icTile += 16u) {
        auto matA = Matrix<ComponentType::F16, 16, 16, MatrixUse::A, LINALG_SCOPE>::Load(
            gsWork, workWaveBase + icTile, GS_MID_STRIDE, MatrixLayout::RowMajor);
        [unroll] for (uint k = 0u; k < uint(EMB_B_TILES); ++k) {
            uint ocTile = k * 16u;
            uint wOffBytes = (((icTile >> 4) * uint(EMBED_OUT_C)) + ocTile) * 16u * 2u;
            auto matB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, LINALG_SCOPE>::Load<16>(
                WeightB, wOffBytes, 16u * 2u, MatrixLayout::ColMajor);
            accB[k].MultiplyAccumulate(matA, matB);
        }
    }

    // Quantize & unshuffle into registers, then stage in gsAcc (reused!) for coalesced Store4!
    uint packed0[2];
    uint packed1[2];
    [unroll] for (uint k = 0u; k < uint(EMB_B_TILES); ++k) {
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

    // Reuse gsAcc[accWaveBase ..] as gsOutPacked (0 extra LDS!)
    [unroll] for (uint step = 0u; step < 2u; ++step) {
        uint u = (lane + step * 32u) >> 4;
        gsAcc[accWaveBase + u * uint(EMBED_OUT_C) +  0u + oLane] = asfloat(packed0[step]);
  #if EMBED_OUT_C == 32
        gsAcc[accWaveBase + u * uint(EMBED_OUT_C) + 16u + oLane] = asfloat(packed1[step]);
  #endif
    }
    EMBED_BARRIER();

    // 4. Write 4 half-res pixels via coalesced Store4!
    {
  #if EMBED_OUT_C == 16
        if (lane < 16u) {
            uint u   = lane >> 2;  // 0..3 half-res pixel
            uint dw4 = lane & 3u;  // 0..3 uint4 within 64B pixel
            uint wh  = wh0 + u;
            if (wh < halfW) {
                uint srcIdx = accWaveBase + u * 16u + dw4 * 4u;
                uint4 pack4 = uint4(asuint(gsAcc[srcIdx + 0u]), asuint(gsAcc[srcIdx + 1u]),
                                    asuint(gsAcc[srcIdx + 2u]), asuint(gsAcc[srcIdx + 3u]));
                uint byteOff = ((hh * halfW + wh) * 64u) + dw4 * 16u;
                OutEmbed.Store4(byteOff, pack4);
            }
        }
  #else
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
  #endif
    }
#endif // USE_THREAD_MULOPT
}
