// OIDN 3 InputEmbed Fallback (SM 6.6)
// Bit-exact with scalar reference, optimized for SM 6.6 GPUs:
//   - Compile-time Spatial (REAL_IC=9) / Temporal (REAL_IC=26) specialization
//   - 1 thread = 1 full-res pixel ([numthreads(128, 1, 1)] -> 32 half-res pixels/WG)
//   - Pre-unpacked F32 WeightA/WeightB read via wave-uniform Load4 (scalar L0/constant cache -> SGPRs,
//     zero LDS weight traffic, zero pre-GEMM workgroup barrier)
//   - Chunked 4-channel hidden fusion (float4 outAcc[8] in VGPRs, eliminates mid[64] spill)
//   - 4 KB gsPack epilogue + transpose4x4Bytes -> coalesced 128-bit OutEmbed.Store4
#include "common.hlsli"

#ifndef EMBED_TEMPORAL
#define EMBED_TEMPORAL 0
#endif
#ifndef EMBED_MID_C
#define EMBED_MID_C 64
#endif
#ifndef EMBED_OUT_C
#define EMBED_OUT_C 32
#endif
#define EMBED_OC4 (EMBED_OUT_C / 4)

cbuffer EmbedCB : register(b0) {
    uint imgW;
    uint imgH;
    uint srcW;
    uint srcH;
    uint tileW;
    uint tileH;
    uint imgC;
    uint inCPadded;
    uint temporal;
    uint hasAlbedo;
    uint hasNormal;
    uint useAutoExp;
    float fixedExposure;
    float normScale;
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
StructuredBuffer<uint2>  InHistOutput  : register(t7);
StructuredBuffer<uint2>  InHistHidden  : register(t8);
StructuredBuffer<float>  InAutoExp     : register(t9);
ByteAddressBuffer        WeightA       : register(t10); // [inCPadded][64] F32 RowMajor (pre-unpacked from F16)
StructuredBuffer<float>  BiasA         : register(t11); // [64] F32
ByteAddressBuffer        WeightB       : register(t12); // [64][32] F32 RowMajor (pre-unpacked from F16)
StructuredBuffer<float>  BiasB         : register(t13); // [32] F32

RWByteAddressBuffer       OutEmbed      : register(u0); // [tileH/2][tileW/2][128] U8 HWC
RWStructuredBuffer<uint2> OutWarpedPrev : register(u1);
RWStructuredBuffer<uint2> OutWarpedHid  : register(u2);

// Only 4 KB LDS total -> high WG occupancy across all SM 6.6 GPUs
groupshared uint gsPack[1024];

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

uint4 transpose4x4Bytes(uint q0, uint q1, uint q2, uint q3) {
    uint c0 = ((q0 >>  0) & 0xFFu) | (((q1 >>  0) & 0xFFu) << 8) | (((q2 >>  0) & 0xFFu) << 16) | (((q3 >>  0) & 0xFFu) << 24);
    uint c1 = ((q0 >>  8) & 0xFFu) | (((q1 >>  8) & 0xFFu) << 8) | (((q2 >>  8) & 0xFFu) << 16) | (((q3 >>  8) & 0xFFu) << 24);
    uint c2 = ((q0 >> 16) & 0xFFu) | (((q1 >> 16) & 0xFFu) << 8) | (((q2 >> 16) & 0xFFu) << 16) | (((q3 >> 16) & 0xFFu) << 24);
    uint c3 = ((q0 >> 24) & 0xFFu) | (((q1 >> 24) & 0xFFu) << 8) | (((q2 >> 24) & 0xFFu) << 16) | (((q3 >> 24) & 0xFFu) << 24);
    return uint4(c0, c1, c2, c3);
}

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    uint halfW = tileW >> 1;
    uint halfH = tileH >> 1;
    uint wh0   = gid.x * 32u;
    uint hh    = gid.y;
    if (hh >= halfH || wh0 >= halfW) return;

    // 1. Assemble per-pixel fe_input features in VGPRs
    uint u    = gidx >> 2;  // 0..31 half-res pixel within WG
    uint sub  = gidx & 3u;  // 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)
    uint hDst = hh * 2u + (sub >> 1);
    uint wDst = (wh0 + u) * 2u + (sub & 1u);
    float exposureScale = (useAutoExp != 0u) ? InAutoExp[0] : fixedExposure;

#if EMBED_TEMPORAL == 0
    float x[9];
    [unroll]
    for (uint k = 0u; k < 9u; ++k) x[k] = 0.0f;

    if (hDst < imgH && wDst < imgW) {
        float3 col = clamp(nanToZero3(loadColor3(int(hDst), int(wDst)) * exposureScale), 0.0f, OIDN_FLT_MAX);
        col = puForwardNorm(col, normScale);
        x[0] = roundToHalf(col.x);
        x[1] = roundToHalf(col.y);
        x[2] = roundToHalf(col.z);
        uint ch = 3u;
        if (hasAlbedo != 0u) {
            float3 alb = clamp(nanToZero3(loadRGB(InAlbedo, int(hDst), int(wDst))), 0.0f, 1.0f);
            x[ch + 0u] = roundToHalf(alb.x);
            x[ch + 1u] = roundToHalf(alb.y);
            x[ch + 2u] = roundToHalf(alb.z);
            ch += 3u;
        }
        if (hasNormal != 0u) {
            float3 nrm = clamp(nanToZero3(loadRGB(InNormal, int(hDst), int(wDst))), -1.0f, 1.0f) * 0.5f + 0.5f;
            x[ch + 0u] = roundToHalf(nrm.x);
            x[ch + 1u] = roundToHalf(nrm.y);
            x[ch + 2u] = roundToHalf(nrm.z);
        }
    }
#else
    // Pack 26 exact-FP16 features into 13 uint VGPRs (bit-exact with roundToHalf)
    uint xPack[13];
    [unroll]
    for (uint k = 0u; k < 13u; ++k) xPack[k] = 0u;

    if (hDst < imgH && wDst < imgW) {
        float wSrcF  = (float(wDst) + 0.5f) * invScaleX + jitterX;
        float hSrcF  = (float(hDst) + 0.5f) * invScaleY + jitterY;
        float wSrcFl = floor(wSrcF);
        float hSrcFl = floor(hSrcF);
        int wSrc = clamp(int(wSrcFl), 0, int(srcW) - 1);
        int hSrc = clamp(int(hSrcFl), 0, int(srcH) - 1);

        float3 col  = puForwardNorm(clamp(nanToZero3(loadColor3(hSrc, wSrc) * exposureScale), 0.0f, OIDN_FLT_MAX), normScale);
        float3 dalb = clamp(nanToZero3(loadRGB(InAlbedo, hSrc, wSrc)), 0.0f, 1.0f);
        float3 salb = clamp(nanToZero3(loadRGB(InSpecAlbedo, hSrc, wSrc)), 0.0f, 1.0f);
        float3 nrm  = clamp(nanToZero3(loadRGB(InNormal, hSrc, wSrc)), -1.0f, 1.0f) * 0.5f + 0.5f;
        float  rgh  = clamp(nanToZero(InRoughness[uint(hSrc) * srcW + uint(wSrc)]), 0.0f, 1.0f);

        float4 mds  = InDilatedMDS[uint(hSrc) * srcW + uint(wSrc)];
        uint mvIdx  = (uint(hSrc) * srcW + uint(wSrc)) * 3u;
        float rawMx = clamp(nanToZero(InMotionBack[mvIdx + 0u] * motionScaleX), -OIDN_HLF_MAX, OIDN_HLF_MAX);
        float rawMy = clamp(nanToZero(InMotionBack[mvIdx + 1u] * motionScaleY), -OIDN_HLF_MAX, OIDN_HLF_MAX);
        float spX   = rawMx * upscaleX;
        float spY   = rawMy * upscaleY;
        float speed = sqrt(spX * spX + spY * spY);

        float wPrev = float(wDst) + mds.x * upscaleX;
        float hPrev = float(hDst) + mds.y * upscaleY;
        float wPF   = floor(wPrev);
        float hPF   = floor(hPrev);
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
                float4 vOut = inside ? unpackHalf4(InHistOutput[uint(ty) * imgW + uint(tx)]) : float4(0,0,0,0);
                float4 vHid = inside ? unpackHalf4(InHistHidden[uint(ty) * imgW + uint(tx)]) : float4(0,0,0,0);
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
        OutWarpedPrev[pixIdx] = packHalf4(sumOut);
        OutWarpedHid[pixIdx]  = packHalf4(sumHid);

        float3 pOut3 = float3(sumOut.x, (imgC > 1u) ? sumOut.y : sumOut.x,
                              (imgC > 2u) ? sumOut.z : ((imgC > 1u) ? sumOut.y : sumOut.x));
        pOut3 = puForwardNorm(clamp(nanToZero3(pOut3 * exposureScale), 0.0f, OIDN_FLT_MAX), normScale);

        xPack[ 0] = f32tof16(col.x)  | (f32tof16(col.y)  << 16);
        xPack[ 1] = f32tof16(col.z)  | (f32tof16(dalb.x) << 16);
        xPack[ 2] = f32tof16(dalb.y) | (f32tof16(dalb.z) << 16);
        xPack[ 3] = f32tof16(salb.x) | (f32tof16(salb.y) << 16);
        xPack[ 4] = f32tof16(salb.z) | (f32tof16(nrm.x)  << 16);
        xPack[ 5] = f32tof16(nrm.y)  | (f32tof16(nrm.z)  << 16);
        xPack[ 6] = f32tof16(rgh)    | (f32tof16(mds.z)  << 16);
        xPack[ 7] = f32tof16(mds.w)  | (f32tof16(wSrcF - wSrcFl) << 16);
        xPack[ 8] = f32tof16(hSrcF - hSrcFl) | (f32tof16(saturate(speed)) << 16);
        xPack[ 9] = f32tof16(saturate(speed * (1.0f / 64.0f))) | (f32tof16(pOut3.x) << 16);
        xPack[10] = f32tof16(pOut3.y)  | (f32tof16(pOut3.z)  << 16);
        xPack[11] = f32tof16(sumHid.x) | (f32tof16(sumHid.y) << 16);
        xPack[12] = f32tof16(sumHid.z) | (f32tof16(sumHid.w) << 16);
    }
#endif

    // 2. Fused conv_a + ReLU + conv_b in 4-channel hidden chunks (wave-uniform Load4 -> SGPRs)
    float4 outAcc[EMBED_OC4];
    [unroll]
    for (uint oc4 = 0u; oc4 < uint(EMBED_OC4); ++oc4) {
        outAcc[oc4] = float4(BiasB[oc4 * 4u + 0u], BiasB[oc4 * 4u + 1u],
                             BiasB[oc4 * 4u + 2u], BiasB[oc4 * 4u + 3u]);
    }

    for (uint m = 0u; m < uint(EMBED_MID_C); m += 4u) {
        float4 a4 = float4(BiasA[m + 0u], BiasA[m + 1u], BiasA[m + 2u], BiasA[m + 3u]);

#if EMBED_TEMPORAL == 0
        [unroll]
        for (uint ic = 0u; ic < 9u; ++ic) {
            float4 w4 = asfloat(WeightA.Load4((ic * uint(EMBED_MID_C) + m) * 4u));
            a4 += x[ic] * w4;
        }
#else
        [unroll]
        for (uint p = 0u; p < 13u; ++p) {
            uint pk = xPack[p];
            float x0 = f16tof32(pk);
            float x1 = f16tof32(pk >> 16);
            float4 w0 = asfloat(WeightA.Load4(((p * 2u + 0u) * uint(EMBED_MID_C) + m) * 4u));
            float4 w1 = asfloat(WeightA.Load4(((p * 2u + 1u) * uint(EMBED_MID_C) + m) * 4u));
            a4 += x0 * w0;
            a4 += x1 * w1;
        }
#endif

        float h0 = roundToHalf(max(a4.x, 0.0f));
        float h1 = roundToHalf(max(a4.y, 0.0f));
        float h2 = roundToHalf(max(a4.z, 0.0f));
        float h3 = roundToHalf(max(a4.w, 0.0f));

        uint b0 = (m + 0u) * uint(EMBED_OUT_C * 4);
        [unroll]
        for (uint oc4 = 0u; oc4 < uint(EMBED_OC4); ++oc4)
            outAcc[oc4] += h0 * asfloat(WeightB.Load4(b0 + oc4 * 16u));

        uint b1 = (m + 1u) * uint(EMBED_OUT_C * 4);
        [unroll]
        for (uint oc4 = 0u; oc4 < uint(EMBED_OC4); ++oc4)
            outAcc[oc4] += h1 * asfloat(WeightB.Load4(b1 + oc4 * 16u));

        uint b2 = (m + 2u) * uint(EMBED_OUT_C * 4);
        [unroll]
        for (uint oc4 = 0u; oc4 < uint(EMBED_OC4); ++oc4)
            outAcc[oc4] += h2 * asfloat(WeightB.Load4(b2 + oc4 * 16u));

        uint b3 = (m + 3u) * uint(EMBED_OUT_C * 4);
        [unroll]
        for (uint oc4 = 0u; oc4 < uint(EMBED_OC4); ++oc4)
            outAcc[oc4] += h3 * asfloat(WeightB.Load4(b3 + oc4 * 16u));
    }

    // 3. Epilogue: 4 KB gsPack pixel-unshuffle + coalesced 128-bit Store4
    [unroll]
    for (uint k = 0u; k < uint(EMBED_OC4); ++k) {
        float4 v = outAcc[k];
        uint q0 = uint(clamp(round(v.x), 0.0f, 255.0f));
        uint q1 = uint(clamp(round(v.y), 0.0f, 255.0f));
        uint q2 = uint(clamp(round(v.z), 0.0f, 255.0f));
        uint q3 = uint(clamp(round(v.w), 0.0f, 255.0f));
        gsPack[u * uint(EMBED_OUT_C) + k * 4u + sub] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }

    GroupMemoryBarrierWithGroupSync();

  #if EMBED_OUT_C == 16
    {
        uint uOut = gidx >> 2;
        uint c4   = gidx & 3u;
        uint wh   = wh0 + uOut;
        if (wh < halfW) {
            uint bOff = uOut * 16u + c4 * 4u;
            uint4 pack4 = transpose4x4Bytes(gsPack[bOff + 0u], gsPack[bOff + 1u],
                                            gsPack[bOff + 2u], gsPack[bOff + 3u]);
            OutEmbed.Store4(((hh * halfW + wh) * 64u) + c4 * 16u, pack4);
        }
    }
  #else
    [unroll]
    for (uint m = 0u; m < 2u; ++m) {
        uint idx  = m * 128u + gidx;
        uint uOut = idx >> 3;
        uint c8   = idx & 7u;
        uint wh   = wh0 + uOut;
        if (wh < halfW) {
            uint bOff = uOut * 32u + c8 * 4u;
            uint4 pack4 = transpose4x4Bytes(gsPack[bOff + 0u], gsPack[bOff + 1u],
                                            gsPack[bOff + 2u], gsPack[bOff + 3u]);
            OutEmbed.Store4(((hh * halfW + wh) * 128u) + c8 * 16u, pack4);
        }
    }
  #endif
}
