// OIDN 3 Single-Pass Multi-Scale InputPyramid (SM 6.6)
// Builds ALL 5 pyramid levels (L0..L4) in ONE compute dispatch [numthreads(16,16,1)]!
// Each 16x16 workgroup produces:
//   16x16 of L0, 8x8 of L1, 4x4 of L2, 2x2 of L3, 1x1 of L4 via 4 KB LDS reduction,
//   eliminating 4 dispatches, 4 UAV barriers, and ~44.5 MB of intermediate VRAM reads at 1080p!
//   Bit-exact with OIDN 3 FP16 round-to-half at every pyramid level.
// Compile-time specialization:
//   PYRAMID_TEMPORAL = 0 (Spatial: 4+1 KB LDS, no temporal regs/branches)
//                      1 (Temporal: LDS-cached 3x3 InColor resample halo + packed FP16 history/warp)
#if !defined(PYRAMID_TEMPORAL)
  #define PYRAMID_TEMPORAL 0
#endif
#include "common.hlsli"

cbuffer PyramidCB : register(b0) {
    uint imgW;        // logical output width
    uint imgH;        // logical output height
    uint srcW;        // input color width (== imgW for spatial)
    uint srcH;        // input color height
    uint tileW;       // padded level 0 width (multiple of 32)
    uint tileH;       // padded level 0 height (multiple of 32)
    uint imgC;        // 1..4
    uint temporal;    // 0 = spatial, 1 = temporal
    uint featCPadded; // dec0 feature stride in bytes (32 for temporal)
    uint demodulate;    // 1 = demodulate Pyramid color path by effective Albedo
    uint hasSpecAlbedo; // 1 = include InSpecAlbedo in effective Albedo
    float accumScale;
    float jitterX;
    float jitterY;
    float invScaleX;
    float invScaleY;
    float upscaleX;
    float upscaleY;
    float demodEps;
    uint _pad0;
};

StructuredBuffer<float>  InColor          : register(t0);
ByteAddressBuffer        InDec0Feat       : register(t1); // [tileH][tileW][featCPadded] E3M4 bytes
StructuredBuffer<uint2>  InWarpedPrev     : register(t2); // [imgH][imgW] packed FP16x4 (8B/px)
StructuredBuffer<uint2>  InWarpedHid      : register(t3); // [imgH][imgW] packed FP16x4 (8B/px)
StructuredBuffer<float>  InAlbedo         : register(t4); // [srcH][srcW][3]
StructuredBuffer<float>  InSpecAlbedo     : register(t5); // [srcH][srcW][3]
StructuredBuffer<float4> InDilatedMDS     : register(t6); // [srcH][srcW] (mx, my, disocc, slope)
StructuredBuffer<uint2>  InHistAlbedoPrev : register(t7); // [imgH][imgW] packed FP16x4 (8B/px)

RWStructuredBuffer<uint2>  OutPyr0       : register(u0); // [tileH][tileW] packed FP16x4 (8B/px)
RWStructuredBuffer<uint2>  OutPyr1       : register(u1); // [tileH/2][tileW/2] packed FP16x4
RWStructuredBuffer<uint2>  OutPyr2       : register(u2); // [tileH/4][tileW/4] packed FP16x4
RWStructuredBuffer<uint2>  OutPyr3       : register(u3); // [tileH/8][tileW/8] packed FP16x4
RWStructuredBuffer<uint2>  OutPyr4       : register(u4); // [tileH/16][tileW/16] packed FP16x4
RWStructuredBuffer<uint2>  OutHistHidden : register(u5); // [imgH][imgW] packed FP16x4 (temporal)
RWStructuredBuffer<uint2>  OutHistAlbedo : register(u6); // [imgH][imgW] packed FP16x4 (demodulate)

groupshared float4 gsPyrA[16 * 16]; // 4 KB LDS (L0 -> L2)
groupshared float4 gsPyrB[8 * 8];   // 1 KB LDS (L1 -> L3) ping-pong avoids cross-wave data race!
#if PYRAMID_TEMPORAL == 1
groupshared float4 gsSrc[18 * 18];  // 5.1 KB LDS: cooperative InColor halo for 3x3 resample (9x fewer global loads!)
#endif

float4 loadSanitizedColor(int h, int w) {
    int ch = clamp(h, 0, int(srcH) - 1);
    int cw = clamp(w, 0, int(srcW) - 1);
    uint base = (uint(ch) * srcW + uint(cw)) * imgC;
    float4 c = float4(0, 0, 0, 0);
    c.x = clamp(nanToZero(InColor[base + 0u]), 0.0f, OIDN_HLF_MAX);
    if (imgC > 1u) c.y = clamp(nanToZero(InColor[base + 1u]), 0.0f, OIDN_HLF_MAX);
    if (imgC > 2u) c.z = clamp(nanToZero(InColor[base + 2u]), 0.0f, OIDN_HLF_MAX);
    if (imgC > 3u) c.w = clamp(nanToZero(InColor[base + 3u]), 0.0f, OIDN_HLF_MAX);
    return c;
}

float4 roundToHalf4(float4 v) {
    return float4(roundToHalf(v.x), roundToHalf(v.y), roundToHalf(v.z), roundToHalf(v.w));
}

float3 loadSanitizedEffAlbedo(int h, int w) {
    int ch = clamp(h, 0, int(srcH) - 1);
    int cw = clamp(w, 0, int(srcW) - 1);
    uint base = (uint(ch) * srcW + uint(cw)) * 3u;
    float3 a = float3(
        clamp(nanToZero(InAlbedo[base + 0u]), 0.0f, 1.0f),
        clamp(nanToZero(InAlbedo[base + 1u]), 0.0f, 1.0f),
        clamp(nanToZero(InAlbedo[base + 2u]), 0.0f, 1.0f));
    if (hasSpecAlbedo != 0u) {
        a += float3(
            clamp(nanToZero(InSpecAlbedo[base + 0u]), 0.0f, 1.0f),
            clamp(nanToZero(InSpecAlbedo[base + 1u]), 0.0f, 1.0f),
            clamp(nanToZero(InSpecAlbedo[base + 2u]), 0.0f, 1.0f));
    }
    return max(a, float3(demodEps, demodEps, demodEps));
}

float unpackE3M4From5Words(uint w3, uint4 w4_7, uint ch) {
    // ch is in [14..29]: word 3 holds ch 12..15, w4_7.xyzw hold ch 16..31
    uint word = (ch < 16u) ? w3 : ((ch < 20u) ? w4_7.x : ((ch < 24u) ? w4_7.y : ((ch < 28u) ? w4_7.z : w4_7.w)));
    uint b = (word >> ((ch & 3u) * 8u)) & 0xFFu;
    return e3m4ByteToFloat(b);
}

[numthreads(16, 16, 1)]
void cs_build_all(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {
    uint w = dtid.x;
    uint h = dtid.y;
    uint lx = gtid.x;
    uint ly = gtid.y;

#if PYRAMID_TEMPORAL == 1
    // Cooperatively load the exact InColor source halo needed by this 16x16 output tile into gsSrc (<= 18x18)!
    int wSrcMin = int(floor((float(min(gid.x * 16u,       imgW - 1u)) + 0.5f) * invScaleX + jitterX)) - 1;
    int wSrcMax = int(floor((float(min(gid.x * 16u + 15u, imgW - 1u)) + 0.5f) * invScaleX + jitterX)) + 1;
    int hSrcMin = int(floor((float(min(gid.y * 16u,       imgH - 1u)) + 0.5f) * invScaleY + jitterY)) - 1;
    int hSrcMax = int(floor((float(min(gid.y * 16u + 15u, imgH - 1u)) + 0.5f) * invScaleY + jitterY)) + 1;
    uint spanW  = uint(max(wSrcMax - wSrcMin + 1, 1));
    uint spanH  = uint(max(hSrcMax - hSrcMin + 1, 1));
    bool useSrcLds = (spanW <= 18u && spanH <= 18u);
    if (useSrcLds) {
        uint totalSrc = spanW * spanH;
        for (uint i = gidx; i < totalSrc; i += 256u) {
            uint sy = i / spanW;
            uint sx = i - sy * spanW;
            gsSrc[sy * 18u + sx] = loadSanitizedColor(hSrcMin + int(sy), wSrcMin + int(sx));
        }
    }
    GroupMemoryBarrierWithGroupSync();
#endif

    float4 l0Val = float4(0, 0, 0, 0);
    if (w < tileW && h < tileH) {
        uint hClamp = min(h, imgH - 1u);
        uint wClamp = min(w, imgW - 1u);

        float4 outVal;
#if PYRAMID_TEMPORAL == 0
        outVal = loadSanitizedColor(int(hClamp), int(wClamp));
        if (demodulate != 0u) {
            uint2 packedAlb = packHalf4(float4(loadSanitizedEffAlbedo(int(hClamp), int(wClamp)), 1.0f));
            if (h < imgH && w < imgW) OutHistAlbedo[h * imgW + w] = packedAlb;
            float3 effAlb = unpackHalf4(packedAlb).xyz;
            outVal.xyz = clamp(outVal.xyz / effAlb, 0.0f, OIDN_HLF_MAX);
        }
#else
        {
            // Load channels 12..31 in just 2 loads (1 scalar + 1 Load4) instead of 17 separate loads!
            uint featBase = (hClamp * tileW + wClamp) * featCPadded;
            uint  w3   = InDec0Feat.Load(featBase + 12u);
            uint4 w4_7 = InDec0Feat.Load4(featBase + 16u);

            // Temporal group B starts at channel 14:
            //   14..17: hidden (4), 18: hiddenBlend, 19: histGate, 20..28: resample (9), 29: histWeight
            float histGate = oidnSigmoid(unpackE3M4From5Words(w3, w4_7, 19u));

            if (h < imgH && w < imgW) {
                float4 hNew = float4(
                    oidnSigmoid(unpackE3M4From5Words(w3, w4_7, 14u)),
                    oidnSigmoid(unpackE3M4From5Words(w3, w4_7, 15u)),
                    oidnSigmoid(unpackE3M4From5Words(w3, w4_7, 16u)),
                    oidnSigmoid(unpackE3M4From5Words(w3, w4_7, 17u)));
                float hBlend = oidnSigmoid(unpackE3M4From5Words(w3, w4_7, 18u)) * histGate * accumScale;
                float4 hPrev = unpackHalf4(InWarpedHid[h * imgW + w]);
                OutHistHidden[h * imgW + w] = packHalf4(hNew + hBlend * (hPrev - hNew));
            }

            float logits[9];
            float maxL = -1e30f;
            [unroll]
            for (uint k = 0u; k < 9u; ++k) {
                logits[k] = unpackE3M4From5Words(w3, w4_7, 20u + k);
                maxL = max(maxL, logits[k]);
            }
            float sumW = 0.0f;
            [unroll]
            for (uint k = 0u; k < 9u; ++k) {
                logits[k] = exp(logits[k] - maxL);
                sumW += logits[k];
            }
            float invSum = 1.0f / sumW;

            int hSrc0 = int(floor((float(hClamp) + 0.5f) * invScaleY + jitterY));
            int wSrc0 = int(floor((float(wClamp) + 0.5f) * invScaleX + jitterX));

            float4 resampled = float4(0, 0, 0, 0);
            if (useSrcLds) {
                uint ly0 = uint(hSrc0 - 1 - hSrcMin);
                uint lx0 = uint(wSrc0 - 1 - wSrcMin);
                [unroll]
                for (uint kh = 0u; kh < 3u; ++kh) {
                    uint rowOff = (ly0 + kh) * 18u + lx0;
                    [unroll]
                    for (uint kw = 0u; kw < 3u; ++kw) {
                        resampled += gsSrc[rowOff + kw] * (logits[kh * 3u + kw] * invSum);
                    }
                }
            } else {
                [unroll]
                for (int kh = 0; kh < 3; ++kh) {
                    [unroll]
                    for (int kw = 0; kw < 3; ++kw) {
                        float4 tap = loadSanitizedColor(hSrc0 + kh - 1, wSrc0 + kw - 1);
                        resampled += tap * (logits[uint(kh * 3 + kw)] * invSum);
                    }
                }
            }

            float histWeight = oidnSigmoid(unpackE3M4From5Words(w3, w4_7, 29u)) * histGate * accumScale;
            float4 prevOut = unpackHalf4(InWarpedPrev[hClamp * imgW + wClamp]);
            outVal = resampled + histWeight * (prevOut - resampled);

            if (demodulate != 0u) {
                float3 resAlb = float3(0.0f, 0.0f, 0.0f);
                [unroll]
                for (int kh = 0; kh < 3; ++kh) {
                    [unroll]
                    for (int kw = 0; kw < 3; ++kw) {
                        resAlb += loadSanitizedEffAlbedo(hSrc0 + kh - 1, wSrc0 + kw - 1) * (logits[uint(kh * 3 + kw)] * invSum);
                    }
                }
                float3 effAlb = resAlb;
                if (accumScale > 0.0f) {
                    int hsClamp = clamp(hSrc0, 0, int(srcH) - 1);
                    int wsClamp = clamp(wSrc0, 0, int(srcW) - 1);
                    float4 mds = InDilatedMDS[uint(hsClamp) * srcW + uint(wsClamp)];
                    float wPrev = float(wClamp) + mds.x * upscaleX;
                    float hPrev = float(hClamp) + mds.y * upscaleY;
                    float wPF = floor(wPrev);
                    float hPF = floor(hPrev);
                    float fx = wPrev - wPF;
                    float fy = hPrev - hPF;
                    int x0 = int(wPF);
                    int y0 = int(hPF);
                    if (x0 >= 0 && x0 < int(imgW) && y0 >= 0 && y0 < int(imgH)) {
                        int x1 = min(x0 + 1, int(imgW) - 1);
                        int y1 = min(y0 + 1, int(imgH) - 1);
                        float3 a00 = unpackHalf4(InHistAlbedoPrev[uint(y0) * imgW + uint(x0)]).xyz;
                        float3 a10 = unpackHalf4(InHistAlbedoPrev[uint(y0) * imgW + uint(x1)]).xyz;
                        float3 a01 = unpackHalf4(InHistAlbedoPrev[uint(y1) * imgW + uint(x0)]).xyz;
                        float3 a11 = unpackHalf4(InHistAlbedoPrev[uint(y1) * imgW + uint(x1)]).xyz;
                        float3 prevAlb = lerp(lerp(a00, a10, fx), lerp(a01, a11, fx), fy);
                        effAlb = resAlb + histWeight * (prevAlb - resAlb);
                    }
                }
                effAlb = max(effAlb, float3(demodEps, demodEps, demodEps));
                uint2 packedAlb = packHalf4(float4(effAlb, 1.0f));
                if (h < imgH && w < imgW) OutHistAlbedo[h * imgW + w] = packedAlb;
                effAlb = unpackHalf4(packedAlb).xyz;
                outVal.xyz = clamp(outVal.xyz / effAlb, 0.0f, OIDN_HLF_MAX);
            }
        }
#endif

        uint2 p0 = packHalf4(outVal);
        l0Val = unpackHalf4(p0);
        OutPyr0[h * tileW + w] = p0;
    }

    gsPyrA[ly * 16u + lx] = l0Val;
    GroupMemoryBarrierWithGroupSync();

    // Level 1: 8x8 (reads gsPyrA -> writes gsPyrB)
    if (lx < 8u && ly < 8u) {
        float4 avg = (gsPyrA[(ly * 2u + 0u) * 16u + (lx * 2u + 0u)] +
                      gsPyrA[(ly * 2u + 0u) * 16u + (lx * 2u + 1u)] +
                      gsPyrA[(ly * 2u + 1u) * 16u + (lx * 2u + 0u)] +
                      gsPyrA[(ly * 2u + 1u) * 16u + (lx * 2u + 1u)]) * 0.25f;
        uint2 p1 = packHalf4(avg);
        uint w1 = gid.x * 8u + lx;
        uint h1 = gid.y * 8u + ly;
        uint tw1 = tileW >> 1;
        uint th1 = tileH >> 1;
        if (w1 < tw1 && h1 < th1) OutPyr1[h1 * tw1 + w1] = p1;
        gsPyrB[ly * 8u + lx] = unpackHalf4(p1);
    }
    GroupMemoryBarrierWithGroupSync();

    // Level 2: 4x4 (reads gsPyrB -> writes gsPyrA)
    if (lx < 4u && ly < 4u) {
        float4 avg = (gsPyrB[(ly * 2u + 0u) * 8u + (lx * 2u + 0u)] +
                      gsPyrB[(ly * 2u + 0u) * 8u + (lx * 2u + 1u)] +
                      gsPyrB[(ly * 2u + 1u) * 8u + (lx * 2u + 0u)] +
                      gsPyrB[(ly * 2u + 1u) * 8u + (lx * 2u + 1u)]) * 0.25f;
        uint2 p2 = packHalf4(avg);
        uint w2 = gid.x * 4u + lx;
        uint h2 = gid.y * 4u + ly;
        uint tw2 = tileW >> 2;
        uint th2 = tileH >> 2;
        if (w2 < tw2 && h2 < th2) OutPyr2[h2 * tw2 + w2] = p2;
        gsPyrA[ly * 4u + lx] = unpackHalf4(p2);
    }
    GroupMemoryBarrierWithGroupSync();

    // Level 3: 2x2 (reads gsPyrA -> writes gsPyrB)
    if (lx < 2u && ly < 2u) {
        float4 avg = (gsPyrA[(ly * 2u + 0u) * 4u + (lx * 2u + 0u)] +
                      gsPyrA[(ly * 2u + 0u) * 4u + (lx * 2u + 1u)] +
                      gsPyrA[(ly * 2u + 1u) * 4u + (lx * 2u + 0u)] +
                      gsPyrA[(ly * 2u + 1u) * 4u + (lx * 2u + 1u)]) * 0.25f;
        uint2 p3 = packHalf4(avg);
        uint w3 = gid.x * 2u + lx;
        uint h3 = gid.y * 2u + ly;
        uint tw3 = tileW >> 3;
        uint th3 = tileH >> 3;
        if (w3 < tw3 && h3 < th3) OutPyr3[h3 * tw3 + w3] = p3;
        gsPyrB[ly * 2u + lx] = unpackHalf4(p3);
    }
    GroupMemoryBarrierWithGroupSync();

    // Level 4: 1x1 (reads gsPyrB)
    if (lx == 0u && ly == 0u) {
        float4 avg = (gsPyrB[0u] + gsPyrB[1u] + gsPyrB[2u] + gsPyrB[3u]) * 0.25f;
        uint w4 = gid.x;
        uint h4 = gid.y;
        uint tw4 = tileW >> 4;
        uint th4 = tileH >> 4;
        if (w4 < tw4 && h4 < th4) OutPyr4[h4 * tw4 + w4] = packHalf4(avg);
    }
}
