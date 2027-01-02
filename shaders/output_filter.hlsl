// OIDN 3 Multi-Scale Kernel-Predicting OutputFilter (SM 6.6)
// Compile-time specialized for OUTPUT_K = 5 (Spatial) or OUTPUT_K = 3 (Temporal):
//   - 16x16 ThreadGroup (256 threads) with 20x20 (K=5) / 18x18 (K=3) LDS gsFine halo
//     (halo overhead 1.56x vs 2.25x for 8x8 -> -31% InFine reads)
//   - 10x10 LDS gsCoarse tile (~10x fewer InCoarse global reads)
//   - 128-bit Load4 for E3M4 feature words (2 loads vs 8 scalar loads)
//   - Fully unrolled in-place softmax (eliminates 25-float stack/scratch array!)
#if !defined(OUTPUT_K)
  #define OUTPUT_K 5
#endif
#include "common.hlsli"

cbuffer OutputFilterCB : register(b0) {
    uint fineW;
    uint fineH;
    uint coarseW;
    uint coarseH;
    uint imgW;        // logical output width (for finest L0)
    uint imgH;        // logical output height (for finest L0)
    uint imgC;        // 1..4
    uint K;           // 3 or 5 (matches OUTPUT_K)
    uint featCPadded; // stride of E3M4 features in bytes per pixel (multiple of 16: 16 or 32)
    uint hasCoarse;   // 0 for L4 (coarsest), 1 for L3..L0
    uint isFinest;    // 1 for L0 (writes final output image)
    uint storeHistory;// 1 for temporal L0
    uint demodulate;  // 1 = remodulate L0 output by InDemodAlbedo before storing OutHistory/OutImage
    uint3 _pad0;
};

StructuredBuffer<uint2>    InFine        : register(t0); // [fineH][fineW] packed FP16x4 (8B/px)
StructuredBuffer<uint2>    InCoarse      : register(t1); // [coarseH][coarseW] packed FP16x4 (8B/px)
ByteAddressBuffer          InFeatures    : register(t2); // [fineH][fineW][featCPadded] E3M4 bytes
StructuredBuffer<uint2>    InDemodAlbedo : register(t3); // [imgH][imgW] packed FP16x4 (8B/px)

RWStructuredBuffer<uint2>  OutTensor  : register(u0); // [fineH][fineW] packed FP16x4 (not finest)
RWStructuredBuffer<float>  OutImage   : register(u1); // [imgH][imgW][imgC] (finest)
RWStructuredBuffer<uint2>  OutHistory : register(u2); // [imgH][imgW] packed FP16x4 (finest + storeHistory)

#define FILTER_HALO (OUTPUT_K / 2)
#define FILTER_N    (OUTPUT_K * OUTPUT_K)
#define FINE_DIM    (16 + 2 * FILTER_HALO) // 20 (K=5) or 18 (K=3)
#define FINE_COUNT  (FINE_DIM * FINE_DIM)  // 400 or 324

groupshared float4 gsFine[FINE_COUNT];     // 6.4 KB (K=5) or 5.2 KB (K=3)
groupshared float4 gsCoarse[10 * 10];      // 1.6 KB (covers coarse [(gid*8-1)..(gid*8+8)])

float unpackByte(uint4 w0, uint4 w1, uint ch) {
    uint wordIdx = ch >> 2;
    uint word;
#if OUTPUT_K == 3
    // K=3 only uses channels 0..13 (always inside w0!) -> zero w1 reads or live VGPRs!
    word = (wordIdx == 0u) ? w0.x : ((wordIdx == 1u) ? w0.y : ((wordIdx == 2u) ? w0.z : w0.w));
#else
    if (wordIdx < 4u) {
        word = (wordIdx == 0u) ? w0.x : ((wordIdx == 1u) ? w0.y : ((wordIdx == 2u) ? w0.z : w0.w));
    } else {
        uint hi = wordIdx - 4u;
        word = (hi == 0u) ? w1.x : ((hi == 1u) ? w1.y : ((hi == 2u) ? w1.z : w1.w));
    }
#endif
    return e3m4ByteToFloat((word >> ((ch & 3u) * 8u)) & 0xFFu);
}

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {
    // 1. Cooperatively load fine-level halo tile into LDS (all 256 threads participate!)
    int gx0 = int(gid.x * 16u) - FILTER_HALO;
    int gy0 = int(gid.y * 16u) - FILTER_HALO;
    for (uint i = gidx; i < uint(FINE_COUNT); i += 256u) {
        uint ly = i / uint(FINE_DIM);
        uint lx = i - ly * uint(FINE_DIM);
        int sh = clamp(gy0 + int(ly), 0, int(fineH) - 1);
        int sw = clamp(gx0 + int(lx), 0, int(fineW) - 1);
        gsFine[i] = unpackHalf4(InFine[uint(sh) * fineW + uint(sw)]);
    }

    // 2. Cooperatively load 10x10 coarse tile into LDS (when hasCoarse != 0)
    int cx0 = int(gid.x * 8u) - 1;
    int cy0 = int(gid.y * 8u) - 1;
    if (hasCoarse != 0u && gidx < 100u) {
        uint cy = gidx / 10u;
        uint cx = gidx - cy * 10u;
        int sh = clamp(cy0 + int(cy), 0, int(coarseH) - 1);
        int sw = clamp(cx0 + int(cx), 0, int(coarseW) - 1);
        gsCoarse[gidx] = unpackHalf4(InCoarse[uint(sh) * coarseW + uint(sw)]);
    }
    GroupMemoryBarrierWithGroupSync();

    uint w = dtid.x;
    uint h = dtid.y;
    uint limitW = (isFinest != 0u) ? imgW : fineW;
    uint limitH = (isFinest != 0u) ? imgH : fineH;
    if (w >= limitW || h >= limitH) return;

    // Load E3M4 feature bytes via 1 (K=3: only ch 0..13 needed!) or 2 (K=5: ch 0..29) coalesced Load4 calls
    uint featBase = (h * fineW + w) * featCPadded;
    uint4 fw0 = uint4(0u, 0u, 0u, 0u);
    uint4 fw1 = uint4(0u, 0u, 0u, 0u);
#if OUTPUT_K == 3
    if (featCPadded >= 16u) {
        fw0 = InFeatures.Load4(featBase);
    } else if (featCPadded == 12u) {
        fw0.xyz = InFeatures.Load3(featBase);
    } else if (featCPadded == 8u) {
        fw0.xy = InFeatures.Load2(featBase);
    } else {
        fw0.x = InFeatures.Load(featBase);
    }
#else
    if (featCPadded >= 16u) {
        fw0 = InFeatures.Load4(featBase);
        if (featCPadded >= 32u) {
            fw1 = InFeatures.Load4(featBase + 16u);
        } else if (featCPadded == 28u) {
            fw1.xyz = InFeatures.Load3(featBase + 16u);
        } else if (featCPadded == 24u) {
            fw1.xy = InFeatures.Load2(featBase + 16u);
        } else if (featCPadded == 20u) {
            fw1.x = InFeatures.Load(featBase + 16u);
        }
    } else if (featCPadded == 12u) {
        fw0.xyz = InFeatures.Load3(featBase);
    } else if (featCPadded == 8u) {
        fw0.xy = InFeatures.Load2(featBase);
    } else {
        fw0.x = InFeatures.Load(featBase);
    }
#endif

    // 3. Unrolled KxK softmax kernel filter on fine pyramid level (in-place logits -> 0 scratch spill!)
    float logits[FILTER_N];
    float maxL = -1e30f;
    [unroll]
    for (uint n = 0u; n < uint(FILTER_N); ++n) {
        logits[n] = unpackByte(fw0, fw1, n);
        maxL = max(maxL, logits[n]);
    }
    float sumW = 0.0f;
    [unroll]
    for (uint n = 0u; n < uint(FILTER_N); ++n) {
        logits[n] = exp(logits[n] - maxL);
        sumW += logits[n];
    }
    float invSum = 1.0f / sumW;

    float4 outVal = float4(0, 0, 0, 0);
    [unroll]
    for (uint kh = 0u; kh < uint(OUTPUT_K); ++kh) {
        uint rowOff = (gtid.y + kh) * uint(FINE_DIM) + gtid.x;
        [unroll]
        for (uint kw = 0u; kw < uint(OUTPUT_K); ++kw) {
            outVal += gsFine[rowOff + kw] * (logits[kh * uint(OUTPUT_K) + kw] * invSum);
        }
    }

    // 4. Learned 2x2 softmax upsample from gsCoarse LDS + sigmoid blend
    if (hasCoarse != 0u) {
        float u0 = unpackByte(fw0, fw1, uint(FILTER_N) + 0u);
        float u1 = unpackByte(fw0, fw1, uint(FILTER_N) + 1u);
        float u2 = unpackByte(fw0, fw1, uint(FILTER_N) + 2u);
        float u3 = unpackByte(fw0, fw1, uint(FILTER_N) + 3u);
        float maxU = max(max(u0, u1), max(u2, u3));
        u0 = exp(u0 - maxU);
        u1 = exp(u1 - maxU);
        u2 = exp(u2 - maxU);
        u3 = exp(u3 - maxU);
        float invU = 1.0f / (u0 + u1 + u2 + u3);

        // Local coarse index inside 10x10 gsCoarse:
        // ((int(h) - 1) >> 1) - (int(gid.y * 8u) - 1) == ((int(gtid.y) + 1) >> 1)
        uint lcy = (gtid.y + 1u) >> 1; // 0..8
        uint lcx = (gtid.x + 1u) >> 1; // 0..8
        float4 upsampled =
            gsCoarse[(lcy + 0u) * 10u + (lcx + 0u)] * (u0 * invU) +
            gsCoarse[(lcy + 0u) * 10u + (lcx + 1u)] * (u1 * invU) +
            gsCoarse[(lcy + 1u) * 10u + (lcx + 0u)] * (u2 * invU) +
            gsCoarse[(lcy + 1u) * 10u + (lcx + 1u)] * (u3 * invU);

        float blendW = oidnSigmoid(unpackByte(fw0, fw1, uint(FILTER_N) + 4u));
        outVal = outVal + blendW * (upsampled - outVal);
    }

    // 5. Store
    if (isFinest != 0u) {
        if (demodulate != 0u) {
            float3 effAlb = unpackHalf4(InDemodAlbedo[h * imgW + w]).xyz;
            outVal.xyz = clamp(max(outVal.xyz, 0.0f) * effAlb, 0.0f, OIDN_HLF_MAX);
        }
        if (storeHistory != 0u) {
            OutHistory[h * imgW + w] = packHalf4(outVal);
        }
        uint base = (h * imgW + w) * imgC;
        OutImage[base + 0u] = roundToHalf(max(outVal.x, 0.0f));
        if (imgC > 1u) OutImage[base + 1u] = roundToHalf(max(outVal.y, 0.0f));
        if (imgC > 2u) OutImage[base + 2u] = roundToHalf(max(outVal.z, 0.0f));
        if (imgC > 3u) OutImage[base + 3u] = roundToHalf(max(outVal.w, 0.0f));
    } else {
        OutTensor[h * fineW + w] = packHalf4(outVal);
    }
}
