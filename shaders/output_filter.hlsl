// OIDN 3 Multi-Scale Kernel-Predicting OutputFilter (SM 6.6)
// Matches devices/sycl/sycl_output_filter.h and training/filtering.py:
//   filtered  = sum_{kh,kw} softmax(features[0..K*K-1]) * fine[clamp(h+kh-halo), clamp(w+kw-halo)]
//   upsampled = sum_{j,i}   softmax(features[K*K..K*K+3]) * coarse[clamp(floor((h-1)/2)+j), clamp(floor((w-1)/2)+i)]
//   out       = blend ? filtered + sigmoid(features[K*K+4]) * (upsampled - filtered) : filtered
// On Finest (L0): optionally stores unclamped FP16 into historyOutput, then clamps >= 0 and rounds to FP16.
#include "common.hlsli"

cbuffer OutputFilterCB : register(b0) {
    uint fineW;
    uint fineH;
    uint coarseW;
    uint coarseH;
    uint imgW;        // logical output width (for finest L0)
    uint imgH;        // logical output height (for finest L0)
    uint imgC;        // 1..4
    uint K;           // 3 or 5
    uint featCPadded; // stride of E3M4 features in bytes per pixel
    uint hasCoarse;   // 0 for L4 (coarsest), 1 for L3..L0
    uint isFinest;    // 1 for L0 (writes final output image)
    uint storeHistory;// 1 for temporal L0
};

StructuredBuffer<float4> InFine     : register(t0); // [fineH][fineW]
StructuredBuffer<float4> InCoarse   : register(t1); // [coarseH][coarseW]
ByteAddressBuffer        InFeatures : register(t2); // [fineH][fineW][featCPadded] E3M4 bytes

RWStructuredBuffer<float4> OutTensor  : register(u0); // [fineH][fineW] (not finest)
RWStructuredBuffer<float>  OutImage   : register(u1); // [imgH][imgW][imgC] (finest)
RWStructuredBuffer<float4> OutHistory : register(u2); // [imgH][imgW] (finest + storeHistory)

float loadFeatE3M4(uint h, uint w, uint ch) {
    uint byteOff = (h * fineW + w) * featCPadded + ch;
    uint word = InFeatures.Load(byteOff & ~3u);
    uint b = (word >> ((byteOff & 3u) * 8u)) & 0xFFu;
    return e3m4ByteToFloat(b);
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint w = dtid.x;
    uint h = dtid.y;
    uint limitW = (isFinest != 0u) ? imgW : fineW;
    uint limitH = (isFinest != 0u) ? imgH : fineH;
    if (w >= limitW || h >= limitH) return;

    uint N = K * K;
    int halo = int(K >> 1);

    // 1. KxK softmax kernel filter on fine pyramid level
    float logits[25];
    float maxL = -1e30f;
    for (uint n = 0u; n < N; ++n) {
        logits[n] = loadFeatE3M4(h, w, n);
        maxL = max(maxL, logits[n]);
    }
    float weights[25];
    float sumW = 0.0f;
    for (uint n = 0u; n < N; ++n) {
        weights[n] = exp(logits[n] - maxL);
        sumW += weights[n];
    }
    float invSum = 1.0f / sumW;

    float4 outVal = float4(0, 0, 0, 0);
    for (uint kh = 0u; kh < K; ++kh) {
        int sh = clamp(int(h) + int(kh) - halo, 0, int(fineH) - 1);
        for (uint kw = 0u; kw < K; ++kw) {
            int sw = clamp(int(w) + int(kw) - halo, 0, int(fineW) - 1);
            float4 tap = InFine[uint(sh) * fineW + uint(sw)];
            outVal += tap * (weights[kh * K + kw] * invSum);
        }
    }

    // 2. Learned 2x2 softmax upsample of coarse level + sigmoid blend
    if (hasCoarse != 0u) {
        float upLogits[4];
        float maxU = -1e30f;
        [unroll]
        for (uint u = 0u; u < 4u; ++u) {
            upLogits[u] = loadFeatE3M4(h, w, N + u);
            maxU = max(maxU, upLogits[u]);
        }
        float upW[4];
        float sumU = 0.0f;
        [unroll]
        for (uint u = 0u; u < 4u; ++u) {
            upW[u] = exp(upLogits[u] - maxU);
            sumU += upW[u];
        }
        float invU = 1.0f / sumU;

        // floor((h - 1) / 2) in signed arithmetic (note: -1 >> 1 == -1 in HLSL!)
        int ch0 = (int(h) - 1) >> 1;
        int cw0 = (int(w) - 1) >> 1;
        float4 upsampled = float4(0, 0, 0, 0);
        [unroll]
        for (int j = 0; j < 2; ++j) {
            int ch = clamp(ch0 + j, 0, int(coarseH) - 1);
            [unroll]
            for (int i = 0; i < 2; ++i) {
                int cw = clamp(cw0 + i, 0, int(coarseW) - 1);
                upsampled += InCoarse[uint(ch) * coarseW + uint(cw)] * (upW[uint(j * 2 + i)] * invU);
            }
        }

        float blendW = oidnSigmoid(loadFeatE3M4(h, w, N + 4u));
        outVal = outVal + blendW * (upsampled - outVal);
    }

    // 3. Store
    if (isFinest != 0u) {
        if (storeHistory != 0u) {
            OutHistory[h * imgW + w] = float4(
                roundToHalf(outVal.x), roundToHalf(outVal.y), roundToHalf(outVal.z), roundToHalf(outVal.w));
        }
        uint base = (h * imgW + w) * imgC;
        OutImage[base + 0u] = roundToHalf(max(outVal.x, 0.0f));
        if (imgC > 1u) OutImage[base + 1u] = roundToHalf(max(outVal.y, 0.0f));
        if (imgC > 2u) OutImage[base + 2u] = roundToHalf(max(outVal.z, 0.0f));
        if (imgC > 3u) OutImage[base + 3u] = roundToHalf(max(outVal.w, 0.0f));
    } else {
        OutTensor[h * fineW + w] = float4(
            roundToHalf(outVal.x), roundToHalf(outVal.y), roundToHalf(outVal.z), roundToHalf(outVal.w));
    }
}
