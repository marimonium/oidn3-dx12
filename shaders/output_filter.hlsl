// OIDN 3 Multi-Scale Kernel-Predicting OutputFilter (SM 6.6)
// Optimized with 12x12 LDS halo tile for InFine (11x fewer global color reads)
// and single-pass dword feature loading (up to 4x fewer feature buffer loads).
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
    uint featCPadded; // stride of E3M4 features in bytes per pixel (multiple of 4, <= 32)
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

// 8x8 output tile + halo 2 on each side = 12x12 = 144 float4s (2,304 bytes LDS)
groupshared float4 gsFine[12 * 12];

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {
    // Cooperatively load 12x12 fine-level halo tile into LDS (all 64 threads participate before any return!)
    int gx0 = int(gid.x * 8u) - 2;
    int gy0 = int(gid.y * 8u) - 2;
    for (uint i = gidx; i < 144u; i += 64u) {
        uint ly = i / 12u;
        uint lx = i - ly * 12u;
        int sh = clamp(gy0 + int(ly), 0, int(fineH) - 1);
        int sw = clamp(gx0 + int(lx), 0, int(fineW) - 1);
        gsFine[i] = InFine[uint(sh) * fineW + uint(sw)];
    }
    GroupMemoryBarrierWithGroupSync();

    uint w = dtid.x;
    uint h = dtid.y;
    uint limitW = (isFinest != 0u) ? imgW : fineW;
    uint limitH = (isFinest != 0u) ? imgH : fineH;
    if (w >= limitW || h >= limitH) return;

    // Load all E3M4 feature words for this pixel once into registers (<= 8 dwords)
    uint featBase = (h * fineW + w) * featCPadded;
    uint numWords = featCPadded >> 2;
    uint fw[8];
    [unroll]
    for (uint wi = 0u; wi < 8u; ++wi) {
        fw[wi] = (wi < numWords) ? InFeatures.Load(featBase + wi * 4u) : 0u;
    }

    uint N = K * K;
    uint halo = K >> 1;

    // 1. KxK softmax kernel filter on fine pyramid level (reads 100% from gsFine LDS!)
    float logits[25];
    float maxL = -1e30f;
    for (uint n = 0u; n < N; ++n) {
        uint b = (fw[n >> 2] >> ((n & 3u) * 8u)) & 0xFFu;
        logits[n] = e3m4ByteToFloat(b);
        maxL = max(maxL, logits[n]);
    }
    float weights[25];
    float sumW = 0.0f;
    for (uint n = 0u; n < N; ++n) {
        weights[n] = exp(logits[n] - maxL);
        sumW += weights[n];
    }
    float invSum = 1.0f / sumW;

    uint lyBase = gtid.y + 2u - halo;
    uint lxBase = gtid.x + 2u - halo;
    float4 outVal = float4(0, 0, 0, 0);
    for (uint kh = 0u; kh < K; ++kh) {
        uint rowOff = (lyBase + kh) * 12u + lxBase;
        for (uint kw = 0u; kw < K; ++kw) {
            float4 tap = gsFine[rowOff + kw];
            outVal += tap * (weights[kh * K + kw] * invSum);
        }
    }

    // 2. Learned 2x2 softmax upsample of coarse level + sigmoid blend
    if (hasCoarse != 0u) {
        float upLogits[4];
        float maxU = -1e30f;
        [unroll]
        for (uint u = 0u; u < 4u; ++u) {
            uint ch = N + u;
            uint b = (fw[ch >> 2] >> ((ch & 3u) * 8u)) & 0xFFu;
            upLogits[u] = e3m4ByteToFloat(b);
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

        uint bCh = N + 4u;
        uint bByte = (fw[bCh >> 2] >> ((bCh & 3u) * 8u)) & 0xFFu;
        float blendW = oidnSigmoid(e3m4ByteToFloat(bByte));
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
