// OIDN 3 InputPyramid (SM 6.6)
// cs_level0: Builds level 0 (tileH x tileW) in FP16 precision (stored as float4 rounded to half).
//   Spatial:  sanitizes color [0, HLF_MAX] and replicates image borders into padding.
//   Temporal: 3x3 learned softmax resample of sanitized color + blend with warpedPrevOutput,
//             and updates historyHidden using shared history gate.
// cs_downsample: 2x2 average pool (FP32 sum * 0.25 -> FP16) for levels 1..4.
#include "common.hlsli"

cbuffer PyramidCB : register(b0) {
    uint imgW;        // logical output width
    uint imgH;        // logical output height
    uint srcW;        // input color width (== imgW for spatial)
    uint srcH;        // input color height
    uint tileW;       // padded level 0 width
    uint tileH;       // padded level 0 height
    uint imgC;        // 1..4
    uint temporal;    // 0 = spatial, 1 = temporal
    uint featCPadded; // dec0 feature stride in bytes (32 for temporal)
    uint dstW;        // for cs_downsample
    uint dstH;        // for cs_downsample
    float accumScale;
    float jitterX;
    float jitterY;
    float invScaleX;
    float invScaleY;
};

StructuredBuffer<float>  InColor       : register(t0);
ByteAddressBuffer        InDec0Feat    : register(t1); // [tileH][tileW][featCPadded] E3M4 bytes
StructuredBuffer<float4> InWarpedPrev  : register(t2); // [imgH][imgW]
StructuredBuffer<float4> InWarpedHid   : register(t3); // [imgH][imgW]
StructuredBuffer<float4> InFineLevel   : register(t4); // for cs_downsample

RWStructuredBuffer<float4> OutLevel      : register(u0);
RWStructuredBuffer<float4> OutHistHidden : register(u1);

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

float loadFeatE3M4(uint h, uint w, uint ch) {
    uint byteOff = (h * tileW + w) * featCPadded + ch;
    uint word = InDec0Feat.Load(byteOff & ~3u);
    uint b = (word >> ((byteOff & 3u) * 8u)) & 0xFFu;
    return e3m4ByteToFloat(b);
}

[numthreads(8, 8, 1)]
void cs_level0(uint3 dtid : SV_DispatchThreadID) {
    uint w = dtid.x;
    uint h = dtid.y;
    if (w >= tileW || h >= tileH) return;

    uint hClamp = min(h, imgH - 1u);
    uint wClamp = min(w, imgW - 1u);

    float4 outVal;
    if (temporal == 0u) {
        outVal = loadSanitizedColor(int(hClamp), int(wClamp));
    } else {
        // Temporal group B starts at channel 14 in dec0 features:
        //   14..17: hidden (4)
        //   18:     hiddenBlend (1)
        //   19:     histGate (1)
        //   20..28: resample (9)
        //   29:     histWeight (1)
        static const uint groupB = 14u;
        float histGate = oidnSigmoid(loadFeatE3M4(hClamp, wClamp, groupB + 5u));

        // Update recurrent hidden state for pixels inside logical image
        if (h < imgH && w < imgW) {
            float4 hNew;
            hNew.x = oidnSigmoid(loadFeatE3M4(h, w, groupB + 0u));
            hNew.y = oidnSigmoid(loadFeatE3M4(h, w, groupB + 1u));
            hNew.z = oidnSigmoid(loadFeatE3M4(h, w, groupB + 2u));
            hNew.w = oidnSigmoid(loadFeatE3M4(h, w, groupB + 3u));
            float hBlend = oidnSigmoid(loadFeatE3M4(h, w, groupB + 4u)) * histGate * accumScale;
            float4 hPrev = InWarpedHid[h * imgW + w];
            float4 hVal = hNew + hBlend * (hPrev - hNew);
            OutHistHidden[h * imgW + w] = float4(
                roundToHalf(hVal.x), roundToHalf(hVal.y), roundToHalf(hVal.z), roundToHalf(hVal.w));
        }

        // 3x3 learned softmax resample of sanitized color
        float logits[9];
        float maxL = -1e30f;
        [unroll]
        for (uint k = 0u; k < 9u; ++k) {
            logits[k] = loadFeatE3M4(hClamp, wClamp, groupB + 6u + k);
            maxL = max(maxL, logits[k]);
        }
        float weights[9];
        float sumW = 0.0f;
        [unroll]
        for (uint k = 0u; k < 9u; ++k) {
            weights[k] = exp(logits[k] - maxL);
            sumW += weights[k];
        }
        float invSum = 1.0f / sumW;

        int hSrc0 = int(floor((float(hClamp) + 0.5f) * invScaleY + jitterY));
        int wSrc0 = int(floor((float(wClamp) + 0.5f) * invScaleX + jitterX));

        float4 resampled = float4(0, 0, 0, 0);
        [unroll]
        for (int kh = 0; kh < 3; ++kh) {
            [unroll]
            for (int kw = 0; kw < 3; ++kw) {
                float4 tap = loadSanitizedColor(hSrc0 + kh - 1, wSrc0 + kw - 1);
                resampled += tap * (weights[uint(kh * 3 + kw)] * invSum);
            }
        }

        float histWeight = oidnSigmoid(loadFeatE3M4(hClamp, wClamp, groupB + 15u)) * histGate * accumScale;
        float4 prevOut = InWarpedPrev[hClamp * imgW + wClamp];
        outVal = resampled + histWeight * (prevOut - resampled);
    }

    OutLevel[h * tileW + w] = float4(
        roundToHalf(outVal.x), roundToHalf(outVal.y), roundToHalf(outVal.z), roundToHalf(outVal.w));
}

[numthreads(8, 8, 1)]
void cs_downsample(uint3 dtid : SV_DispatchThreadID) {
    uint w = dtid.x;
    uint h = dtid.y;
    if (w >= dstW || h >= dstH) return;

    uint fineW = dstW * 2u;
    float4 c00 = InFineLevel[(h * 2u + 0u) * fineW + (w * 2u + 0u)];
    float4 c01 = InFineLevel[(h * 2u + 0u) * fineW + (w * 2u + 1u)];
    float4 c10 = InFineLevel[(h * 2u + 1u) * fineW + (w * 2u + 0u)];
    float4 c11 = InFineLevel[(h * 2u + 1u) * fineW + (w * 2u + 1u)];
    float4 avg = (c00 + c01 + c10 + c11) * 0.25f;

    OutLevel[h * dstW + w] = float4(
        roundToHalf(avg.x), roundToHalf(avg.y), roundToHalf(avg.z), roundToHalf(avg.w));
}
