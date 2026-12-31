// OIDN 3 Pointwise 1x1 Quantized Convolution + MaxPool2x2 Fallback (SM 6.6 + Hardware DP4A)
// Bit-exact match with conv1x1_linalg.hlsl using dot4add_i8packed:
//   sum(u8 * i8) = sum((u8 - 128) * i8) + 128 * sum(i8)
#include "common.hlsli"

cbuffer Conv1x1CB : register(b0) {
    uint H;
    uint W;
    uint IC;
    uint OC;
    uint OCPadded;
    uint mode;
    uint featCPadded;
    float resScale;
};

ByteAddressBuffer       InSrc    : register(t0);
ByteAddressBuffer       InRes    : register(t1);
ByteAddressBuffer       Weights  : register(t2); // [OCPadded][IC] I8 ColMajor + int32 offset[OCPadded]
StructuredBuffer<float> ScaleBuf : register(t3);
StructuredBuffer<float> BiasBuf  : register(t4);

RWByteAddressBuffer     OutDst   : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint totalPixels = H * W;
    uint offBase = OCPadded * IC;

    if (mode != 2u) {
        uint oc4Count = OC >> 2;
        uint idx = dtid.x;
        uint pIdx = idx / oc4Count;
        uint oc4  = idx % oc4Count;
        if (pIdx >= totalPixels) return;

        uint ocBase = oc4 * 4u;
        uint srcBase = pIdx * IC;
        uint4 initOff = Weights.Load4(offBase + ocBase * 4u);
        int acc0 = asint(initOff.x);
        int acc1 = asint(initOff.y);
        int acc2 = asint(initOff.z);
        int acc3 = asint(initOff.w);

        uint wBase = ocBase * IC;
        for (uint ic = 0u; ic < IC; ic += 16u) {
            uint4 s4 = InSrc.Load4(srcBase + ic) ^ 0x80808080u;

            uint4 w0 = Weights.Load4(wBase + 0u * IC + ic);
            acc0 = dot4add_i8packed(s4.x, w0.x, acc0);
            acc0 = dot4add_i8packed(s4.y, w0.y, acc0);
            acc0 = dot4add_i8packed(s4.z, w0.z, acc0);
            acc0 = dot4add_i8packed(s4.w, w0.w, acc0);

            uint4 w1 = Weights.Load4(wBase + 1u * IC + ic);
            acc1 = dot4add_i8packed(s4.x, w1.x, acc1);
            acc1 = dot4add_i8packed(s4.y, w1.y, acc1);
            acc1 = dot4add_i8packed(s4.z, w1.z, acc1);
            acc1 = dot4add_i8packed(s4.w, w1.w, acc1);

            uint4 w2 = Weights.Load4(wBase + 2u * IC + ic);
            acc2 = dot4add_i8packed(s4.x, w2.x, acc2);
            acc2 = dot4add_i8packed(s4.y, w2.y, acc2);
            acc2 = dot4add_i8packed(s4.z, w2.z, acc2);
            acc2 = dot4add_i8packed(s4.w, w2.w, acc2);

            uint4 w3 = Weights.Load4(wBase + 3u * IC + ic);
            acc3 = dot4add_i8packed(s4.x, w3.x, acc3);
            acc3 = dot4add_i8packed(s4.y, w3.y, acc3);
            acc3 = dot4add_i8packed(s4.z, w3.z, acc3);
            acc3 = dot4add_i8packed(s4.w, w3.w, acc3);
        }

        uint resWord = (mode == 1u) ? InRes.Load(pIdx * OC + ocBase) : 0u;
        float v0 = float(acc0) * ScaleBuf[ocBase + 0u] + BiasBuf[ocBase + 0u];
        float v1 = float(acc1) * ScaleBuf[ocBase + 1u] + BiasBuf[ocBase + 1u];
        float v2 = float(acc2) * ScaleBuf[ocBase + 2u] + BiasBuf[ocBase + 2u];
        float v3 = float(acc3) * ScaleBuf[ocBase + 3u] + BiasBuf[ocBase + 3u];
        if (mode == 1u) {
            v0 += float((resWord >>  0u) & 0xFFu) * resScale;
            v1 += float((resWord >>  8u) & 0xFFu) * resScale;
            v2 += float((resWord >> 16u) & 0xFFu) * resScale;
            v3 += float((resWord >> 24u) & 0xFFu) * resScale;
        }
        uint q0 = uint(clamp(round(v0), 0.0f, 255.0f));
        uint q1 = uint(clamp(round(v1), 0.0f, 255.0f));
        uint q2 = uint(clamp(round(v2), 0.0f, 255.0f));
        uint q3 = uint(clamp(round(v3), 0.0f, 255.0f));
        OutDst.Store(pIdx * OC + ocBase, q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    } else {
        // Mode 2: fe_conv -> E3M4 + 2x2 pixel_shuffle
        // Each thread handles 1 pixel x 4 feature channels (16 raw channels)
        uint fc4Count = featCPadded >> 2;
        uint idx = dtid.x;
        uint pIdx = idx / fc4Count;
        uint fc4  = idx % fc4Count;
        if (pIdx >= totalPixels) return;

        uint c0 = fc4 * 4u;
        uint rawBase = c0 * 4u;
        uint srcBase = pIdx * IC;
        uint h = pIdx / W;
        uint w = pIdx % W;
        uint outW = W * 2u;

        int acc[16];
        [unroll]
        for (uint d = 0u; d < 4u; ++d) {
            uint4 initOff = Weights.Load4(offBase + (rawBase + d * 4u) * 4u);
            acc[d * 4u + 0u] = asint(initOff.x);
            acc[d * 4u + 1u] = asint(initOff.y);
            acc[d * 4u + 2u] = asint(initOff.z);
            acc[d * 4u + 3u] = asint(initOff.w);
        }

        uint wBase = rawBase * IC;
        for (uint ic = 0u; ic < IC; ic += 16u) {
            uint4 s4 = InSrc.Load4(srcBase + ic) ^ 0x80808080u;
            [unroll]
            for (uint j = 0u; j < 16u; ++j) {
                uint4 w4 = Weights.Load4(wBase + j * IC + ic);
                int a = acc[j];
                a = dot4add_i8packed(s4.x, w4.x, a);
                a = dot4add_i8packed(s4.y, w4.y, a);
                a = dot4add_i8packed(s4.z, w4.z, a);
                a = dot4add_i8packed(s4.w, w4.w, a);
                acc[j] = a;
            }
        }

        [unroll]
        for (uint g = 0u; g < 4u; ++g) {
            uint oh = h * 2u + (g >> 1);
            uint ow = w * 2u + (g & 1u);
            uint packed = 0u;
            [unroll]
            for (uint fc = 0u; fc < 4u; ++fc) {
                uint rawLocal = fc * 4u + g;
                uint rawGlobal = rawBase + rawLocal;
                uint e3m4 = 0u;
                if (rawGlobal < OC) {
                    float v = float(acc[rawLocal]) * ScaleBuf[rawGlobal] + BiasBuf[rawGlobal];
                    e3m4 = floatToE3M4Byte(v);
                }
                packed |= (e3m4 << (fc * 8u));
            }
            OutDst.Store((oh * outW + ow) * featCPadded + c0, packed);
        }
    }
}

// 2x2 MaxPool for U8 HWC tensors: [H][W][OC] -> [H/2][W/2][OC]
[numthreads(64, 1, 1)]
void cs_maxpool2x2(uint3 dtid : SV_DispatchThreadID) {
    uint outH = H >> 1;
    uint outW = W >> 1;
    uint oc4Count = OC >> 2;
    uint totalOut = outH * outW * oc4Count;
    uint idx = dtid.x;
    if (idx >= totalOut) return;

    uint pOut = idx / oc4Count;
    uint oc4  = idx % oc4Count;
    uint oh = pOut / outW;
    uint ow = pOut % outW;
    uint cByte = oc4 * 4u;

    uint v00 = InSrc.Load(((oh * 2u + 0u) * W + (ow * 2u + 0u)) * OC + cByte);
    uint v01 = InSrc.Load(((oh * 2u + 0u) * W + (ow * 2u + 1u)) * OC + cByte);
    uint v10 = InSrc.Load(((oh * 2u + 1u) * W + (ow * 2u + 0u)) * OC + cByte);
    uint v11 = InSrc.Load(((oh * 2u + 1u) * W + (ow * 2u + 1u)) * OC + cByte);

    uint packed = 0u;
    [unroll]
    for (uint b = 0u; b < 4u; ++b) {
        uint s = b * 8u;
        uint m0 = max((v00 >> s) & 0xFFu, (v01 >> s) & 0xFFu);
        uint m1 = max((v10 >> s) & 0xFFu, (v11 >> s) & 0xFFu);
        packed |= (max(m0, m1) << s);
    }
    OutDst.Store(pOut * OC + cByte, packed);
}
