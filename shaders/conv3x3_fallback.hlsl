// OIDN 3 Spatial 3x3 Quantized Convolution Fallback (SM 6.6 + Hardware DP4A dot4add_i8packed)
// Bit-exact match with conv3x3_linalg.hlsl:
//   sum(u8 * i8) = sum((u8 - 128) * i8) + 128 * sum(i8)
// where u8 - 128 is (u ^ 0x80808080u) and 128 * sum(i8) is stored as int32 at end of Weights.

cbuffer Conv3x3CB : register(b0) {
    uint H;
    uint W;
    uint IC;
    uint OC;
    uint hasUpSrc;
    uint upH;
    uint upW;
    uint _pad0;
};

ByteAddressBuffer       InSrc    : register(t0); // [H][W][IC] U8 HWC
ByteAddressBuffer       InUpSrc  : register(t1); // [upH][upW][IC] U8 HWC
ByteAddressBuffer       Weights  : register(t2); // [9][OC][IC] I8 ColMajor + int32 offset[OC]
StructuredBuffer<float> ScaleBuf : register(t3);
StructuredBuffer<float> BiasBuf  : register(t4);

RWByteAddressBuffer     OutDst   : register(u0); // [H][W][OC] U8 HWC

uint satAddU8x4(uint s, uint u) {
    uint b0 = min(255u, (s & 0xFFu) + (u & 0xFFu));
    uint b1 = min(255u, ((s >> 8) & 0xFFu) + ((u >> 8) & 0xFFu));
    uint b2 = min(255u, ((s >> 16) & 0xFFu) + ((u >> 16) & 0xFFu));
    uint b3 = min(255u, ((s >> 24) & 0xFFu) + ((u >> 24) & 0xFFu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// One thread computes 4 output channels (1 uint32) for 1 pixel using DP4A (dot4add_i8packed)
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint totalPixels = H * W;
    uint oc4Count = OC >> 2;
    uint idx = dtid.x;
    uint pIdx = idx / oc4Count;
    uint oc4  = idx % oc4Count;
    if (pIdx >= totalPixels) return;

    int oh = int(pIdx / W);
    int ow = int(pIdx % W);
    uint ocBase = oc4 * 4u;

    uint offBase = 9u * OC * IC;
    uint4 initOff = Weights.Load4(offBase + ocBase * 4u);
    int acc0 = asint(initOff.x);
    int acc1 = asint(initOff.y);
    int acc2 = asint(initOff.z);
    int acc3 = asint(initOff.w);

    for (uint tap = 0u; tap < 9u; ++tap) {
        int ih = oh + int(tap / 3u) - 1;
        int iw = ow + int(tap % 3u) - 1;
        bool inBounds = (ih >= 0 && ih < int(H) && iw >= 0 && iw < int(W));

        uint srcPixBase = inBounds ? ((uint(ih) * W + uint(iw)) * IC) : 0u;
        uint upPixBase  = inBounds ? ((uint(ih >> 1) * upW + uint(iw >> 1)) * IC) : 0u;
        uint wTapBase   = (tap * OC + ocBase) * IC;

        for (uint ic = 0u; ic < IC; ic += 16u) {
            uint4 s4 = uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (inBounds) {
                uint4 raw = InSrc.Load4(srcPixBase + ic);
                if (hasUpSrc != 0u) {
                    uint4 u4 = InUpSrc.Load4(upPixBase + ic);
                    raw.x = satAddU8x4(raw.x, u4.x);
                    raw.y = satAddU8x4(raw.y, u4.y);
                    raw.z = satAddU8x4(raw.z, u4.z);
                    raw.w = satAddU8x4(raw.w, u4.w);
                }
                s4 = raw ^ 0x80808080u;
            }

            uint4 w0 = Weights.Load4(wTapBase + 0u * IC + ic);
            acc0 = dot4add_i8packed(s4.x, w0.x, acc0);
            acc0 = dot4add_i8packed(s4.y, w0.y, acc0);
            acc0 = dot4add_i8packed(s4.z, w0.z, acc0);
            acc0 = dot4add_i8packed(s4.w, w0.w, acc0);

            uint4 w1 = Weights.Load4(wTapBase + 1u * IC + ic);
            acc1 = dot4add_i8packed(s4.x, w1.x, acc1);
            acc1 = dot4add_i8packed(s4.y, w1.y, acc1);
            acc1 = dot4add_i8packed(s4.z, w1.z, acc1);
            acc1 = dot4add_i8packed(s4.w, w1.w, acc1);

            uint4 w2 = Weights.Load4(wTapBase + 2u * IC + ic);
            acc2 = dot4add_i8packed(s4.x, w2.x, acc2);
            acc2 = dot4add_i8packed(s4.y, w2.y, acc2);
            acc2 = dot4add_i8packed(s4.z, w2.z, acc2);
            acc2 = dot4add_i8packed(s4.w, w2.w, acc2);

            uint4 w3 = Weights.Load4(wTapBase + 3u * IC + ic);
            acc3 = dot4add_i8packed(s4.x, w3.x, acc3);
            acc3 = dot4add_i8packed(s4.y, w3.y, acc3);
            acc3 = dot4add_i8packed(s4.z, w3.z, acc3);
            acc3 = dot4add_i8packed(s4.w, w3.w, acc3);
        }
    }

    uint q0 = uint(clamp(round(float(acc0) * ScaleBuf[ocBase + 0u] + BiasBuf[ocBase + 0u]), 0.0f, 255.0f));
    uint q1 = uint(clamp(round(float(acc1) * ScaleBuf[ocBase + 1u] + BiasBuf[ocBase + 1u]), 0.0f, 255.0f));
    uint q2 = uint(clamp(round(float(acc2) * ScaleBuf[ocBase + 2u] + BiasBuf[ocBase + 2u]), 0.0f, 255.0f));
    uint q3 = uint(clamp(round(float(acc3) * ScaleBuf[ocBase + 3u] + BiasBuf[ocBase + 3u]), 0.0f, 255.0f));

    OutDst.Store(pIdx * OC + ocBase, q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
}
