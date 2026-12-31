// OIDN 3 Spatial 3x3 Quantized Convolution Fallback (SM 6.6)
// Bit-exact match with conv3x3_linalg.hlsl.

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
ByteAddressBuffer       Weights  : register(t2); // [9][IC][OC] I8 RowMajor
StructuredBuffer<float> ScaleBuf : register(t3);
StructuredBuffer<float> BiasBuf  : register(t4);

RWByteAddressBuffer     OutDst   : register(u0); // [H][W][OC] U8 HWC

// One thread computes 4 output channels (1 uint32) for 1 pixel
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

    int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    for (uint tap = 0u; tap < 9u; ++tap) {
        int ih = oh + int(tap / 3u) - 1;
        int iw = ow + int(tap % 3u) - 1;
        if (ih < 0 || ih >= int(H) || iw < 0 || iw >= int(W)) continue;

        uint srcPixBase = (uint(ih) * W + uint(iw)) * IC;
        uint upPixBase  = (uint(ih >> 1) * upW + uint(iw >> 1)) * IC;
        uint wTapBase   = tap * IC * OC + ocBase;

        for (uint ic = 0u; ic < IC; ic += 4u) {
            uint s = InSrc.Load(srcPixBase + ic);
            if (hasUpSrc != 0u) {
                uint u = InUpSrc.Load(upPixBase + ic);
                uint b0 = min(255u, (s & 0xFFu) + (u & 0xFFu));
                uint b1 = min(255u, ((s >> 8) & 0xFFu) + ((u >> 8) & 0xFFu));
                uint b2 = min(255u, ((s >> 16) & 0xFFu) + ((u >> 16) & 0xFFu));
                uint b3 = min(255u, ((s >> 24) & 0xFFu) + ((u >> 24) & 0xFFu));
                s = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }

            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                int a = int((s >> (k * 8u)) & 0xFFu);
                uint wPacked = Weights.Load(wTapBase + (ic + k) * OC);
                int w0 = int(wPacked << 24) >> 24;
                int w1 = int(wPacked << 16) >> 24;
                int w2 = int(wPacked <<  8) >> 24;
                int w3 = int(wPacked)       >> 24;
                acc0 += a * w0;
                acc1 += a * w1;
                acc2 += a * w2;
                acc3 += a * w3;
            }
        }
    }

    uint q0 = uint(clamp(round(float(acc0) * ScaleBuf[ocBase + 0u] + BiasBuf[ocBase + 0u]), 0.0f, 255.0f));
    uint q1 = uint(clamp(round(float(acc1) * ScaleBuf[ocBase + 1u] + BiasBuf[ocBase + 1u]), 0.0f, 255.0f));
    uint q2 = uint(clamp(round(float(acc2) * ScaleBuf[ocBase + 2u] + BiasBuf[ocBase + 2u]), 0.0f, 255.0f));
    uint q3 = uint(clamp(round(float(acc3) * ScaleBuf[ocBase + 3u] + BiasBuf[ocBase + 3u]), 0.0f, 255.0f));

    OutDst.Store(pIdx * OC + ocBase, q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
}
