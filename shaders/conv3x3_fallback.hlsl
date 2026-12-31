// OIDN 3 Spatial 3x3 Quantized Convolution Fallback (SM 6.6 + Hardware DP4A dot4add_i8packed)
// Optimized with LDS 8x16 (+1 halo -> 10x18) input tile, LDS weight tile, 2x16 register blocking,
// and 3D dispatch (zero integer division in hot path).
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

// LDS tile: 10x18 halo pixels x 32 bytes (8 uints + 1 uint bank-conflict pad) = 6,480 B
// Weight tile: 32 OC x 32 bytes (8 uints + 1 uint pad) = 1,152 B
groupshared uint gsIn[180 * 9];
groupshared uint gsW[32 * 9];

uint satAddU8x4(uint s, uint u) {
    uint b0 = min(255u, (s & 0xFFu) + (u & 0xFFu));
    uint b1 = min(255u, ((s >> 8) & 0xFFu) + ((u >> 8) & 0xFFu));
    uint b2 = min(255u, ((s >> 16) & 0xFFu) + ((u >> 16) & 0xFFu));
    uint b3 = min(255u, ((s >> 24) & 0xFFu) + ((u >> 24) & 0xFFu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Dispatch: (ceilDiv(W, 16), ceilDiv(H, 8), ceilDiv(OC, 32))
// 128 threads = 64 pixel-pairs (8x8 pairs -> 8x16 px) x 2 OC-groups (16 OC each -> 32 OC)
[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    uint x0 = gid.x * 16u;
    uint y0 = gid.y * 8u;
    uint ocTileBase = gid.z * 32u;

    uint pairIdx = gidx & 63u;
    uint ocGroup = gidx >> 6; // 0 or 1

    uint localY  = pairIdx >> 3;       // 0..7
    uint localX0 = (pairIdx & 7u) * 2u; // 0, 2, ..., 14

    uint p0Halo = (localY + 1u) * 18u + (localX0 + 1u);
    uint p1Halo = p0Halo + 1u;
    uint ocBase = ocTileBase + ocGroup * 16u;

    uint offBase = 9u * OC * IC;
    int acc0[16];
    int acc1[16];
    [unroll]
    for (uint d = 0u; d < 4u; ++d) {
        uint oc = ocBase + d * 4u;
        uint4 initOff = (oc < OC) ? Weights.Load4(offBase + oc * 4u) : uint4(0u, 0u, 0u, 0u);
        acc0[d * 4u + 0u] = asint(initOff.x);
        acc0[d * 4u + 1u] = asint(initOff.y);
        acc0[d * 4u + 2u] = asint(initOff.z);
        acc0[d * 4u + 3u] = asint(initOff.w);
        acc1[d * 4u + 0u] = asint(initOff.x);
        acc1[d * 4u + 1u] = asint(initOff.y);
        acc1[d * 4u + 2u] = asint(initOff.z);
        acc1[d * 4u + 3u] = asint(initOff.w);
    }

    for (uint icBase = 0u; icBase < IC; icBase += 32u) {
        // Cooperatively load 180 halo pixels x 2 uint4s (360 uint4s) into gsIn
        for (uint elem = gidx; elem < 360u; elem += 128u) {
            uint pix   = elem >> 1;
            uint halfK = elem & 1u;
            uint ic    = icBase + halfK * 16u;

            uint4 s4 = uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            if (ic < IC) {
                uint hy = pix / 18u;
                uint hx = pix % 18u;
                int  ih = int(y0 + hy) - 1;
                int  iw = int(x0 + hx) - 1;
                if (ih >= 0 && ih < int(H) && iw >= 0 && iw < int(W)) {
                    uint srcPixBase = (uint(ih) * W + uint(iw)) * IC;
                    uint4 raw = InSrc.Load4(srcPixBase + ic);
                    if (hasUpSrc != 0u) {
                        uint upPixBase = (uint(ih >> 1) * upW + uint(iw >> 1)) * IC;
                        uint4 u4 = InUpSrc.Load4(upPixBase + ic);
                        raw.x = satAddU8x4(raw.x, u4.x);
                        raw.y = satAddU8x4(raw.y, u4.y);
                        raw.z = satAddU8x4(raw.z, u4.z);
                        raw.w = satAddU8x4(raw.w, u4.w);
                    }
                    s4 = raw ^ 0x80808080u;
                }
            }
            uint ldsIdx = pix * 9u + halfK * 4u;
            gsIn[ldsIdx + 0u] = s4.x;
            gsIn[ldsIdx + 1u] = s4.y;
            gsIn[ldsIdx + 2u] = s4.z;
            gsIn[ldsIdx + 3u] = s4.w;
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint tap = 0u; tap < 9u; ++tap) {
            // Cooperatively load 32 OC x 2 uint4s (64 uint4s) of Weights into gsW
            if (gidx < 64u) {
                uint ocLocal = gidx >> 1;
                uint halfK   = gidx & 1u;
                uint ocGlob  = ocTileBase + ocLocal;
                uint ic      = icBase + halfK * 16u;
                uint4 w4 = (ocGlob < OC && ic < IC)
                    ? Weights.Load4((tap * OC + ocGlob) * IC + ic)
                    : uint4(0u, 0u, 0u, 0u);
                uint wLds = ocLocal * 9u + halfK * 4u;
                gsW[wLds + 0u] = w4.x;
                gsW[wLds + 1u] = w4.y;
                gsW[wLds + 2u] = w4.z;
                gsW[wLds + 3u] = w4.w;
            }
            GroupMemoryBarrierWithGroupSync();

            int dy = int(tap / 3u) - 1;
            int dx = int(tap % 3u) - 1;
            int tapOff = dy * 18 + dx;
            uint in0 = uint(int(p0Halo) + tapOff) * 9u;
            uint in1 = uint(int(p1Halo) + tapOff) * 9u;

            [unroll]
            for (uint halfK = 0u; halfK < 2u; ++halfK) {
                if (icBase + halfK * 16u >= IC) break;
                uint kOff = halfK * 4u;
                uint4 s0 = uint4(gsIn[in0 + kOff + 0u], gsIn[in0 + kOff + 1u],
                                 gsIn[in0 + kOff + 2u], gsIn[in0 + kOff + 3u]);
                uint4 s1 = uint4(gsIn[in1 + kOff + 0u], gsIn[in1 + kOff + 1u],
                                 gsIn[in1 + kOff + 2u], gsIn[in1 + kOff + 3u]);

                [unroll]
                for (uint oc = 0u; oc < 16u; ++oc) {
                    uint wLds = (ocGroup * 16u + oc) * 9u + kOff;
                    uint4 w4 = uint4(gsW[wLds + 0u], gsW[wLds + 1u],
                                     gsW[wLds + 2u], gsW[wLds + 3u]);

                    int a0 = acc0[oc];
                    a0 = dot4add_i8packed(s0.x, w4.x, a0);
                    a0 = dot4add_i8packed(s0.y, w4.y, a0);
                    a0 = dot4add_i8packed(s0.z, w4.z, a0);
                    a0 = dot4add_i8packed(s0.w, w4.w, a0);
                    acc0[oc] = a0;

                    int a1 = acc1[oc];
                    a1 = dot4add_i8packed(s1.x, w4.x, a1);
                    a1 = dot4add_i8packed(s1.y, w4.y, a1);
                    a1 = dot4add_i8packed(s1.z, w4.z, a1);
                    a1 = dot4add_i8packed(s1.w, w4.w, a1);
                    acc1[oc] = a1;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    uint gy = y0 + localY;
    if (gy >= H) return;
    uint gx0 = x0 + localX0;
    uint gx1 = gx0 + 1u;

    float sc[16];
    float bi[16];
    [unroll]
    for (uint oc = 0u; oc < 16u; ++oc) {
        uint ocG = ocBase + oc;
        sc[oc] = (ocG < OC) ? ScaleBuf[ocG] : 0.0f;
        bi[oc] = (ocG < OC) ? BiasBuf[ocG]  : 0.0f;
    }

    if (gx0 < W && ocBase < OC) {
        uint4 out4 = uint4(0u, 0u, 0u, 0u);
        [unroll]
        for (uint g = 0u; g < 4u; ++g) {
            uint q0 = uint(clamp(round(float(acc0[g * 4u + 0u]) * sc[g * 4u + 0u] + bi[g * 4u + 0u]), 0.0f, 255.0f));
            uint q1 = uint(clamp(round(float(acc0[g * 4u + 1u]) * sc[g * 4u + 1u] + bi[g * 4u + 1u]), 0.0f, 255.0f));
            uint q2 = uint(clamp(round(float(acc0[g * 4u + 2u]) * sc[g * 4u + 2u] + bi[g * 4u + 2u]), 0.0f, 255.0f));
            uint q3 = uint(clamp(round(float(acc0[g * 4u + 3u]) * sc[g * 4u + 3u] + bi[g * 4u + 3u]), 0.0f, 255.0f));
            uint packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (g == 0u) out4.x = packed;
            else if (g == 1u) out4.y = packed;
            else if (g == 2u) out4.z = packed;
            else out4.w = packed;
        }
        uint dstOff = (gy * W + gx0) * OC + ocBase;
        if (ocBase + 16u <= OC) {
            OutDst.Store4(dstOff, out4);
        } else {
            for (uint g2 = 0u; g2 < 4u; ++g2) {
                if (ocBase + g2 * 4u < OC) {
                    uint val = (g2 == 0u) ? out4.x : ((g2 == 1u) ? out4.y : ((g2 == 2u) ? out4.z : out4.w));
                    OutDst.Store(dstOff + g2 * 4u, val);
                }
            }
        }
    }

    if (gx1 < W && ocBase < OC) {
        uint4 out4 = uint4(0u, 0u, 0u, 0u);
        [unroll]
        for (uint g = 0u; g < 4u; ++g) {
            uint q0 = uint(clamp(round(float(acc1[g * 4u + 0u]) * sc[g * 4u + 0u] + bi[g * 4u + 0u]), 0.0f, 255.0f));
            uint q1 = uint(clamp(round(float(acc1[g * 4u + 1u]) * sc[g * 4u + 1u] + bi[g * 4u + 1u]), 0.0f, 255.0f));
            uint q2 = uint(clamp(round(float(acc1[g * 4u + 2u]) * sc[g * 4u + 2u] + bi[g * 4u + 2u]), 0.0f, 255.0f));
            uint q3 = uint(clamp(round(float(acc1[g * 4u + 3u]) * sc[g * 4u + 3u] + bi[g * 4u + 3u]), 0.0f, 255.0f));
            uint packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (g == 0u) out4.x = packed;
            else if (g == 1u) out4.y = packed;
            else if (g == 2u) out4.z = packed;
            else out4.w = packed;
        }
        uint dstOff = (gy * W + gx1) * OC + ocBase;
        if (ocBase + 16u <= OC) {
            OutDst.Store4(dstOff, out4);
        } else {
            for (uint g2 = 0u; g2 < 4u; ++g2) {
                if (ocBase + g2 * 4u < OC) {
                    uint val = (g2 == 0u) ? out4.x : ((g2 == 1u) ? out4.y : ((g2 == 2u) ? out4.z : out4.w));
                    OutDst.Store(dstOff + g2 * 4u, val);
                }
            }
        }
    }
}
