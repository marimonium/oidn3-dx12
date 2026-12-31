// OIDN 3 Pointwise 1x1 Quantized Convolution + MaxPool2x2 Fallback (SM 6.6 + Hardware DP4A)
// Optimized with LDS 128-pixel x 32-OC tiled GEMM, 2-pixel x 16-OC register blocking,
// and 2D dispatch (zero integer division in main GEMM loop).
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

// LDS: 128 pixels x 32 bytes (+4B pad) = 4,608 B; 32 OC x 32 bytes (+4B pad) = 1,152 B
groupshared uint gsIn[128 * 9];
groupshared uint gsW[32 * 9];

// Dispatch:
//   mode != 2 : (ceilDiv(H * W, 128), ceilDiv(OC, 32), 1)
//   mode == 2 : (ceilDiv(H * W, 128), ceilDiv(featCPadded, 8), 1)
// 128 threads = 64 pixel-pairs (128 px) x 2 OC-groups (16 OC each -> 32 OC)
[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    uint totalPixels = H * W;
    uint pixTileBase = gid.x * 128u;
    uint ocTileBase  = gid.y * 32u;

    uint pairIdx = gidx & 63u;
    uint ocGroup = gidx >> 6; // 0 or 1

    uint p0Local = pairIdx * 2u;
    uint p1Local = p0Local + 1u;
    uint p0Glob  = pixTileBase + p0Local;
    uint p1Glob  = pixTileBase + p1Local;
    uint ocBase  = ocTileBase + ocGroup * 16u;

    uint offBase = OCPadded * IC;
    int acc0[16];
    int acc1[16];
    [unroll]
    for (uint d = 0u; d < 4u; ++d) {
        uint oc = ocBase + d * 4u;
        uint4 initOff = (oc < OCPadded) ? Weights.Load4(offBase + oc * 4u) : uint4(0u, 0u, 0u, 0u);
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
        // Cooperatively load 128 pixels x 2 uint4s (256 uint4s -> 2 per thread) into gsIn
        [unroll]
        for (uint step = 0u; step < 2u; ++step) {
            uint elem  = step * 128u + gidx;
            uint pix   = elem >> 1;
            uint halfK = elem & 1u;
            uint pGlob = pixTileBase + pix;
            uint ic    = icBase + halfK * 16u;
            uint4 s4 = (pGlob < totalPixels && ic < IC)
                ? (InSrc.Load4(pGlob * IC + ic) ^ 0x80808080u)
                : uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
            uint ldsIdx = pix * 9u + halfK * 4u;
            gsIn[ldsIdx + 0u] = s4.x;
            gsIn[ldsIdx + 1u] = s4.y;
            gsIn[ldsIdx + 2u] = s4.z;
            gsIn[ldsIdx + 3u] = s4.w;
        }

        // Cooperatively load 32 OC x 2 uint4s (64 uint4s) of Weights into gsW
        if (gidx < 64u) {
            uint ocLocal = gidx >> 1;
            uint halfK   = gidx & 1u;
            uint ocGlob  = ocTileBase + ocLocal;
            uint ic      = icBase + halfK * 16u;
            uint4 w4 = (ocGlob < OCPadded && ic < IC)
                ? Weights.Load4(ocGlob * IC + ic)
                : uint4(0u, 0u, 0u, 0u);
            uint wLds = ocLocal * 9u + halfK * 4u;
            gsW[wLds + 0u] = w4.x;
            gsW[wLds + 1u] = w4.y;
            gsW[wLds + 2u] = w4.z;
            gsW[wLds + 3u] = w4.w;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint halfK = 0u; halfK < 2u; ++halfK) {
            if (icBase + halfK * 16u >= IC) break;
            uint kOff = halfK * 4u;
            uint in0 = p0Local * 9u + kOff;
            uint in1 = p1Local * 9u + kOff;
            uint4 s0 = uint4(gsIn[in0 + 0u], gsIn[in0 + 1u], gsIn[in0 + 2u], gsIn[in0 + 3u]);
            uint4 s1 = uint4(gsIn[in1 + 0u], gsIn[in1 + 1u], gsIn[in1 + 2u], gsIn[in1 + 3u]);

            [unroll]
            for (uint oc = 0u; oc < 16u; ++oc) {
                uint wLds = (ocGroup * 16u + oc) * 9u + kOff;
                uint4 w4 = uint4(gsW[wLds + 0u], gsW[wLds + 1u], gsW[wLds + 2u], gsW[wLds + 3u]);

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

    if (mode != 2u) {
        if (ocBase >= OC) return;
        float sc[16];
        float bi[16];
        [unroll]
        for (uint oc = 0u; oc < 16u; ++oc) {
            uint ocG = ocBase + oc;
            sc[oc] = (ocG < OC) ? ScaleBuf[ocG] : 0.0f;
            bi[oc] = (ocG < OC) ? BiasBuf[ocG]  : 0.0f;
        }

        if (p0Glob < totalPixels) {
            uint4 res4 = (mode == 1u) ? InRes.Load4(p0Glob * OC + ocBase) : uint4(0u, 0u, 0u, 0u);
            uint4 out4 = uint4(0u, 0u, 0u, 0u);
            [unroll]
            for (uint g = 0u; g < 4u; ++g) {
                uint resWord = (g == 0u) ? res4.x : ((g == 1u) ? res4.y : ((g == 2u) ? res4.z : res4.w));
                float v0 = float(acc0[g * 4u + 0u]) * sc[g * 4u + 0u] + bi[g * 4u + 0u];
                float v1 = float(acc0[g * 4u + 1u]) * sc[g * 4u + 1u] + bi[g * 4u + 1u];
                float v2 = float(acc0[g * 4u + 2u]) * sc[g * 4u + 2u] + bi[g * 4u + 2u];
                float v3 = float(acc0[g * 4u + 3u]) * sc[g * 4u + 3u] + bi[g * 4u + 3u];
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
                uint packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if (g == 0u) out4.x = packed;
                else if (g == 1u) out4.y = packed;
                else if (g == 2u) out4.z = packed;
                else out4.w = packed;
            }
            uint dstOff = p0Glob * OC + ocBase;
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

        if (p1Glob < totalPixels) {
            uint4 res4 = (mode == 1u) ? InRes.Load4(p1Glob * OC + ocBase) : uint4(0u, 0u, 0u, 0u);
            uint4 out4 = uint4(0u, 0u, 0u, 0u);
            [unroll]
            for (uint g = 0u; g < 4u; ++g) {
                uint resWord = (g == 0u) ? res4.x : ((g == 1u) ? res4.y : ((g == 2u) ? res4.z : res4.w));
                float v0 = float(acc1[g * 4u + 0u]) * sc[g * 4u + 0u] + bi[g * 4u + 0u];
                float v1 = float(acc1[g * 4u + 1u]) * sc[g * 4u + 1u] + bi[g * 4u + 1u];
                float v2 = float(acc1[g * 4u + 2u]) * sc[g * 4u + 2u] + bi[g * 4u + 2u];
                float v3 = float(acc1[g * 4u + 3u]) * sc[g * 4u + 3u] + bi[g * 4u + 3u];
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
                uint packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if (g == 0u) out4.x = packed;
                else if (g == 1u) out4.y = packed;
                else if (g == 2u) out4.z = packed;
                else out4.w = packed;
            }
            uint dstOff = p1Glob * OC + ocBase;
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
    } else {
        // Mode 2: fe_conv -> E3M4 + 2x2 pixel_shuffle
        // Each thread holds 16 raw channels = 4 feature channels x 4 subpixels (2x2)
        uint featBase = gid.y * 8u + ocGroup * 4u;
        if (featBase >= featCPadded) return;
        uint outW = W * 2u;

        float sc[16];
        float bi[16];
        [unroll]
        for (uint j = 0u; j < 16u; ++j) {
            uint rawG = ocBase + j;
            sc[j] = (rawG < OC) ? ScaleBuf[rawG] : 0.0f;
            bi[j] = (rawG < OC) ? BiasBuf[rawG]  : 0.0f;
        }

        if (p0Glob < totalPixels) {
            uint h = p0Glob / W;
            uint w = p0Glob % W;
            [unroll]
            for (uint g = 0u; g < 4u; ++g) {
                uint oh = h * 2u + (g >> 1);
                uint ow = w * 2u + (g & 1u);
                uint packed = 0u;
                [unroll]
                for (uint fc = 0u; fc < 4u; ++fc) {
                    uint rawLocal = fc * 4u + g;
                    uint rawGlobal = ocBase + rawLocal;
                    uint e3m4 = 0u;
                    if (rawGlobal < OC) {
                        float v = float(acc0[rawLocal]) * sc[rawLocal] + bi[rawLocal];
                        e3m4 = floatToE3M4Byte(v);
                    }
                    packed |= (e3m4 << (fc * 8u));
                }
                OutDst.Store((oh * outW + ow) * featCPadded + featBase, packed);
            }
        }

        if (p1Glob < totalPixels) {
            uint h = p1Glob / W;
            uint w = p1Glob % W;
            [unroll]
            for (uint g = 0u; g < 4u; ++g) {
                uint oh = h * 2u + (g >> 1);
                uint ow = w * 2u + (g & 1u);
                uint packed = 0u;
                [unroll]
                for (uint fc = 0u; fc < 4u; ++fc) {
                    uint rawLocal = fc * 4u + g;
                    uint rawGlobal = ocBase + rawLocal;
                    uint e3m4 = 0u;
                    if (rawGlobal < OC) {
                        float v = float(acc1[rawLocal]) * sc[rawLocal] + bi[rawLocal];
                        e3m4 = floatToE3M4Byte(v);
                    }
                    packed |= (e3m4 << (fc * 8u));
                }
                OutDst.Store((oh * outW + ow) * featCPadded + featBase, packed);
            }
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
