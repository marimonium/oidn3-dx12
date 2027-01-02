// OIDN 3 Fused 1x1 Quantized Convolution (+ Residual + MaxPool2x2 / FeConv E3M4 PixelShuffle)
// Fallback SM 6.6 + Hardware DP4A (dot4add_i8packed) version.
// Eliminates intermediate VRAM round-trips for bufTmpExpd and bufTmpProj by keeping
// 2x16 pixel (32 px) tiles resident in LDS (13.5 KB total: gsMid + gsScratch).
//
// Compile-time specializations:
//   FUSE_TYPE = 0 : Encoder (expd_conv -> proj_conv + res -> maxpool2x2)
//   FUSE_TYPE = 1 : Dec0    (expd_conv -> fe_conv E3M4 + 2x2 pixel_shuffle)
//   FUSE_TYPE = 2 : Dec1..3 (expd_conv -> proj_conv + res [OutDst0] -> fe_conv E3M4 + 2x2 pixel_shuffle [OutDst1])
//   FUSE_MC   = 192 (IC=OC=96) or 256 (IC=OC=128)
#if !defined(FUSE_TYPE)
  #define FUSE_TYPE 0
#endif
#if !defined(FUSE_MC)
  #define FUSE_MC 256
#endif

#include "common.hlsli"

cbuffer Conv1x1FusedCB : register(b0) {
    uint H;
    uint W;
    uint IC;          // 96 (FUSE_MC==192) or 128 (FUSE_MC==256)
    uint MC;          // 192 or 256
    uint OC;          // proj OC (96 or 128)
    uint feOC;        // logical fe OC (120 or 56) for FUSE_TYPE==1,2
    uint feOCPadded;  // round_up(feOC, 16) (128 or 64)
    uint featCPadded; // round_up(feOC/4, 4) (32 or 16)
    float resScale;   // proj residual_scale
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

ByteAddressBuffer       InSrc     : register(t0); // [H][W][IC] U8 HWC
ByteAddressBuffer       ExpdW     : register(t1); // [MC][IC] I8 ColMajor + offset[MC]
StructuredBuffer<float> ExpdScale : register(t2); // [MC]
StructuredBuffer<float> ExpdBias  : register(t3); // [MC]
ByteAddressBuffer       ProjW     : register(t4); // [OC][MC] I8 ColMajor + offset[OC] (or FeW when FUSE_TYPE==1)
StructuredBuffer<float> ProjScale : register(t5); // [OC] (or FeScale when FUSE_TYPE==1)
StructuredBuffer<float> ProjBias  : register(t6); // [OC] (or FeBias when FUSE_TYPE==1)
ByteAddressBuffer       FeW       : register(t7); // [feOCPadded][OC] I8 ColMajor + offset[feOCPadded] (FUSE_TYPE==2)
StructuredBuffer<float> FeScale   : register(t8); // [feOCPadded] (FUSE_TYPE==2)
StructuredBuffer<float> FeBias    : register(t9); // [feOCPadded] (FUSE_TYPE==2)

RWByteAddressBuffer     OutDst0   : register(u0); // OutPooled (0), OutFe (1), OutProj (2)
RWByteAddressBuffer     OutDst1   : register(u1); // OutFe (2)

#if FUSE_MC == 128
  #define FUSE_IC_U    64u
  #define FUSE_IC_SDW  20u   // 16 dw + 4 dw pad
  #define FUSE_MC_U    128u
  #define FUSE_MC_SDW  36u   // 32 dw + 4 dw pad
  #define EXPD_CH      8u    // 16 groups x 8 = 128
  #define EXPD_DW      2u
  #define PROJ_OC_U    64u
  #define PROJ_CH      8u    // 8 groups x 8 = 64
  #define PROJ_DW      2u
#elif FUSE_MC == 192
  #define FUSE_IC_U    96u
  #define FUSE_IC_SDW  28u   // 24 dw + 4 dw pad
  #define FUSE_MC_U    192u
  #define FUSE_MC_SDW  52u   // 48 dw + 4 dw pad
  #define EXPD_CH      12u   // 16 groups x 12 = 192
  #define EXPD_DW      3u
  #define PROJ_OC_U    96u
  #define PROJ_CH      12u   // 8 groups x 12 = 96
  #define PROJ_DW      3u
#else
  #define FUSE_IC_U    128u
  #define FUSE_IC_SDW  36u   // 32 dw + 4 dw pad
  #define FUSE_MC_U    256u
  #define FUSE_MC_SDW  68u   // 64 dw + 4 dw pad
  #define EXPD_CH      16u   // 16 groups x 16 = 256
  #define EXPD_DW      4u
  #define PROJ_OC_U    128u
  #define PROJ_CH      16u   // 8 groups x 16 = 128
  #define PROJ_DW      4u
#endif

// 13.5 KB total LDS:
// - gsMid: aliases ExpdW tile (256*9=2304 dw) in Stage 1, holds Expd U8 output (32*68=2176 dw) in Stage 2,
//          aliases FeW tile (128*9=1152 dw) in Stage 3.
// - gsScratch: holds gsIn (32*9=288 dw) in Stage 1, ProjW tile (128*9=1152 dw) in Stage 2,
//              and gsProj/gsPool (32*36=1152 dw) in Stage 2 epilogue / Stage 3.
groupshared uint gsMid[2304];
groupshared uint gsScratch[1152];

uint maxU8x4(uint a, uint b) {
    uint b0 = max(a & 0xFFu, b & 0xFFu);
    uint b1 = max((a >> 8) & 0xFFu, (b >> 8) & 0xFFu);
    uint b2 = max((a >> 16) & 0xFFu, (b >> 16) & 0xFFu);
    uint b3 = max((a >> 24) & 0xFFu, (b >> 24) & 0xFFu);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

uint quantize4(float4 v4) {
    uint4 q4 = uint4(clamp(round(v4), 0.0f, 255.0f));
    return q4.x | (q4.y << 8) | (q4.z << 16) | (q4.w << 24);
}

float4 unpackRes4(uint resWord) {
    return float4(resWord & 0xFFu, (resWord >> 8) & 0xFFu,
                  (resWord >> 16) & 0xFFu, (resWord >> 24) & 0xFFu);
}

// Dispatch: (ceilDiv(W, 16), ceilDiv(H, 2), 1)
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    uint x0 = gid.x * 16u;
    uint y0 = gid.y * 2u;

    // -----------------------------------------------------------------------
    // Stage 1: expd_conv (32 pixels x FUSE_IC_U -> 32 pixels x FUSE_MC_U)
    // 256 threads = 16 pixel-pairs (32 px) x 16 MC-groups (EXPD_CH each)
    // -----------------------------------------------------------------------
    {
        uint pairIdx = gidx & 15u;
        uint mcGroup = gidx >> 4;
        uint p0Local = pairIdx * 2u;
        uint p1Local = p0Local + 1u;
        uint mcBase  = mcGroup * EXPD_CH;

        uint expdOffBase = FUSE_MC_U * FUSE_IC_U;
        int acc0[EXPD_CH];
        int acc1[EXPD_CH];
        [unroll]
        for (uint d = 0u; d < EXPD_DW; ++d) {
            uint4 initOff = ExpdW.Load4(expdOffBase + (mcBase + d * 4u) * 4u);
            acc0[d * 4u + 0u] = asint(initOff.x);
            acc0[d * 4u + 1u] = asint(initOff.y);
            acc0[d * 4u + 2u] = asint(initOff.z);
            acc0[d * 4u + 3u] = asint(initOff.w);
            acc1[d * 4u + 0u] = asint(initOff.x);
            acc1[d * 4u + 1u] = asint(initOff.y);
            acc1[d * 4u + 2u] = asint(initOff.z);
            acc1[d * 4u + 3u] = asint(initOff.w);
        }

        [unroll]
        for (uint icBase = 0u; icBase < FUSE_IC_U; icBase += 32u) {
            // Load 32 pixels x 2 uint4s (64 uint4s) into gsScratch
            if (gidx < 64u) {
                uint pix   = gidx >> 1;
                uint halfK = gidx & 1u;
                uint gy    = y0 + (pix >> 4);
                uint gx    = x0 + (pix & 15u);
                uint4 s4 = (gy < H && gx < W)
                    ? (InSrc.Load4((gy * W + gx) * FUSE_IC_U + icBase + halfK * 16u) ^ 0x80808080u)
                    : uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
                uint ldsIdx = pix * 9u + halfK * 4u;
                gsScratch[ldsIdx + 0u] = s4.x;
                gsScratch[ldsIdx + 1u] = s4.y;
                gsScratch[ldsIdx + 2u] = s4.z;
                gsScratch[ldsIdx + 3u] = s4.w;
            }

            // Load FUSE_MC_U x 2 uint4s of ExpdW into gsMid
            for (uint elem = gidx; elem < FUSE_MC_U * 2u; elem += 256u) {
                uint ocLocal = elem >> 1;
                uint halfK   = elem & 1u;
                uint4 w4 = ExpdW.Load4(ocLocal * FUSE_IC_U + icBase + halfK * 16u);
                uint wLds = ocLocal * 9u + halfK * 4u;
                gsMid[wLds + 0u] = w4.x;
                gsMid[wLds + 1u] = w4.y;
                gsMid[wLds + 2u] = w4.z;
                gsMid[wLds + 3u] = w4.w;
            }
            GroupMemoryBarrierWithGroupSync();

            [unroll]
            for (uint halfK = 0u; halfK < 2u; ++halfK) {
                uint kOff = halfK * 4u;
                uint in0 = p0Local * 9u + kOff;
                uint in1 = p1Local * 9u + kOff;
                uint4 s0 = uint4(gsScratch[in0 + 0u], gsScratch[in0 + 1u], gsScratch[in0 + 2u], gsScratch[in0 + 3u]);
                uint4 s1 = uint4(gsScratch[in1 + 0u], gsScratch[in1 + 1u], gsScratch[in1 + 2u], gsScratch[in1 + 3u]);

                [unroll]
                for (uint oc = 0u; oc < EXPD_CH; ++oc) {
                    uint wLds = (mcBase + oc) * 9u + kOff;
                    uint4 w4 = uint4(gsMid[wLds + 0u], gsMid[wLds + 1u], gsMid[wLds + 2u], gsMid[wLds + 3u]);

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

        // Quantize Expd output to U8 and store in gsMid[32 * FUSE_MC_SDW]
        [unroll]
        for (uint d = 0u; d < EXPD_DW; ++d) {
            uint c = mcBase + d * 4u;
            float4 sc4 = float4(ExpdScale[c + 0u], ExpdScale[c + 1u], ExpdScale[c + 2u], ExpdScale[c + 3u]);
            float4 bi4 = float4(ExpdBias[c + 0u],  ExpdBias[c + 1u],  ExpdBias[c + 2u],  ExpdBias[c + 3u]);

            float4 f0 = float4(acc0[d * 4u + 0u], acc0[d * 4u + 1u], acc0[d * 4u + 2u], acc0[d * 4u + 3u]) * sc4 + bi4;
            float4 f1 = float4(acc1[d * 4u + 0u], acc1[d * 4u + 1u], acc1[d * 4u + 2u], acc1[d * 4u + 3u]) * sc4 + bi4;

            uint dwOff = mcGroup * EXPD_DW + d;
            gsMid[p0Local * FUSE_MC_SDW + dwOff] = quantize4(f0);
            gsMid[p1Local * FUSE_MC_SDW + dwOff] = quantize4(f1);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // -----------------------------------------------------------------------
    // Stage 2:
    //   FUSE_TYPE == 0, 2 : proj_conv + residual (32 pixels x FUSE_MC_U -> 32 pixels x PROJ_OC_U)
    //   FUSE_TYPE == 1    : fe_conv -> E3M4 + 2x2 pixel_shuffle (32 pixels x 256 -> OutDst0)
    // 256 threads = 32 pixels x 8 OC-groups
    // -----------------------------------------------------------------------
    uint pIdx    = gidx & 31u;
    uint ocGroup = gidx >> 5;
    uint gy      = y0 + (pIdx >> 4);
    uint gx      = x0 + (pIdx & 15u);
    bool inBounds = (gy < H && gx < W);

#if FUSE_TYPE == 1
    // Dec0: proj_conv slot holds FeW [feOCPadded][256], 8 groups x 16 = 128 raw channels
    {
        uint rawBase  = ocGroup * 16u;
        uint featBase = ocGroup * 4u;
        uint feOffBase = feOCPadded * FUSE_MC_U;
        int acc[16];
        [unroll]
        for (uint d = 0u; d < 4u; ++d) {
            uint oc = rawBase + d * 4u;
            uint4 initOff = (oc < feOCPadded) ? ProjW.Load4(feOffBase + oc * 4u) : uint4(0u, 0u, 0u, 0u);
            acc[d * 4u + 0u] = asint(initOff.x);
            acc[d * 4u + 1u] = asint(initOff.y);
            acc[d * 4u + 2u] = asint(initOff.z);
            acc[d * 4u + 3u] = asint(initOff.w);
        }

        [unroll]
        for (uint mcBase = 0u; mcBase < FUSE_MC_U; mcBase += 32u) {
            // Load feOCPadded x 2 uint4s (<= 256 uint4s) into gsScratch
            if (gidx < feOCPadded * 2u) {
                uint ocLocal = gidx >> 1;
                uint halfK   = gidx & 1u;
                uint4 w4 = ProjW.Load4(ocLocal * FUSE_MC_U + mcBase + halfK * 16u);
                uint wLds = ocLocal * 9u + halfK * 4u;
                gsScratch[wLds + 0u] = w4.x;
                gsScratch[wLds + 1u] = w4.y;
                gsScratch[wLds + 2u] = w4.z;
                gsScratch[wLds + 3u] = w4.w;
            }
            GroupMemoryBarrierWithGroupSync();

            if (rawBase < feOCPadded) {
                [unroll]
                for (uint halfK = 0u; halfK < 2u; ++halfK) {
                    uint inOff = pIdx * FUSE_MC_SDW + (mcBase >> 2) + halfK * 4u;
                    uint4 s4 = uint4(gsMid[inOff + 0u], gsMid[inOff + 1u],
                                     gsMid[inOff + 2u], gsMid[inOff + 3u]) ^ 0x80808080u;
                    [unroll]
                    for (uint oc = 0u; oc < 16u; ++oc) {
                        uint wLds = (rawBase + oc) * 9u + halfK * 4u;
                        uint4 w4 = uint4(gsScratch[wLds + 0u], gsScratch[wLds + 1u],
                                         gsScratch[wLds + 2u], gsScratch[wLds + 3u]);
                        int a = acc[oc];
                        a = dot4add_i8packed(s4.x, w4.x, a);
                        a = dot4add_i8packed(s4.y, w4.y, a);
                        a = dot4add_i8packed(s4.z, w4.z, a);
                        a = dot4add_i8packed(s4.w, w4.w, a);
                        acc[oc] = a;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        if (inBounds && featBase < featCPadded) {
            uint outW = W * 2u;
            float sc[16];
            float bi[16];
            [unroll]
            for (uint j = 0u; j < 16u; ++j) {
                uint rawG = rawBase + j;
                sc[j] = (rawG < feOC) ? ProjScale[rawG] : 0.0f;
                bi[j] = (rawG < feOC) ? ProjBias[rawG]  : 0.0f;
            }
            [unroll]
            for (uint g = 0u; g < 4u; ++g) {
                uint oh = gy * 2u + (g >> 1);
                uint ow = gx * 2u + (g & 1u);
                uint packed = 0u;
                [unroll]
                for (uint fc = 0u; fc < 4u; ++fc) {
                    uint rawLocal = fc * 4u + g;
                    uint rawGlobal = rawBase + rawLocal;
                    uint e3m4 = 0u;
                    if (rawGlobal < feOC) {
                        float v = float(acc[rawLocal]) * sc[rawLocal] + bi[rawLocal];
                        e3m4 = floatToE3M4Byte(v);
                    }
                    packed |= (e3m4 << (fc * 8u));
                }
                OutDst0.Store((oh * outW + ow) * featCPadded + featBase, packed);
            }
        }
    }
#else
    // FUSE_TYPE == 0 (Encoder) or 2 (Dec1..3): proj_conv + residual
    {
        uint ocBase = ocGroup * PROJ_CH;
        uint projOffBase = PROJ_OC_U * FUSE_MC_U;
        int acc[PROJ_CH];
        [unroll]
        for (uint d = 0u; d < PROJ_DW; ++d) {
            uint4 initOff = ProjW.Load4(projOffBase + (ocBase + d * 4u) * 4u);
            acc[d * 4u + 0u] = asint(initOff.x);
            acc[d * 4u + 1u] = asint(initOff.y);
            acc[d * 4u + 2u] = asint(initOff.z);
            acc[d * 4u + 3u] = asint(initOff.w);
        }

        [unroll]
        for (uint mcBase = 0u; mcBase < FUSE_MC_U; mcBase += 32u) {
            // Load PROJ_OC_U x 2 uint4s (192 or 256 uint4s) into gsScratch
            if (gidx < PROJ_OC_U * 2u) {
                uint ocLocal = gidx >> 1;
                uint halfK   = gidx & 1u;
                uint4 w4 = ProjW.Load4(ocLocal * FUSE_MC_U + mcBase + halfK * 16u);
                uint wLds = ocLocal * 9u + halfK * 4u;
                gsScratch[wLds + 0u] = w4.x;
                gsScratch[wLds + 1u] = w4.y;
                gsScratch[wLds + 2u] = w4.z;
                gsScratch[wLds + 3u] = w4.w;
            }
            GroupMemoryBarrierWithGroupSync();

            [unroll]
            for (uint halfK = 0u; halfK < 2u; ++halfK) {
                uint inOff = pIdx * FUSE_MC_SDW + (mcBase >> 2) + halfK * 4u;
                uint4 s4 = uint4(gsMid[inOff + 0u], gsMid[inOff + 1u],
                                 gsMid[inOff + 2u], gsMid[inOff + 3u]) ^ 0x80808080u;
                [unroll]
                for (uint oc = 0u; oc < PROJ_CH; ++oc) {
                    uint wLds = (ocBase + oc) * 9u + halfK * 4u;
                    uint4 w4 = uint4(gsScratch[wLds + 0u], gsScratch[wLds + 1u],
                                     gsScratch[wLds + 2u], gsScratch[wLds + 3u]);
                    int a = acc[oc];
                    a = dot4add_i8packed(s4.x, w4.x, a);
                    a = dot4add_i8packed(s4.y, w4.y, a);
                    a = dot4add_i8packed(s4.z, w4.z, a);
                    a = dot4add_i8packed(s4.w, w4.w, a);
                    acc[oc] = a;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        // Quantize proj + residual into gsScratch
        uint pixByte = (gy * W + gx) * PROJ_OC_U + ocBase;
        [unroll]
        for (uint d = 0u; d < PROJ_DW; ++d) {
            uint c = ocBase + d * 4u;
            float4 sc4 = float4(ProjScale[c + 0u], ProjScale[c + 1u], ProjScale[c + 2u], ProjScale[c + 3u]);
            float4 bi4 = float4(ProjBias[c + 0u],  ProjBias[c + 1u],  ProjBias[c + 2u],  ProjBias[c + 3u]);
            uint resW = inBounds ? InSrc.Load(pixByte + d * 4u) : 0u;
            float4 v4 = float4(acc[d * 4u + 0u], acc[d * 4u + 1u], acc[d * 4u + 2u], acc[d * 4u + 3u]) * sc4 + bi4
                      + unpackRes4(resW) * resScale;
            uint qW = quantize4(v4);
            gsScratch[pIdx * FUSE_IC_SDW + ocGroup * PROJ_DW + d] = qW;
#if FUSE_TYPE == 2
            if (inBounds) {
                OutDst0.Store(pixByte + d * 4u, qW);
            }
#endif
        }
        GroupMemoryBarrierWithGroupSync();
    }

#if FUSE_TYPE == 0
    // Encoder epilogue: 2x2 MaxPool over 2x16 -> 1x8 output pixels
    {
        const uint ocDw = PROJ_OC_U >> 2; // 24 or 32
        if (gidx < 8u * ocDw) {
            uint outCol = gidx / ocDw; // 0..7
            uint dwIdx  = gidx % ocDw; // 0..23 or 0..31
            uint outH = H >> 1;
            uint outW = W >> 1;
            uint oy = y0 >> 1;
            uint ox = (x0 >> 1) + outCol;
            if (oy < outH && ox < outW) {
                uint p00 = outCol * 2u;
                uint p01 = p00 + 1u;
                uint p10 = 16u + p00;
                uint p11 = p10 + 1u;
                uint v00 = gsScratch[p00 * FUSE_IC_SDW + dwIdx];
                uint v01 = gsScratch[p01 * FUSE_IC_SDW + dwIdx];
                uint v10 = gsScratch[p10 * FUSE_IC_SDW + dwIdx];
                uint v11 = gsScratch[p11 * FUSE_IC_SDW + dwIdx];
                uint m = maxU8x4(maxU8x4(v00, v01), maxU8x4(v10, v11));
                OutDst0.Store((oy * outW + ox) * PROJ_OC_U + dwIdx * 4u, m);
            }
        }
    }
#else
    // FUSE_TYPE == 2 (Dec1..3) Stage 3: fe_conv -> E3M4 + 2x2 pixel_shuffle (OutDst1)
    // gsScratch holds Proj U8 [32 * FUSE_IC_SDW]; gsMid holds FeW tile [feOCPadded * 9]
    {
        uint rawBase  = ocGroup * 16u;
        uint featBase = ocGroup * 4u;
        uint feOffBase = feOCPadded * PROJ_OC_U;
        int acc[16];
        [unroll]
        for (uint d = 0u; d < 4u; ++d) {
            uint oc = rawBase + d * 4u;
            uint4 initOff = (oc < feOCPadded) ? FeW.Load4(feOffBase + oc * 4u) : uint4(0u, 0u, 0u, 0u);
            acc[d * 4u + 0u] = asint(initOff.x);
            acc[d * 4u + 1u] = asint(initOff.y);
            acc[d * 4u + 2u] = asint(initOff.z);
            acc[d * 4u + 3u] = asint(initOff.w);
        }

        [unroll]
        for (uint icBase = 0u; icBase < PROJ_OC_U; icBase += 32u) {
            if (gidx < feOCPadded * 2u) {
                uint ocLocal = gidx >> 1;
                uint halfK   = gidx & 1u;
                uint4 w4 = FeW.Load4(ocLocal * PROJ_OC_U + icBase + halfK * 16u);
                uint wLds = ocLocal * 9u + halfK * 4u;
                gsMid[wLds + 0u] = w4.x;
                gsMid[wLds + 1u] = w4.y;
                gsMid[wLds + 2u] = w4.z;
                gsMid[wLds + 3u] = w4.w;
            }
            GroupMemoryBarrierWithGroupSync();

            if (rawBase < feOCPadded) {
                [unroll]
                for (uint halfK = 0u; halfK < 2u; ++halfK) {
                    uint inOff = pIdx * FUSE_IC_SDW + (icBase >> 2) + halfK * 4u;
                    uint4 s4 = uint4(gsScratch[inOff + 0u], gsScratch[inOff + 1u],
                                     gsScratch[inOff + 2u], gsScratch[inOff + 3u]) ^ 0x80808080u;
                    [unroll]
                    for (uint oc = 0u; oc < 16u; ++oc) {
                        uint wLds = (rawBase + oc) * 9u + halfK * 4u;
                        uint4 w4 = uint4(gsMid[wLds + 0u], gsMid[wLds + 1u],
                                         gsMid[wLds + 2u], gsMid[wLds + 3u]);
                        int a = acc[oc];
                        a = dot4add_i8packed(s4.x, w4.x, a);
                        a = dot4add_i8packed(s4.y, w4.y, a);
                        a = dot4add_i8packed(s4.z, w4.z, a);
                        a = dot4add_i8packed(s4.w, w4.w, a);
                        acc[oc] = a;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        if (inBounds && featBase < featCPadded) {
            uint outW = W * 2u;
            float sc[16];
            float bi[16];
            [unroll]
            for (uint j = 0u; j < 16u; ++j) {
                uint rawG = rawBase + j;
                sc[j] = (rawG < feOC) ? FeScale[rawG] : 0.0f;
                bi[j] = (rawG < feOC) ? FeBias[rawG]  : 0.0f;
            }
            [unroll]
            for (uint g = 0u; g < 4u; ++g) {
                uint oh = gy * 2u + (g >> 1);
                uint ow = gx * 2u + (g & 1u);
                uint packed = 0u;
                [unroll]
                for (uint fc = 0u; fc < 4u; ++fc) {
                    uint rawLocal = fc * 4u + g;
                    uint rawGlobal = rawBase + rawLocal;
                    uint e3m4 = 0u;
                    if (rawGlobal < feOC) {
                        float v = float(acc[rawLocal]) * sc[rawLocal] + bi[rawLocal];
                        e3m4 = floatToE3M4Byte(v);
                    }
                    packed |= (e3m4 << (fc * 8u));
                }
                OutDst1.Store((oh * outW + ow) * featCPadded + featBase, packed);
            }
        }
    }
#endif
#endif
}
