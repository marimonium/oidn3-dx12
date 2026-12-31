// OIDN 3 Dec0 Fused 1x1 (expd_conv + fe_conv E3M4 + 2x2 pixel_shuffle)
// using DX12 SM 6.10 MatrixScope::Thread + MatrixLayout::MulOptimal (U8 x I8 -> I32).
//
// Enabled at startup via DeviceConfig::enableThreadMulOptI8 / CLI --thread-mulopt-i8.
// Note: Current AMD RDNA 4 drivers report support but crash during PSO creation on I8 Thread scope;
// kept opt-in so non-AMD GPUs (NVIDIA/Intel) and future AMD drivers can enable and benchmark it cleanly.
#include <dx/linalg.h>
#include "common.hlsli"

using namespace dx::linalg;

cbuffer Conv1x1FusedCB : register(b0) {
    uint H;
    uint W;
    uint IC;            // 128
    uint MC;            // 256
    uint OC;            // feOCPadded (64 or 128)
    uint feOC;          // logical fe OC (120 or 56)
    uint feOCPadded;    // round_up(feOC, 16) (128 or 64)
    uint featCPadded;   // round_up(feOC/4, 4) (32 or 16)
    float resScale;     // unused
    uint expdTileBytes; // MulOptimal DestSize per [32 x 128] expd tile
    uint feTileBytes;   // MulOptimal DestSize per [32 x 128] fe tile
    uint _pad2;
};

ByteAddressBuffer       InSrc     : register(t0); // [H][W][128] U8 HWC
ByteAddressBuffer       ExpdW     : register(t1); // 8 x [32][128] I8 MulOptimal
StructuredBuffer<float> ExpdScale : register(t2); // [256]
StructuredBuffer<float> ExpdBias  : register(t3); // [256]
ByteAddressBuffer       ProjW     : register(t4); // (feOCPadded/32)*2 x [32][128] I8 MulOptimal
StructuredBuffer<float> ProjScale : register(t5); // [feOCPadded]
StructuredBuffer<float> ProjBias  : register(t6); // [feOCPadded]
ByteAddressBuffer       FeW       : register(t7); // unused
StructuredBuffer<float> FeScale   : register(t8); // unused
StructuredBuffer<float> FeBias    : register(t9); // unused

RWByteAddressBuffer     OutDst0   : register(u0); // [2H][2W][featCPadded] E3M4
RWByteAddressBuffer     OutDst1   : register(u1); // unused

// Single 4 KB LDS buffer: holds 32 px x 128 B input in Stage 0, then 2x64 E3M4 output in epilogue
groupshared uint gsBuf[1024];

uint packQuant4(int a0, int a1, int a2, int a3, uint base) {
    float4 v4 = float4(a0, a1, a2, a3)
              * float4(ExpdScale[base + 0u], ExpdScale[base + 1u], ExpdScale[base + 2u], ExpdScale[base + 3u])
              + float4(ExpdBias[base + 0u],  ExpdBias[base + 1u],  ExpdBias[base + 2u],  ExpdBias[base + 3u]);
    uint4 q4 = uint4(clamp(round(v4), 0.0f, 255.0f));
    return q4.x | (q4.y << 8) | (q4.z << 16) | (q4.w << 24);
}

[numthreads(32, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    uint x0 = gid.x * 32u;
    uint y0 = gid.y;
    if (x0 >= W || y0 >= H) return;

    // Stage 0: Coalesced 4 KB load of 32 pixels x 128 B -> gsBuf
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        uint q   = i * 32u + gidx;
        uint pix = q >> 3;
        uint c16 = (q & 7u) << 4;
        uint ix  = x0 + pix;
        uint4 v4 = (ix < W) ? InSrc.Load4((y0 * W + ix) * 128u + c16) : uint4(0u, 0u, 0u, 0u);
        uint dstOff = pix * 32u + (c16 >> 2);
        gsBuf[dstOff + 0u] = v4.x;
        gsBuf[dstOff + 1u] = v4.y;
        gsBuf[dstOff + 2u] = v4.z;
        gsBuf[dstOff + 3u] = v4.w;
    }
    GroupMemoryBarrierWithGroupSync();

    vector<uint, 32> x;
    uint myBase = gidx * 32u;
    [unroll]
    for (uint d = 0u; d < 32u; ++d) x[d] = gsBuf[myBase + d];

    // Stage 1: expd_conv (128 -> 256) via 8 x [32 x 128] MulOptimal in registers
    using Mat32x128 = Matrix<ComponentType::I8, 32, 128, MatrixUse::A, MatrixScope::Thread>;
    vector<uint, 32> mid0;
    vector<uint, 32> mid1;

    [loop]
    for (uint b = 0u; b < 4u; ++b) {
        Mat32x128 mat = Mat32x128::Load<MatrixLayout::MulOptimal>(ExpdW, b * expdTileBytes, 0u);
        vector<int, 32> acc = Multiply<int>(mat, MakeInterpretedVector<ComponentType::U8>(x));
        [unroll]
        for (uint g = 0u; g < 8u; ++g) {
            uint cBase = b * 32u + g * 4u;
            mid0[b * 8u + g] = packQuant4(acc[g * 4u + 0u], acc[g * 4u + 1u],
                                          acc[g * 4u + 2u], acc[g * 4u + 3u], cBase);
        }
    }
    [loop]
    for (uint b = 0u; b < 4u; ++b) {
        Mat32x128 mat = Mat32x128::Load<MatrixLayout::MulOptimal>(ExpdW, (b + 4u) * expdTileBytes, 0u);
        vector<int, 32> acc = Multiply<int>(mat, MakeInterpretedVector<ComponentType::U8>(x));
        [unroll]
        for (uint g = 0u; g < 8u; ++g) {
            uint cBase = (b + 4u) * 32u + g * 4u;
            mid1[b * 8u + g] = packQuant4(acc[g * 4u + 0u], acc[g * 4u + 1u],
                                          acc[g * 4u + 2u], acc[g * 4u + 3u], cBase);
        }
    }
    GroupMemoryBarrierWithGroupSync(); // gsBuf is now dead -> reuse as 2x64 E3M4 shuffle buffer

    // Stage 2: fe_conv (256 -> feOCPadded) via [32 x 128] x 2 K-halves MulOptimal
    uint featDw       = featCPadded >> 2;
    uint rowStrideDws = 64u * featDw;
    uint outW         = W * 2u;
    bool pixValid     = (x0 + gidx < W);

    [loop]
    for (uint ob = 0u; ob < 4u; ++ob) {
        uint ocBase = ob * 32u;
        if (ocBase < feOCPadded) {
            Mat32x128 m0 = Mat32x128::Load<MatrixLayout::MulOptimal>(ProjW, (ob * 2u + 0u) * feTileBytes, 0u);
            Mat32x128 m1 = Mat32x128::Load<MatrixLayout::MulOptimal>(ProjW, (ob * 2u + 1u) * feTileBytes, 0u);
            vector<int, 32> acc = Multiply<int>(m0, MakeInterpretedVector<ComponentType::U8>(mid0))
                                + Multiply<int>(m1, MakeInterpretedVector<ComponentType::U8>(mid1));
            if (pixValid) {
                [unroll]
                for (uint dSub = 0u; dSub < 2u; ++dSub) {
                    uint outDw = ob * 2u + dSub;
                    if (outDw < featDw) {
                        uint ch0 = ocBase + dSub * 16u;
                        [unroll]
                        for (uint g = 0u; g < 4u; ++g) {
                            uint gy = g >> 1;
                            uint gx = g & 1u;
                            uint r0 = ch0 +  0u + g;
                            uint r1 = ch0 +  4u + g;
                            uint r2 = ch0 +  8u + g;
                            uint r3 = ch0 + 12u + g;
                            float4 v4 = float4(acc[dSub * 16u +  0u + g],
                                               acc[dSub * 16u +  4u + g],
                                               acc[dSub * 16u +  8u + g],
                                               acc[dSub * 16u + 12u + g])
                                      * float4(ProjScale[r0], ProjScale[r1], ProjScale[r2], ProjScale[r3])
                                      + float4(ProjBias[r0],  ProjBias[r1],  ProjBias[r2],  ProjBias[r3]);
                            uint e0 = (r0 < feOC) ? floatToE3M4Byte(v4.x) : 0u;
                            uint e1 = (r1 < feOC) ? floatToE3M4Byte(v4.y) : 0u;
                            uint e2 = (r2 < feOC) ? floatToE3M4Byte(v4.z) : 0u;
                            uint e3 = (r3 < feOC) ? floatToE3M4Byte(v4.w) : 0u;
                            gsBuf[gy * rowStrideDws + (gidx * 2u + gx) * featDw + outDw] =
                                e0 | (e1 << 8) | (e2 << 16) | (e3 << 24);
                        }
                    }
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Flush 2 output rows x 64 cols (2,048 B/row) via coalesced Store4
    uint validOutCols = min(64u, (W - x0) * 2u);
    uint validQ       = (validOutCols * featDw) >> 2;
    [unroll]
    for (uint outRow = 0u; outRow < 2u; ++outRow) {
        uint oh = y0 * 2u + outRow;
        uint dstRowByteBase = (oh * outW + x0 * 2u) * featCPadded;
        [unroll]
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint tid = pass * 32u + gidx;
            if (tid < validQ) {
                uint sOff = outRow * rowStrideDws + tid * 4u;
                OutDst0.Store4(dstRowByteBase + tid * 16u,
                    uint4(gsBuf[sOff + 0u], gsBuf[sOff + 1u], gsBuf[sOff + 2u], gsBuf[sOff + 3u]));
            }
        }
    }
}
