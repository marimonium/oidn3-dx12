// OIDN 3 Spatial 3x3 Quantized Convolution using DX12 SM 6.10 LinearAlgebra (dx::linalg::Matrix)
// Computes: optional UpsampleAdd(upSrc, src) -> Conv3x3 (U8 x I8 -> I32)
//           -> float(acc) * scale + bias -> round-to-nearest-even -> clamp[0..255] -> U8 HWC.
#include <dx/linalg.h>

using namespace dx::linalg;

#if defined(USE_WAVE_SCOPE)
  #define LINALG_SCOPE MatrixScope::Wave
  #define WAVE_SIZE_ATTR [WaveSize(32)]
#else
  #define LINALG_SCOPE MatrixScope::ThreadGroup
  #define WAVE_SIZE_ATTR
#endif

cbuffer Conv3x3CB : register(b0) {
    uint H;
    uint W;
    uint IC;       // multiple of 16 (96, 128, 192)
    uint OC;       // multiple of 16 (96, 128, 192)
    uint hasUpSrc; // 1 = input is min(255, upSrc[y>>1, x>>1] + src[y, x])
    uint upH;
    uint upW;
    uint _pad0;
};

ByteAddressBuffer       InSrc    : register(t0); // [H][W][IC] U8 HWC
ByteAddressBuffer       InUpSrc  : register(t1); // [upH][upW][IC] U8 HWC (optional)
ByteAddressBuffer       Weights  : register(t2); // [9][IC][OC] I8 RowMajor
StructuredBuffer<float> ScaleBuf : register(t3); // [OC]
StructuredBuffer<float> BiasBuf  : register(t4); // [OC]

RWByteAddressBuffer     OutDst   : register(u0); // [H][W][OC] U8 HWC

groupshared uint gsA[16 * 4]; // 16 pixels x 16 bytes (U8 or F8_E4M3FN) = 64 uints
#if defined(USE_FP8)
groupshared float gsC[16 * 16];
#else
groupshared int   gsC[16 * 16];
#endif

WAVE_SIZE_ATTR
[numthreads(32, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex) {
    uint p0  = gid.x * 16u;
    uint oc0 = gid.y * 16u;
    uint totalPixels = H * W;
    if (p0 >= totalPixels || oc0 >= OC) return;

#if defined(USE_FP8)
    auto acc = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE>::Splat(0.0f);
#else
    auto acc = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE>::Splat(0);
#endif

    for (uint tap = 0u; tap < 9u; ++tap) {
        int kh = int(tap / 3u) - 1;
        int kw = int(tap % 3u) - 1;

        for (uint ic0 = 0u; ic0 < IC; ic0 += 16u) {
            // Stage 16 pixels x 16 channels (64 uints) into gsA using 32 threads (2 uints/thread)
            for (uint i = gidx; i < 64u; i += 32u) {
                uint p  = i >> 2;  // 0..15 pixel in tile
                uint dw = i & 3u;  // 0..3 dword (4 channels)
                uint pIdx = p0 + p;
                uint val = 0u;
                if (pIdx < totalPixels) {
                    int ih = int(pIdx / W) + kh;
                    int iw = int(pIdx % W) + kw;
                    if (ih >= 0 && ih < int(H) && iw >= 0 && iw < int(W)) {
                        uint srcByteOff = (uint(ih) * W + uint(iw)) * IC + ic0 + dw * 4u;
                        uint s = InSrc.Load(srcByteOff);
                        if (hasUpSrc != 0u) {
                            uint upByteOff = (uint(ih >> 1) * upW + uint(iw >> 1)) * IC + ic0 + dw * 4u;
                            uint u = InUpSrc.Load(upByteOff);
#if defined(USE_FP8)
                            float4 sf = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(s)).Data;
                            float4 uf = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(u)).Data;
                            val = Convert<ComponentType::F8_E4M3FN, ComponentType::F32>(min(sf + uf, 255.0f)).Data.x;
#else
                            // Saturating uint8x4 addition
                            uint b0 = min(255u, (s & 0xFFu) + (u & 0xFFu));
                            uint b1 = min(255u, ((s >> 8) & 0xFFu) + ((u >> 8) & 0xFFu));
                            uint b2 = min(255u, ((s >> 16) & 0xFFu) + ((u >> 16) & 0xFFu));
                            uint b3 = min(255u, ((s >> 24) & 0xFFu) + ((u >> 24) & 0xFFu));
                            val = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
                        } else {
                            val = s;
                        }
                    }
                }
                gsA[i] = val;
            }
            GroupMemoryBarrierWithGroupSync();

            uint wOffBytes = (tap * IC + ic0) * OC + oc0;
#if defined(USE_FP8)
            auto matA = Matrix<ComponentType::F8_E4M3FN, 16, 16, MatrixUse::A, LINALG_SCOPE>::Load(
                gsA, 0u, 16u, MatrixLayout::RowMajor);
            auto matB = Matrix<ComponentType::F8_E4M3FN, 16, 16, MatrixUse::B, LINALG_SCOPE>::Load<16>(
                Weights, wOffBytes, OC, MatrixLayout::RowMajor);
#else
            auto matA = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, LINALG_SCOPE>::Load(
                gsA, 0u, 16u, MatrixLayout::RowMajor);
            auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, LINALG_SCOPE>::Load<16>(
                Weights, wOffBytes, OC, MatrixLayout::RowMajor);
#endif
            acc.MultiplyAccumulate(matA, matB);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    acc.Store(gsC, 0u, 16u, MatrixLayout::RowMajor);
    GroupMemoryBarrierWithGroupSync();

    // Scale, bias, ReLU/clamp[0..255], pack 4 bytes per uint32 and store
    for (uint i = gidx; i < 64u; i += 32u) {
        uint p  = i >> 2;
        uint dw = i & 3u;
        uint pIdx = p0 + p;
        if (pIdx < totalPixels) {
            uint cBase = dw * 4u;
#if defined(USE_FP8)
            float4 v4;
            v4.x = gsC[p * 16u + cBase + 0u] * ScaleBuf[oc0 + cBase + 0u] + BiasBuf[oc0 + cBase + 0u];
            v4.y = gsC[p * 16u + cBase + 1u] * ScaleBuf[oc0 + cBase + 1u] + BiasBuf[oc0 + cBase + 1u];
            v4.z = gsC[p * 16u + cBase + 2u] * ScaleBuf[oc0 + cBase + 2u] + BiasBuf[oc0 + cBase + 2u];
            v4.w = gsC[p * 16u + cBase + 3u] * ScaleBuf[oc0 + cBase + 3u] + BiasBuf[oc0 + cBase + 3u];
            uint packed = Convert<ComponentType::F8_E4M3FN, ComponentType::F32>(clamp(v4, 0.0f, 255.0f)).Data.x;
#else
            uint packed = 0u;
            [unroll]
            for (uint b = 0u; b < 4u; ++b) {
                uint o = cBase + b;
                float v = float(gsC[p * 16u + o]) * ScaleBuf[oc0 + o] + BiasBuf[oc0 + o];
                uint q = uint(clamp(round(v), 0.0f, 255.0f));
                packed |= (q << (b * 8u));
            }
#endif
            OutDst.Store(pIdx * OC + oc0 + dw * 4u, packed);
        }
    }
}
