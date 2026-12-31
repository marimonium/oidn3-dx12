// OIDN 3 Pointwise 1x1 Quantized Convolution + MaxPool2x2 using DX12 SM 6.10 LinearAlgebra
// Modes:
//   mode == 0: expd_conv / plain 1x1 U8xI8->I32 -> scale/bias -> rnde -> clamp[0..255] -> U8 HWC
//   mode == 1: proj_conv + residual (adds float(Res[p, oc]) * resScale before rnde + clamp[0..255])
//   mode == 2: fe_conv -> scale/bias -> E3M4 float8 -> 2x2 pixel_shuffle into [2H][2W][featCPadded]
// Plus cs_maxpool2x2 for 2x2 U8 max pooling.
#include <dx/linalg.h>
#include "common.hlsli"

using namespace dx::linalg;

#if defined(USE_WAVE_SCOPE)
  #define LINALG_SCOPE MatrixScope::Wave
  #define WAVE_SIZE_ATTR [WaveSize(32)]
#else
  #define LINALG_SCOPE MatrixScope::ThreadGroup
  #define WAVE_SIZE_ATTR
#endif

cbuffer Conv1x1CB : register(b0) {
    uint H;
    uint W;
    uint IC;          // multiple of 16
    uint OC;          // logical output channels (for fe_conv: featC * 4)
    uint OCPadded;    // multiple of 16
    uint mode;        // 0=plain, 1=residual, 2=fe_conv (E3M4 + pixel_shuffle(2))
    uint featCPadded; // for mode 2: round_up(featC, 4)
    float resScale;   // for mode 1
};

ByteAddressBuffer       InSrc    : register(t0); // [H][W][IC] U8 HWC (+16 padding pixels)
ByteAddressBuffer       InRes    : register(t1); // [H][W][OC] U8 HWC (mode 1 only)
ByteAddressBuffer       Weights  : register(t2); // [IC][OCPadded] I8 RowMajor
StructuredBuffer<float> ScaleBuf : register(t3); // [OCPadded]
StructuredBuffer<float> BiasBuf  : register(t4); // [OCPadded]

RWByteAddressBuffer     OutDst   : register(u0);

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
    if (p0 >= totalPixels || oc0 >= OCPadded) return;

#if defined(USE_FP8)
    auto acc = Matrix<ComponentType::F32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE>::Splat(0.0f);
#else
    auto acc = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, LINALG_SCOPE>::Splat(0);
#endif

    uint ic0 = 0u;
    do {
        for (uint i = gidx; i < 64u; i += 32u) {
            uint p  = i >> 2;
            uint dw = i & 3u;
            uint pIdx = p0 + p;
            gsA[i] = (pIdx < totalPixels) ? InSrc.Load(pIdx * IC + ic0 + dw * 4u) : 0u;
        }
        GroupMemoryBarrierWithGroupSync();

#if defined(USE_FP8)
        auto matA = Matrix<ComponentType::F8_E4M3FN, 16, 16, MatrixUse::A, LINALG_SCOPE>::Load(
            gsA, 0u, 16u, MatrixLayout::RowMajor);
        auto matB = Matrix<ComponentType::F8_E4M3FN, 16, 16, MatrixUse::B, LINALG_SCOPE>::Load<16>(
            Weights, ic0 * OCPadded + oc0, OCPadded, MatrixLayout::RowMajor);
#else
        auto matA = Matrix<ComponentType::U8, 16, 16, MatrixUse::A, LINALG_SCOPE>::Load(
            gsA, 0u, 16u, MatrixLayout::RowMajor);
        auto matB = Matrix<ComponentType::I8, 16, 16, MatrixUse::B, LINALG_SCOPE>::Load<16>(
            Weights, ic0 * OCPadded + oc0, OCPadded, MatrixLayout::RowMajor);
#endif
        acc.MultiplyAccumulate(matA, matB);
        GroupMemoryBarrierWithGroupSync();
        ic0 += 16u;
    } while (ic0 < IC);

    acc.Store(gsC, 0u, 16u, MatrixLayout::RowMajor);
    GroupMemoryBarrierWithGroupSync();

    if (mode != 2u) {
        // Mode 0 (plain) or Mode 1 (residual)
        for (uint i = gidx; i < 64u; i += 32u) {
            uint p  = i >> 2;
            uint dw = i & 3u;
            uint pIdx = p0 + p;
            uint oBase = oc0 + dw * 4u;
            if (pIdx < totalPixels && oBase < OC) {
                uint resWord = (mode == 1u) ? InRes.Load(pIdx * OC + oBase) : 0u;
#if defined(USE_FP8)
                uint cBase = dw * 4u;
                float4 v4;
                v4.x = gsC[p * 16u + cBase + 0u] * ScaleBuf[oBase + 0u] + BiasBuf[oBase + 0u];
                v4.y = gsC[p * 16u + cBase + 1u] * ScaleBuf[oBase + 1u] + BiasBuf[oBase + 1u];
                v4.z = gsC[p * 16u + cBase + 2u] * ScaleBuf[oBase + 2u] + BiasBuf[oBase + 2u];
                v4.w = gsC[p * 16u + cBase + 3u] * ScaleBuf[oBase + 3u] + BiasBuf[oBase + 3u];
                if (mode == 1u) {
                    float4 rf = Convert<ComponentType::F32, ComponentType::F8_E4M3FN>(vector<uint, 1>(resWord)).Data;
                    v4 += rf * resScale;
                }
                uint packed = Convert<ComponentType::F8_E4M3FN, ComponentType::F32>(clamp(v4, 0.0f, 255.0f)).Data.x;
#else
                uint packed = 0u;
                [unroll]
                for (uint b = 0u; b < 4u; ++b) {
                    uint o = dw * 4u + b;
                    float v = float(gsC[p * 16u + o]) * ScaleBuf[oc0 + o] + BiasBuf[oc0 + o];
                    if (mode == 1u) {
                        uint rByte = (resWord >> (b * 8u)) & 0xFFu;
                        v += float(rByte) * resScale;
                    }
                    uint q = uint(clamp(round(v), 0.0f, 255.0f));
                    packed |= (q << (b * 8u));
                }
#endif
                OutDst.Store(pIdx * OC + oBase, packed);
            }
        }
    } else {
        // Mode 2: fe_conv -> E3M4 float8 -> 2x2 pixel_shuffle!
        uint c0 = oc0 >> 2;
        uint outW = W * 2u;
        for (uint i = gidx; i < 64u; i += 32u) {
            uint p = i >> 2;
            uint g = i & 3u;
            uint pIdx = p0 + p;
            if (pIdx < totalPixels && c0 < featCPadded) {
                uint h = pIdx / W;
                uint w = pIdx % W;
                uint oh = h * 2u + (g >> 1);
                uint ow = w * 2u + (g & 1u);

                uint packed = 0u;
                [unroll]
                for (uint fc = 0u; fc < 4u; ++fc) {
                    uint rawChLocal = fc * 4u + g;
                    uint rawChGlobal = oc0 + rawChLocal;
                    uint e3m4 = 0u;
                    if (rawChGlobal < OC) {
                        float v = float(gsC[p * 16u + rawChLocal]) * ScaleBuf[rawChGlobal] + BiasBuf[rawChGlobal];
                        e3m4 = floatToE3M4Byte(v);
                    }
                    packed |= (e3m4 << (fc * 8u));
                }
                uint outByteOff = (oh * outW + ow) * featCPadded + c0;
                OutDst.Store(outByteOff, packed);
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
