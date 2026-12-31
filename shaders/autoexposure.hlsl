// OIDN 3 Autoexposure (SM 6.6)
// Matches core/autoexposure.h and devices/sycl/sycl_autoexposure.h
#include "common.hlsli"

cbuffer AutoexposureCB : register(b0) {
    uint imgW;
    uint imgH;
    uint imgC;
    uint numBinsW;
    uint numBinsH;
    uint numBins;
    uint groupCount;
    float smoothingWeight;
};

StructuredBuffer<float> SrcColor : register(t0);
RWStructuredBuffer<float> BinsBuf : register(u0);
RWStructuredBuffer<float> SumsBuf : register(u1);
RWStructuredBuffer<int> CountsBuf : register(u2);
RWStructuredBuffer<float> ExposureOut : register(u3);

static const float AUTOEXP_KEY = 0.18f;
static const float AUTOEXP_EPS = 1e-8f;

[numthreads(8, 8, 1)]
void cs_downsample(uint3 dtid : SV_DispatchThreadID) {
    uint binW = dtid.x;
    uint binH = dtid.y;
    if (binW >= numBinsW || binH >= numBinsH) return;

    uint beginH = (binH * imgH) / numBinsH;
    uint endH   = ((binH + 1u) * imgH) / numBinsH;
    uint beginW = (binW * imgW) / numBinsW;
    uint endW   = ((binW + 1u) * imgW) / numBinsW;

    float sumL = 0.0f;
    for (uint h = beginH; h < endH; ++h) {
        for (uint w = beginW; w < endW; ++w) {
            uint baseIdx = (h * imgW + w) * imgC;
            float r = SrcColor[baseIdx];
            float g = (imgC > 1u) ? SrcColor[baseIdx + 1u] : r;
            float b = (imgC > 2u) ? SrcColor[baseIdx + 2u] : g;
            float3 c = clamp(nanToZero3(float3(r, g, b)), 0.0f, OIDN_FLT_MAX);
            sumL += oidnLuminance(c);
        }
    }
    uint area = max(1u, (endH - beginH) * (endW - beginW));
    BinsBuf[binH * numBinsW + binW] = sumL / float(area);
}

groupshared float gsSums[256];
groupshared int   gsCounts[256];

[numthreads(256, 1, 1)]
void cs_reduce(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint tid = gtid.x;
    float s = 0.0f;
    int c = 0;
    for (uint i = gid.x * 256u + tid; i < numBins; i += groupCount * 256u) {
        float L = BinsBuf[i];
        if (L > AUTOEXP_EPS) {
            s += log2(L);
            c += 1;
        }
    }
    gsSums[tid] = s;
    gsCounts[tid] = c;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            gsSums[tid] += gsSums[tid + stride];
            gsCounts[tid] += gsCounts[tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u) {
        SumsBuf[gid.x] = gsSums[0];
        CountsBuf[gid.x] = gsCounts[0];
    }
}

[numthreads(256, 1, 1)]
void cs_reduce_final(uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    float s = 0.0f;
    int c = 0;
    for (uint i = tid; i < groupCount; i += 256u) {
        s += SumsBuf[i];
        c += CountsBuf[i];
    }
    gsSums[tid] = s;
    gsCounts[tid] = c;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            gsSums[tid] += gsSums[tid + stride];
            gsCounts[tid] += gsCounts[tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u) {
        float prev = (smoothingWeight < 1.0f) ? ExposureOut[0] : 1.0f;
        float val = (gsCounts[0] > 0) ? (AUTOEXP_KEY / exp2(gsSums[0] / float(gsCounts[0]))) : prev;
        if (!(val > 0.0f && val <= OIDN_FLT_MAX))
            val = prev;
        if (smoothingWeight < 1.0f)
            val = 1.0f / (smoothingWeight / val + (1.0f - smoothingWeight) / prev);
        ExposureOut[0] = val;
    }
}
