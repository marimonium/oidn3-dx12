// OIDN 3 Temporal Disocclusion + Depth Dilation (SM 6.6)
// Matches devices/sycl/sycl_disocclusion.h
#include "common.hlsli"

cbuffer DisocclusionCB : register(b0) {
    uint srcW;
    uint srcH;
    uint hwDepth;
    uint _pad0;
    float jitterX;
    float jitterY;
    float prevJitterX;
    float prevJitterY;
    float motionScaleX;
    float motionScaleY;
    float disoccThreshold;
    float depthM22;
    float depthM32;
    float3 _pad1;
};

StructuredBuffer<float> MotionBack : register(t0);       // [srcH][srcW][3]
StructuredBuffer<float> DepthIn : register(t1);          // [srcH][srcW][1]
StructuredBuffer<float> DilatedDepthPrev : register(t2); // [srcH][srcW]

RWStructuredBuffer<float4> DilatedMotionDisoccSlope : register(u0); // [srcH][srcW] (mx, my, disocc, slope)
RWStructuredBuffer<float> DilatedDepthCurr : register(u1);          // [srcH][srcW]

float loadLinearDepth(int h, int w) {
    int ch = clamp(h, 0, int(srcH) - 1);
    int cw = clamp(w, 0, int(srcW) - 1);
    float d = DepthIn[uint(ch) * srcW + uint(cw)];
    if (hwDepth != 0u) {
        if (isnan(d)) return OIDN_FLT_MAX;
        d = depthM32 / (saturate(d) - depthM22);
    }
    if (!(d > 0.0f && d < OIDN_FLT_MAX))
        return OIDN_FLT_MAX;
    return d;
}

float3 loadMotion(int h, int w) {
    int ch = clamp(h, 0, int(srcH) - 1);
    int cw = clamp(w, 0, int(srcW) - 1);
    uint idx = (uint(ch) * srcW + uint(cw)) * 3u;
    float mx = clamp(nanToZero(MotionBack[idx + 0u] * motionScaleX), -OIDN_HLF_MAX, OIDN_HLF_MAX);
    float my = clamp(nanToZero(MotionBack[idx + 1u] * motionScaleY), -OIDN_HLF_MAX, OIDN_HLF_MAX);
    float mz = clamp(nanToZero(MotionBack[idx + 2u]), -OIDN_FLT_MAX, OIDN_FLT_MAX);
    return float3(mx, my, mz);
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint w = dtid.x;
    uint h = dtid.y;
    if (w >= srcW || h >= srcH) return;

    static const int2 offsets[9] = {
        int2(0, 0),
        int2(-1, -1), int2(0, -1), int2(1, -1),
        int2(-1,  0),              int2(1,  0),
        int2(-1,  1), int2(0,  1), int2(1,  1)
    };

    float rawDepth = loadLinearDepth(int(h), int(w));
    float3 m0 = loadMotion(int(h), int(w));
    float dilatedDepth = rawDepth;
    float dilatedDepthCur = rawDepth + m0.z;
    float mx = m0.x;
    float my = m0.y;

    [unroll]
    for (int k = 1; k < 9; ++k) {
        int nh = int(h) + offsets[k].y;
        int nw = int(w) + offsets[k].x;
        float d = loadLinearDepth(nh, nw);
        float3 mk = loadMotion(nh, nw);
        float dCur = d + mk.z;
        if (d < dilatedDepth) {
            dilatedDepth = d;
            mx = mk.x;
            my = mk.y;
        }
        if (dCur < dilatedDepthCur) {
            dilatedDepthCur = dCur;
        }
    }
    dilatedDepthCur = min(dilatedDepthCur, OIDN_FLT_MAX);

    float depthSlope = (rawDepth - dilatedDepth) / max(rawDepth, OIDN_FLT_MIN);

    float x = float(w) + (mx + (prevJitterX - jitterX));
    float y = float(h) + (my + (prevJitterY - jitterY));
    float xf = floor(x);
    float yf = floor(y);
    float fx = x - xf;
    float fy = y - yf;
    int x0 = int(xf);
    int y0 = int(yf);
    float wx[2] = { 1.0f - fx, fx };
    float wy[2] = { 1.0f - fy, fy };

    float disocc = 0.0f;
    [unroll]
    for (int iy = 0; iy < 2; ++iy) {
        [unroll]
        for (int ix = 0; ix < 2; ++ix) {
            int tx = x0 + ix;
            int ty = y0 + iy;
            float tap = 0.0f;
            if (tx >= 0 && tx < int(srcW) && ty >= 0 && ty < int(srcH)) {
                float prev = DilatedDepthPrev[uint(ty) * srcW + uint(tx)];
                float q = (dilatedDepthCur - prev) / max(prev, 1e-7f);
                if (abs(q) < disoccThreshold)
                    tap = 1.0f;
            }
            disocc += tap * (wx[ix] * wy[iy]);
        }
    }
    disocc = max(disocc, 0.0f);

    uint outIdx = h * srcW + w;
    // Match FP16 storage precision of OIDN 3 dilatedMotionDisoccSlope
    DilatedMotionDisoccSlope[outIdx] = float4(
        roundToHalf(mx), roundToHalf(my), roundToHalf(disocc), roundToHalf(depthSlope));
    DilatedDepthCurr[outIdx] = dilatedDepth;
}
