// ACES Filmic Tone Mapping + Split-Screen / AOV Visualization Pass (SM 6.6)
// Renders linear HDR denoised/noisy buffers or G-Buffer AOVs directly to an RGBA8 display texture.

cbuffer PresentCB : register(b0) {
    uint  outW;
    uint  outH;
    uint  srcW;
    uint  srcH;
    uint  viewMode;   // 0=Denoised (or Split), 1=Noisy, 2=Albedo, 3=Normal, 4=Roughness/Depth, 5=Motion
    uint  splitMode;  // 1 = Split screen (left: Noisy, right: Denoised) when viewMode==0
    float exposure;
    float splitRatio; // [0..1]
};

StructuredBuffer<float> InDenoised : register(t0); // [outH][outW][3]
StructuredBuffer<float> InNoisy    : register(t1); // [srcH][srcW][3]
StructuredBuffer<float> InAlbedo   : register(t2); // [srcH][srcW][3]
StructuredBuffer<float> InNormal   : register(t3); // [srcH][srcW][3]
StructuredBuffer<float> InRough    : register(t4); // [srcH][srcW][1]
StructuredBuffer<float> InDepth    : register(t5); // [srcH][srcW][1]
StructuredBuffer<float> InMotion   : register(t6); // [srcH][srcW][3]

RWTexture2D<unorm float4> OutDisplay : register(u0);

float3 acesFilm(float3 x) {
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float3 linearToSrgb(float3 c) {
    c = saturate(c);
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, 1e-6f), 1.0f / 2.4f) - 0.055f;
    return lerp(lo, hi, step(0.0031308f, c));
}

float3 loadRGB(StructuredBuffer<float> buf, uint w, uint x, uint y) {
    uint base = (y * w + x) * 3u;
    return float3(buf[base + 0u], buf[base + 1u], buf[base + 2u]);
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint x = dtid.x;
    uint y = dtid.y;
    if (x >= outW || y >= outH) return;

    uint sx = min((x * srcW) / outW, srcW - 1u);
    uint sy = min((y * srcH) / outH, srcH - 1u);

    float3 srgb = float3(0, 0, 0);

    if (viewMode == 0u) {
        uint splitX = uint(splitRatio * float(outW));
        if (splitMode != 0u && abs(int(x) - int(splitX)) <= 1) {
            srgb = float3(1.0f, 1.0f, 1.0f);
        } else if (splitMode != 0u && x < splitX) {
            float3 hdr = max(loadRGB(InNoisy, srcW, sx, sy), 0.0f) * exposure;
            srgb = linearToSrgb(acesFilm(hdr));
        } else {
            float3 hdr = max(loadRGB(InDenoised, outW, x, y), 0.0f) * exposure;
            srgb = linearToSrgb(acesFilm(hdr));
        }
    } else if (viewMode == 1u) {
        float3 hdr = max(loadRGB(InNoisy, srcW, sx, sy), 0.0f) * exposure;
        srgb = linearToSrgb(acesFilm(hdr));
    } else if (viewMode == 2u) {
        srgb = linearToSrgb(saturate(loadRGB(InAlbedo, srcW, sx, sy)));
    } else if (viewMode == 3u) {
        float3 n = loadRGB(InNormal, srcW, sx, sy);
        srgb = saturate(n * 0.5f + 0.5f);
    } else if (viewMode == 4u) {
        float r = saturate(InRough[sy * srcW + sx]);
        float d = InDepth[sy * srcW + sx];
        float dVis = saturate(1.0f - d / 12.0f);
        srgb = float3(r, dVis, dVis);
    } else {
        float3 mv = loadRGB(InMotion, srcW, sx, sy);
        srgb = saturate(float3(abs(mv.x) * 0.08f, abs(mv.y) * 0.08f, abs(mv.z) * 2.0f));
    }

    OutDisplay[uint2(x, y)] = float4(srgb, 1.0f);
}
