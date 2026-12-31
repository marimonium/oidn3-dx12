// Common OIDN 3 math helpers for HLSL (SM 6.6+ and SM 6.10 LinAlg)
#pragma once

static const float OIDN_HLF_MAX = 65504.0f;
static const float OIDN_FLT_MAX = 3.402823466e+38f;
static const float OIDN_FLT_MIN = 1.175494351e-38f;

// PU transfer function constants (core/color.h)
static const float PU_A  =  1.41283765e+03f;
static const float PU_B  =  1.64593172e+00f;
static const float PU_C  =  4.31384981e-01f;
static const float PU_D  = -2.94139609e-03f;
static const float PU_E  =  1.92653254e-01f;
static const float PU_F  =  6.26026094e-03f;
static const float PU_G  =  9.98620152e-01f;
static const float PU_Y0 =  1.57945760e-06f;
static const float PU_Y1 =  3.22087631e-02f;

float nanToZero(float x) {
    return isnan(x) ? 0.0f : x;
}

float3 nanToZero3(float3 v) {
    return float3(nanToZero(v.x), nanToZero(v.y), nanToZero(v.z));
}

float puForwardRaw(float y) {
    if (y <= PU_Y0)
        return PU_A * y;
    else if (y <= PU_Y1)
        return PU_B * pow(y, PU_C) + PU_D;
    else
        return PU_E * log(y + PU_F) + PU_G;
}

float3 puForwardNorm(float3 y, float normScale) {
    return float3(puForwardRaw(y.x), puForwardRaw(y.y), puForwardRaw(y.z)) * normScale;
}

float oidnSigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

float oidnLuminance(float3 c) {
    return 0.212671f * c.x + 0.715160f * c.y + 0.072169f * c.z;
}

// Denormal-free E3M4 encoding (matches training/quantization.py FloatQuant(3, 4, 2) bit-exactly)
// Input v is already scaled by 1/step_size (32.0), folded into fe_conv.scale and fe_conv.bias.
// Uses IEEE-754 exponent extraction instead of log2() and 1/pow2 division (100% bit-exact for all finite floats).
uint floatToE3M4Byte(float v) {
    float mag = min(abs(v), 1984.0f);
    int rawExp = int((asuint(mag) >> 23) & 0xFFu) - 131;
    uint shift = uint(clamp(rawExp, 0, 6));
    float invPow2 = asfloat((127u - shift) << 23);
    uint code = (shift << 4) + uint(round(mag * invPow2));
    uint signBit = (v < 0.0f) ? 0x80u : 0u;
    return (code & 0x7Fu) | signBit;
}

// Denormal-free E3M4 decoding (matches training/quantization.py FloatQuant.dequantize bit-exactly)
float e3m4ByteToFloat(uint byteCode) {
    uint expBits = (byteCode >> 4) & 7u;
    uint mantBits = byteCode & 15u;
    uint mag = (expBits > 0u) ? ((16u + mantBits) << (expBits - 1u)) : mantBits;
    float x = float(mag) * (1.0f / 32.0f);
    return ((byteCode & 0x80u) != 0u) ? -x : x;
}

// Round float to exact FP16 value (matching OIDN 3 OutputFilter L0)
float roundToHalf(float x) {
    return f16tof32(f32tof16(x));
}

// Pack/unpack 4 exact FP16 channels in 8 bytes (uint2) — bit-exact with roundToHalf4!
uint2 packHalf4(float4 v) {
    return uint2(f32tof16(v.x) | (f32tof16(v.y) << 16),
                 f32tof16(v.z) | (f32tof16(v.w) << 16));
}

float4 unpackHalf4(uint2 p) {
    return float4(f16tof32(p.x), f16tof32(p.x >> 16),
                  f16tof32(p.y), f16tof32(p.y >> 16));
}

// Catmull-Rom 4-tap weights
void catmullRomWeights(float t, out float w[4]) {
    float t2 = t * t;
    w[0] = t * (-0.5f + t * (1.0f - 0.5f * t));
    w[1] = 1.0f + t2 * (-2.5f + 1.5f * t);
    w[2] = t * (0.5f + t * (2.0f - 1.5f * t));
    w[3] = t2 * (-0.5f + 0.5f * t);
}
