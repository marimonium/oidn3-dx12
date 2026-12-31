// OIDN 3 InputEmbed Fallback (SM 6.6)
// Exact same layout & math as embed_linalg.hlsl for GPUs without SM 6.10 driver.
#include "common.hlsli"

cbuffer EmbedCB : register(b0) {
    uint imgW;
    uint imgH;
    uint srcW;
    uint srcH;
    uint tileW;
    uint tileH;
    uint imgC;
    uint inCPadded;
    uint temporal;
    uint hasAlbedo;
    uint hasNormal;
    uint useAutoExp;
    float fixedExposure;
    float normScale;
    float jitterX;
    float jitterY;
    float invScaleX;
    float invScaleY;
    float upscaleX;
    float upscaleY;
    float motionScaleX;
    float motionScaleY;
    uint _pad0;
    uint _pad1;
};

StructuredBuffer<float>  InColor       : register(t0);
StructuredBuffer<float>  InAlbedo      : register(t1);
StructuredBuffer<float>  InNormal      : register(t2);
StructuredBuffer<float>  InSpecAlbedo  : register(t3);
StructuredBuffer<float>  InRoughness   : register(t4);
StructuredBuffer<float>  InMotionBack  : register(t5);
StructuredBuffer<float4> InDilatedMDS  : register(t6);
StructuredBuffer<float4> InHistOutput  : register(t7);
StructuredBuffer<float4> InHistHidden  : register(t8);
StructuredBuffer<float>  InAutoExp     : register(t9);
ByteAddressBuffer        WeightA       : register(t10); // [inCPadded][64] F16 RowMajor
StructuredBuffer<float>  BiasA         : register(t11); // [64] F32
ByteAddressBuffer        WeightB       : register(t12); // [64][32] F16 RowMajor
StructuredBuffer<float>  BiasB         : register(t13); // [32] F32

RWByteAddressBuffer        OutEmbed      : register(u0); // [tileH/2][tileW/2][128] U8 HWC
RWStructuredBuffer<float4> OutWarpedPrev : register(u1);
RWStructuredBuffer<float4> OutWarpedHid  : register(u2);

float3 loadColor3(int h, int w) {
    uint base = (uint(h) * srcW + uint(w)) * imgC;
    float r = InColor[base];
    float g = (imgC > 1u) ? InColor[base + 1u] : r;
    float b = (imgC > 2u) ? InColor[base + 2u] : g;
    return float3(r, g, b);
}

float3 loadRGB(StructuredBuffer<float> buf, int h, int w) {
    uint base = (uint(h) * srcW + uint(w)) * 3u;
    return float3(buf[base], buf[base + 1u], buf[base + 2u]);
}

float loadF16(ByteAddressBuffer buf, uint elemIdx) {
    uint word = buf.Load((elemIdx >> 1) * 4u);
    uint halfBits = ((elemIdx & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16);
    return f16tof32(halfBits);
}

void evalFullResPixel(uint hDst, uint wDst, float exposureScale, out uint outBytes[32]) {
    float x[32];
    [unroll]
    for (uint k = 0; k < 32u; ++k) x[k] = 0.0f;

    if (hDst < imgH && wDst < imgW) {
        if (temporal == 0u) {
            float3 col = clamp(nanToZero3(loadColor3(int(hDst), int(wDst)) * exposureScale), 0.0f, OIDN_FLT_MAX);
            col = puForwardNorm(col, normScale);
            x[0] = roundToHalf(col.x); x[1] = roundToHalf(col.y); x[2] = roundToHalf(col.z);
            uint ch = 3u;
            if (hasAlbedo != 0u) {
                float3 alb = clamp(nanToZero3(loadRGB(InAlbedo, int(hDst), int(wDst))), 0.0f, 1.0f);
                x[ch+0] = roundToHalf(alb.x); x[ch+1] = roundToHalf(alb.y); x[ch+2] = roundToHalf(alb.z);
                ch += 3u;
            }
            if (hasNormal != 0u) {
                float3 nrm = clamp(nanToZero3(loadRGB(InNormal, int(hDst), int(wDst))), -1.0f, 1.0f) * 0.5f + 0.5f;
                x[ch+0] = roundToHalf(nrm.x); x[ch+1] = roundToHalf(nrm.y); x[ch+2] = roundToHalf(nrm.z);
            }
        } else {
            float wSrcF = (float(wDst) + 0.5f) * invScaleX + jitterX;
            float hSrcF = (float(hDst) + 0.5f) * invScaleY + jitterY;
            float wSrcFl = floor(wSrcF);
            float hSrcFl = floor(hSrcF);
            int wSrc = clamp(int(wSrcFl), 0, int(srcW) - 1);
            int hSrc = clamp(int(hSrcFl), 0, int(srcH) - 1);

            float3 col = puForwardNorm(clamp(nanToZero3(loadColor3(hSrc, wSrc) * exposureScale), 0.0f, OIDN_FLT_MAX), normScale);
            float3 dalb = clamp(nanToZero3(loadRGB(InAlbedo, hSrc, wSrc)), 0.0f, 1.0f);
            float3 salb = clamp(nanToZero3(loadRGB(InSpecAlbedo, hSrc, wSrc)), 0.0f, 1.0f);
            float3 nrm  = clamp(nanToZero3(loadRGB(InNormal, hSrc, wSrc)), -1.0f, 1.0f) * 0.5f + 0.5f;
            float  rgh  = clamp(nanToZero(InRoughness[uint(hSrc) * srcW + uint(wSrc)]), 0.0f, 1.0f);

            float4 mds = InDilatedMDS[uint(hSrc) * srcW + uint(wSrc)];
            uint mvIdx = (uint(hSrc) * srcW + uint(wSrc)) * 3u;
            float rawMx = clamp(nanToZero(InMotionBack[mvIdx + 0u] * motionScaleX), -OIDN_HLF_MAX, OIDN_HLF_MAX);
            float rawMy = clamp(nanToZero(InMotionBack[mvIdx + 1u] * motionScaleY), -OIDN_HLF_MAX, OIDN_HLF_MAX);
            float spX = rawMx * upscaleX;
            float spY = rawMy * upscaleY;
            float speed = sqrt(spX * spX + spY * spY);

            float wPrev = float(wDst) + mds.x * upscaleX;
            float hPrev = float(hDst) + mds.y * upscaleY;
            float wPF = floor(wPrev);
            float hPF = floor(hPrev);
            int wFl = int(wPF);
            int hFl = int(hPF);
            float ww[4], hw[4];
            catmullRomWeights(wPrev - wPF, ww);
            catmullRomWeights(hPrev - hPF, hw);

            float4 sumOut = 0.0f, minOut = 0.0f, maxOut = 0.0f;
            float4 sumHid = 0.0f, minHid = 0.0f, maxHid = 0.0f;
            [unroll]
            for (int kh = 0; kh < 4; ++kh) {
                int ty = hFl + kh - 1;
                bool yIn = (ty >= 0 && ty < int(imgH));
                float wy = yIn ? hw[kh] : 0.0f;
                [unroll]
                for (int kw = 0; kw < 4; ++kw) {
                    int tx = wFl + kw - 1;
                    bool inside = yIn && (tx >= 0 && tx < int(imgW));
                    float wt = inside ? (ww[kw] * wy) : 0.0f;
                    float4 vOut = inside ? InHistOutput[uint(ty) * imgW + uint(tx)] : float4(0,0,0,0);
                    float4 vHid = inside ? InHistHidden[uint(ty) * imgW + uint(tx)] : float4(0,0,0,0);
                    sumOut += vOut * wt;
                    sumHid += vHid * wt;
                    bool inner = (kh == 1 || kh == 2) && (kw == 1 || kw == 2);
                    if (kh == 1 && kw == 1) {
                        minOut = maxOut = vOut;
                        minHid = maxHid = vHid;
                    } else if (inner) {
                        minOut = min(minOut, vOut); maxOut = max(maxOut, vOut);
                        minHid = min(minHid, vHid); maxHid = max(maxHid, vHid);
                    }
                }
            }
            sumOut = clamp(sumOut, minOut, maxOut);
            sumHid = clamp(sumHid, minHid, maxHid);

            uint pixIdx = hDst * imgW + wDst;
            OutWarpedPrev[pixIdx] = float4(roundToHalf(sumOut.x), roundToHalf(sumOut.y), roundToHalf(sumOut.z), roundToHalf(sumOut.w));
            OutWarpedHid[pixIdx]  = float4(roundToHalf(sumHid.x), roundToHalf(sumHid.y), roundToHalf(sumHid.z), roundToHalf(sumHid.w));

            float3 pOut3 = float3(sumOut.x, (imgC > 1u) ? sumOut.y : sumOut.x, (imgC > 2u) ? sumOut.z : ((imgC > 1u) ? sumOut.y : sumOut.x));
            pOut3 = puForwardNorm(clamp(nanToZero3(pOut3 * exposureScale), 0.0f, OIDN_FLT_MAX), normScale);

            x[ 0] = roundToHalf(col.x);  x[ 1] = roundToHalf(col.y);  x[ 2] = roundToHalf(col.z);
            x[ 3] = roundToHalf(dalb.x); x[ 4] = roundToHalf(dalb.y); x[ 5] = roundToHalf(dalb.z);
            x[ 6] = roundToHalf(salb.x); x[ 7] = roundToHalf(salb.y); x[ 8] = roundToHalf(salb.z);
            x[ 9] = roundToHalf(nrm.x);  x[10] = roundToHalf(nrm.y);  x[11] = roundToHalf(nrm.z);
            x[12] = roundToHalf(rgh);
            x[13] = roundToHalf(mds.z);
            x[14] = roundToHalf(mds.w);
            x[15] = roundToHalf(wSrcF - wSrcFl);
            x[16] = roundToHalf(hSrcF - hSrcFl);
            x[17] = roundToHalf(saturate(speed));
            x[18] = roundToHalf(saturate(speed * (1.0f / 64.0f)));
            x[19] = roundToHalf(pOut3.x); x[20] = roundToHalf(pOut3.y); x[21] = roundToHalf(pOut3.z);
            x[22] = roundToHalf(sumHid.x); x[23] = roundToHalf(sumHid.y);
            x[24] = roundToHalf(sumHid.z); x[25] = roundToHalf(sumHid.w);
        }
    }

    float mid[64];
    for (uint o = 0u; o < 64u; ++o) {
        float acc = BiasA[o];
        for (uint ic = 0u; ic < inCPadded; ++ic)
            acc += x[ic] * loadF16(WeightA, ic * 64u + o);
        mid[o] = roundToHalf(max(acc, 0.0f));
    }

    for (uint o = 0u; o < 32u; ++o) {
        float acc = BiasB[o];
        for (uint ic = 0u; ic < 64u; ++ic)
            acc += mid[ic] * loadF16(WeightB, ic * 32u + o);
        outBytes[o] = uint(clamp(round(acc), 0.0f, 255.0f));
    }
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint wh = dtid.x;
    uint hh = dtid.y;
    uint halfW = tileW >> 1;
    uint halfH = tileH >> 1;
    if (wh >= halfW || hh >= halfH) return;

    float exposureScale = (useAutoExp != 0u) ? InAutoExp[0] : fixedExposure;

    uint b00[32], b01[32], b10[32], b11[32];
    evalFullResPixel(hh * 2u + 0u, wh * 2u + 0u, exposureScale, b00);
    evalFullResPixel(hh * 2u + 0u, wh * 2u + 1u, exposureScale, b01);
    evalFullResPixel(hh * 2u + 1u, wh * 2u + 0u, exposureScale, b10);
    evalFullResPixel(hh * 2u + 1u, wh * 2u + 1u, exposureScale, b11);

    uint baseByte = (hh * halfW + wh) * 128u;
    for (uint ch = 0u; ch < 32u; ++ch) {
        uint packed = b00[ch] | (b01[ch] << 8) | (b10[ch] << 16) | (b11[ch] << 24);
        OutEmbed.Store(baseByte + ch * 4u, packed);
    }
}
