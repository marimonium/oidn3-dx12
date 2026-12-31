// Real-Time Single-Dispatch DXR 1.1 RayQuery Path Tracer + OIDN 3 G-Buffer Generator (SM 6.6)
// Features:
//   - Configurable SPP (--spp / interactive +/-)
//   - Bounded VNDF Sampling for the Smith-GGX BRDF (Eto & Tokuyoshi, SIGGRAPH Asia 2023)
//     with height-correlated Smith G2 and one-sample diffuse/specular mixture MIS
//   - 2D Piecewise-Constant Equirectangular HDR IBL Importance Sampling (Marginal + Conditional CDF)
//     combined with BRDF sampling via Power-Heuristic MIS (zero double-counting!)
//   - Outputs in ONE Compute Dispatch:
//       u0: OutColor      [H][W][3] linear HDR noisy path-traced lighting
//       u1: OutAlbedo     [H][W][3] albedo (Spatial) / diffuse albedo (Temporal)
//       u2: OutSpecAlbedo [H][W][3] specular albedo / Fresnel F0 (Temporal)
//       u3: OutNormal     [H][W][3] world-space unit normal in [-1, 1]
//       u4: OutRoughness  [H][W][1] perceptual roughness in [0, 1]
//       u5: OutDepth      [H][W][1] linear view-space depth > 0
//       u6: OutMotion     [H][W][3] 2.5D backward motion vector (prevPx - currPx, prevPy - currPy, prevDepth - currDepth)

static const float PI = 3.14159265359f;

struct Vertex {
    float3 pos;
    float3 normal;
};

struct InstanceInfo {
    row_major float4x4 currWorld;
    row_major float4x4 prevWorld;
    float4   baseColorMetal; // rgb = baseColor, a = metallic
    float4   emissiveRough;  // rgb = emissive,  a = roughness
    uint     vbOffset;
    uint     ibOffset;
    uint     flags;          // bit 0 = floor checker pattern
    uint     _pad;
};

cbuffer PathTraceCB : register(b0) {
    row_major float4x4 currViewProj;
    row_major float4x4 prevViewProj;
    float3   camPos;
    float    tanHalfFov;
    float3   camRight;
    float    aspect;
    float3   camUp;
    uint     width;
    float3   camForward;
    uint     height;
    float3   prevCamPos;
    uint     frameIndex;
    float3   prevCamForward;
    uint     spp;
    float    jitterX;
    float    jitterY;
    uint     isTemporal;
    uint     maxBounces;
    float3   areaLightCenter;
    float    areaLightHalfX;
    float3   areaLightColor;
    float    areaLightHalfZ;
    float3   orbLightPos;
    float    orbLightRadius;
    float3   orbLightColor;
    float    animTime;
    uint     iblWidth;
    uint     iblHeight;
    uint     enableIbl;
    float    iblIntensity;
};

RaytracingAccelerationStructure SceneTLAS      : register(t0);
StructuredBuffer<Vertex>        Vertices       : register(t1);
StructuredBuffer<uint>          Indices        : register(t2);
StructuredBuffer<InstanceInfo>  Instances      : register(t3);
StructuredBuffer<float4>        IblEnv         : register(t4);
StructuredBuffer<float>         IblMarginalCdf : register(t5);
StructuredBuffer<float>         IblCondCdf     : register(t6);
StructuredBuffer<float>         IblPdf         : register(t7);

RWStructuredBuffer<float> OutColor      : register(u0);
RWStructuredBuffer<float> OutAlbedo     : register(u1);
RWStructuredBuffer<float> OutSpecAlbedo : register(u2);
RWStructuredBuffer<float> OutNormal     : register(u3);
RWStructuredBuffer<float> OutRoughness  : register(u4);
RWStructuredBuffer<float> OutDepth      : register(u5);
RWStructuredBuffer<float> OutMotion     : register(u6);

// PCG hash RNG
uint pcgNext(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint state) {
    return float(pcgNext(state)) * (1.0f / 4294967296.0f);
}

void buildOrthonormalBasis(float3 n, out float3 t, out float3 b) {
    float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float d = n.x * n.y * a;
    t = float3(1.0f + s * n.x * n.x * a, s * d, -s * n.x);
    b = float3(d, s + n.y * n.y * a, -n.y);
}

float3 sampleCosineHemisphereLocal(float u1, float u2) {
    float r = sqrt(u1);
    float phi = 2.0f * PI * u2;
    return float3(r * cos(phi), r * sin(phi), sqrt(max(0.0f, 1.0f - u1)));
}

float3 sampleCosineHemisphere(float3 n, float u1, float u2) {
    float3 loc = sampleCosineHemisphereLocal(u1, u2);
    float3 t, b;
    buildOrthonormalBasis(n, t, b);
    return normalize(t * loc.x + b * loc.y + n * loc.z);
}

float3 fresnelSchlick(float cosTheta, float3 F0) {
    float m = saturate(1.0f - cosTheta);
    float m2 = m * m;
    return F0 + (1.0f - F0) * (m2 * m2 * m);
}

float ggxD(float NoH, float alpha) {
    float a2 = alpha * alpha;
    float d = NoH * NoH * (a2 - 1.0f) + 1.0f;
    return a2 / max(PI * d * d, 1e-6f);
}

// Height-correlated Smith G2 masking-shadowing function for GGX
float smithG2HeightCorrelated(float NoV, float NoL, float alpha) {
    float a2 = alpha * alpha;
    float lenV = sqrt(a2 + (1.0f - a2) * NoV * NoV);
    float lenL = sqrt(a2 + (1.0f - a2) * NoL * NoL);
    return (2.0f * NoV * NoL) / max(NoL * lenV + NoV * lenL, 1e-6f);
}

// -----------------------------------------------------------------------------
// Bounded VNDF Sampling for the Smith-GGX BRDF
// Reference: Kenta Eto & Yusuke Tokuyoshi, SIGGRAPH Asia 2023 Technical Communications
// -----------------------------------------------------------------------------
float computeBoundedVndfK(float NoV, float alpha) {
    float a2 = alpha * alpha;
    float sinThetaV = sqrt(saturate(1.0f - NoV * NoV));
    float s = 1.0f + sinThetaV;
    float s2 = s * s;
    return (1.0f - a2) * s2 / max(s2 + a2 * NoV * NoV, 1e-6f);
}

float3 sampleGGXBoundedVNDF(float3 vLocal, float alpha, float u1, float u2) {
    // 1. Transform view vector to hemisphere configuration
    float3 vStd = normalize(float3(vLocal.xy * alpha, max(vLocal.z, 1e-5f)));

    // 2. Sample spherical cap bounded by [-k * vStd.z, 1] (eliminates below-horizon waste!)
    float k = computeBoundedVndfK(max(vLocal.z, 1e-5f), alpha);
    float b = vStd.z;
    float z = (1.0f - u2) * (1.0f + k * b) - k * b;
    float sinTheta = sqrt(saturate(1.0f - z * z));
    float phi = 2.0f * PI * u1;
    float3 c = float3(sinTheta * cos(phi), sinTheta * sin(phi), z);

    // 3. Compute halfway vector in ellipsoid space & reflect
    float3 hStd = c + vStd;
    float3 h = normalize(float3(hStd.xy * alpha, max(hStd.z, 1e-6f)));
    return reflect(-vLocal, h);
}

float evalGGXBoundedVndfPdf(float NoH, float NoV, float alpha) {
    float a2 = alpha * alpha;
    float ndf = ggxD(NoH, alpha);
    float k = computeBoundedVndfK(NoV, alpha);
    float lenV = sqrt(a2 + (1.0f - a2) * NoV * NoV);
    return ndf / max(2.0f * (k * NoV + lenV), 1e-6f);
}

float3 evalBrdf(float3 n, float3 v, float3 l, float3 diffAlbedo, float3 F0, float alpha) {
    float NoL = dot(n, l);
    float NoV = dot(n, v);
    if (NoL <= 0.0f || NoV <= 0.0f) return float3(0, 0, 0);
    float3 h = normalize(v + l);
    float NoH = max(dot(n, h), 0.0f);
    float VoH = max(dot(v, h), 0.0f);

    float3 F = fresnelSchlick(VoH, F0);
    float D  = ggxD(NoH, alpha);
    float G2 = smithG2HeightCorrelated(NoV, NoL, alpha);
    float3 spec = (D * G2 * F) / max(4.0f * NoL * NoV, 1e-5f);
    float3 diff = (1.0f - F) * diffAlbedo * (1.0f / PI);
    return diff + spec;
}

float computeSpecProb(float3 diffAlbedo, float3 specAlbedo) {
    float diffLum = dot(diffAlbedo, float3(0.2126f, 0.7152f, 0.0722f));
    float specLum = dot(specAlbedo, float3(0.2126f, 0.7152f, 0.0722f));
    return clamp(specLum / max(diffLum + specLum, 1e-4f), 0.1f, 0.95f);
}

float evalBrdfPdf(float3 n, float3 v, float3 l, float specProb, float alpha) {
    float NoL = dot(n, l);
    float NoV = dot(n, v);
    if (NoL <= 0.0f || NoV <= 0.0f) return 0.0f;
    float3 h = normalize(v + l);
    float NoH = max(dot(n, h), 0.0f);
    float pdfSpec = evalGGXBoundedVndfPdf(NoH, NoV, alpha);
    float pdfDiff = NoL * (1.0f / PI);
    return specProb * pdfSpec + (1.0f - specProb) * pdfDiff;
}

float powerHeuristic(float pdfA, float pdfB) {
    float a2 = pdfA * pdfA;
    float b2 = pdfB * pdfB;
    return a2 / max(a2 + b2, 1e-12f);
}

// -----------------------------------------------------------------------------
// 2D Equirectangular HDR IBL Lookup & Piecewise-Constant CDF Importance Sampling
// -----------------------------------------------------------------------------
void evalIbl(float3 dir, out float3 radiance, out float pdf) {
    if (enableIbl == 0u || iblWidth == 0u || iblHeight == 0u) {
        radiance = float3(0.0f, 0.0f, 0.0f);
        pdf = 0.0f;
        return;
    }
    float theta = acos(clamp(dir.y, -1.0f, 1.0f));
    float phi = atan2(dir.z, dir.x);
    if (phi < 0.0f) phi += 2.0f * PI;
    float u = phi * (0.5f / PI);
    float v = theta * (1.0f / PI);
    uint x = min(uint(floor(u * float(iblWidth))),  iblWidth  - 1u);
    uint y = min(uint(floor(v * float(iblHeight))), iblHeight - 1u);
    uint idx = y * iblWidth + x;
    radiance = IblEnv[idx].rgb * iblIntensity;
    pdf = IblPdf[idx];
}

void sampleIbl(float u1, float u2, out float3 dir, out float3 radiance, out float pdf) {
    // 1. Binary search marginal CDF for row y
    uint lo = 0u, hi = iblHeight - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (IblMarginalCdf[mid] < u1) lo = mid + 1u;
        else hi = mid;
    }
    uint y = lo;
    float prevMarg = (y > 0u) ? IblMarginalCdf[y - 1u] : 0.0f;
    float margSpan = max(IblMarginalCdf[y] - prevMarg, 1e-6f);
    float fracV = saturate((u1 - prevMarg) / margSpan);

    // 2. Binary search conditional CDF for column x in row y
    uint rowBase = y * iblWidth;
    lo = 0u;
    hi = iblWidth - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (IblCondCdf[rowBase + mid] < u2) lo = mid + 1u;
        else hi = mid;
    }
    uint x = lo;
    float prevCond = (x > 0u) ? IblCondCdf[rowBase + x - 1u] : 0.0f;
    float condSpan = max(IblCondCdf[rowBase + x] - prevCond, 1e-6f);
    float fracU = saturate((u2 - prevCond) / condSpan);

    float u = (float(x) + fracU) / float(iblWidth);
    float v = (float(y) + fracV) / float(iblHeight);
    float phi = u * 2.0f * PI;
    float theta = v * PI;
    float sinT = sin(theta);
    dir = normalize(float3(sinT * cos(phi), cos(theta), sinT * sin(phi)));

    uint idx = rowBase + x;
    radiance = IblEnv[idx].rgb * iblIntensity;
    pdf = IblPdf[idx];
}

bool traceShadowRay(float3 origin, float3 dir, float maxDist) {
    RayDesc shadowRay;
    shadowRay.Origin    = origin;
    shadowRay.Direction = dir;
    shadowRay.TMin      = 1e-3f;
    shadowRay.TMax      = max(maxDist - 2e-3f, 1e-3f);

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER> sq;
    sq.TraceRayInline(SceneTLAS, RAY_FLAG_NONE, 0xFF, shadowRay);
    while (sq.Proceed()) {
        if (sq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            sq.CommitNonOpaqueTriangleHit();
    }
    return (sq.CommittedStatus() == COMMITTED_NOTHING);
}

struct HitSurface {
    bool   hit;
    float3 posWorld;
    float3 posPrevWorld;
    float3 normalWorld;
    float3 baseColor;
    float3 diffAlbedo;
    float3 specAlbedo;
    float3 emissive;
    float  roughness;
    float  metallic;
};

HitSurface traceClosestHit(float3 origin, float3 dir) {
    HitSurface surf;
    surf.hit = false;
    surf.posWorld = float3(0, 0, 0);
    surf.posPrevWorld = float3(0, 0, 0);
    surf.normalWorld = float3(0, 0, 0);
    surf.baseColor = float3(0, 0, 0);
    surf.diffAlbedo = float3(0, 0, 0);
    surf.specAlbedo = float3(0, 0, 0);
    surf.emissive = float3(0, 0, 0);
    surf.roughness = 1.0f;
    surf.metallic = 0.0f;

    RayDesc ray;
    ray.Origin    = origin;
    ray.Direction = dir;
    ray.TMin      = 1e-3f;
    ray.TMax      = 1e4f;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(SceneTLAS, RAY_FLAG_NONE, 0xFF, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            q.CommitNonOpaqueTriangleHit();
    }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return surf;
    }

    uint instId  = q.CommittedInstanceID();
    uint primIdx = q.CommittedPrimitiveIndex();
    float2 bary  = q.CommittedTriangleBarycentrics();
    float b0 = 1.0f - bary.x - bary.y;
    float b1 = bary.x;
    float b2 = bary.y;

    InstanceInfo inst = Instances[instId];
    uint i0 = Indices[inst.ibOffset + primIdx * 3u + 0u];
    uint i1 = Indices[inst.ibOffset + primIdx * 3u + 1u];
    uint i2 = Indices[inst.ibOffset + primIdx * 3u + 2u];
    Vertex v0 = Vertices[inst.vbOffset + i0];
    Vertex v1 = Vertices[inst.vbOffset + i1];
    Vertex v2 = Vertices[inst.vbOffset + i2];

    float3 pLocal = v0.pos * b0 + v1.pos * b1 + v2.pos * b2;
    float3 nLocal = normalize(v0.normal * b0 + v1.normal * b1 + v2.normal * b2);

    float3 pWorld     = mul(float4(pLocal, 1.0f), inst.currWorld).xyz;
    float3 pPrevWorld = mul(float4(pLocal, 1.0f), inst.prevWorld).xyz;
    float3 nWorld     = normalize(mul(nLocal, (float3x3)inst.currWorld));
    if (dot(nWorld, -dir) < 0.0f) nWorld = -nWorld;

    float3 baseCol = inst.baseColorMetal.rgb;
    float  metal   = inst.baseColorMetal.a;
    float  rough   = max(inst.emissiveRough.a, 0.05f);

    if ((inst.flags & 1u) != 0u) {
        int cx = int(floor(pLocal.x * 2.5f));
        int cz = int(floor(pLocal.z * 2.5f));
        float checker = (((cx + cz) & 1) == 0) ? 1.0f : 0.72f;
        baseCol *= checker;
    }

    surf.hit          = true;
    surf.posWorld     = pWorld;
    surf.posPrevWorld = pPrevWorld;
    surf.normalWorld  = nWorld;
    surf.baseColor    = baseCol;
    surf.metallic     = metal;
    surf.diffAlbedo   = baseCol * (1.0f - metal);
    surf.specAlbedo   = lerp(float3(0.04f, 0.04f, 0.04f), baseCol, metal);
    surf.emissive     = inst.emissiveRough.rgb;
    surf.roughness    = rough;
    return surf;
}

float2 projectToPixel(float3 pWorld, row_major float4x4 vp) {
    float4 clip = mul(float4(pWorld, 1.0f), vp);
    float invW = (abs(clip.w) > 1e-6f) ? (1.0f / clip.w) : 0.0f;
    float ndcX = clip.x * invW;
    float ndcY = clip.y * invW;
    return float2((ndcX * 0.5f + 0.5f) * float(width),
                  (0.5f - ndcY * 0.5f) * float(height));
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint px = dtid.x;
    uint py = dtid.y;
    if (px >= width || py >= height) return;

    uint pixIdx = py * width + px;
    uint rng = (px * 1973u) ^ (py * 9277u) ^ (frameIndex * 26699u + 911u);
    pcgNext(rng);

    // Primary ray uses exact OIDN 3 sub-pixel jitter convention:
    // sample position is (px + 0.5 - jitterX, py + 0.5 - jitterY)
    float uPx = float(px) + 0.5f - jitterX;
    float vPx = float(py) + 0.5f - jitterY;
    float ndcX = (uPx / float(width)) * 2.0f - 1.0f;
    float ndcY = 1.0f - (vPx / float(height)) * 2.0f;
    float3 primaryDir = normalize(camForward + camRight * (ndcX * aspect * tanHalfFov) + camUp * (ndcY * tanHalfFov));

    // Primary hit -> G-Buffer & 2.5D motion vector
    HitSurface firstHit = traceClosestHit(camPos, primaryDir);

    float3 outAlb     = float3(0, 0, 0);
    float3 outSpecAlb = float3(0, 0, 0);
    float3 outNrm     = float3(0, 0, 0);
    float  outRough   = 1.0f;
    float  outDepth   = 1e4f;
    float3 outMotion  = float3(0, 0, 0);
    float3 totalRad   = float3(0, 0, 0);

    if (!firstHit.hit) {
        float iblPdf0 = 0.0f;
        evalIbl(primaryDir, totalRad, iblPdf0);
        outAlb   = saturate(totalRad);
        outNrm   = -primaryDir;
        outDepth = 1e4f;
    } else {
        outAlb     = (isTemporal != 0u) ? firstHit.diffAlbedo : firstHit.baseColor;
        outSpecAlb = firstHit.specAlbedo;
        outNrm     = firstHit.normalWorld;
        outRough   = firstHit.roughness;

        float currDepth = max(dot(firstHit.posWorld - camPos, camForward), 1e-4f);
        float prevDepth = max(dot(firstHit.posPrevWorld - prevCamPos, prevCamForward), 1e-4f);
        outDepth = currDepth;

        float2 currScreen = projectToPixel(firstHit.posWorld, currViewProj);
        float2 prevScreen = projectToPixel(firstHit.posPrevWorld, prevViewProj);
        outMotion = float3(prevScreen.x - currScreen.x, prevScreen.y - currScreen.y, prevDepth - currDepth);

        const uint numSamples = max(spp, 1u);
        for (uint s = 0u; s < numSamples; ++s) {
            HitSurface hit = firstHit;
            float3 rayDir = primaryDir;
            float3 throughput = float3(1.0f, 1.0f, 1.0f);
            float3 radiance = float3(0.0f, 0.0f, 0.0f);

            for (uint bounce = 0u; bounce < maxBounces; ++bounce) {
                if (bounce == 0u && any(hit.emissive > 0.0f)) {
                    radiance += throughput * hit.emissive;
                    break;
                }

                float3 n = hit.normalWorld;
                float3 v = -rayDir;
                float  alpha = max(hit.roughness * hit.roughness, 0.0025f);
                float  specProb = computeSpecProb(hit.diffAlbedo, hit.specAlbedo);
                float3 shadowOrig = hit.posWorld + n * 2e-3f;

                // 1) NEE: Overhead floating studio area light
                {
                    float lx = (rand01(rng) * 2.0f - 1.0f) * areaLightHalfX;
                    float lz = (rand01(rng) * 2.0f - 1.0f) * areaLightHalfZ;
                    float3 lightPos = areaLightCenter + float3(lx, -0.01f, lz);
                    float3 toLight = lightPos - shadowOrig;
                    float dist2 = dot(toLight, toLight);
                    float dist = sqrt(max(dist2, 1e-6f));
                    float3 l = toLight / dist;
                    float NoL = dot(n, l);
                    float lightCos = max(dot(float3(0.0f, -1.0f, 0.0f), -l), 0.0f);
                    if (NoL > 0.0f && lightCos > 0.0f) {
                        if (traceShadowRay(shadowOrig, l, dist)) {
                            float area = (2.0f * areaLightHalfX) * (2.0f * areaLightHalfZ);
                            float3 brdf = evalBrdf(n, v, l, hit.diffAlbedo, hit.specAlbedo, alpha);
                            float3 contrib = throughput * brdf * areaLightColor * (NoL * lightCos * area / max(dist2, 0.05f));
                            radiance += min(contrib, float3(25.0f, 25.0f, 25.0f));
                        }
                    }
                }

                // 2) NEE: Orbiting accent emissive orb light
                {
                    float3 toOrb = orbLightPos - shadowOrig;
                    float dist2 = dot(toOrb, toOrb);
                    float dist = sqrt(max(dist2, 1e-6f));
                    float3 lDir = toOrb / dist;
                    float3 jitterOff = sampleCosineHemisphere(-lDir, rand01(rng), rand01(rng)) * (orbLightRadius * 0.9f);
                    float3 orbSample = orbLightPos + jitterOff;
                    float3 toSample = orbSample - shadowOrig;
                    float sDist2 = dot(toSample, toSample);
                    float sDist = sqrt(max(sDist2, 1e-6f));
                    float3 l = toSample / sDist;
                    float NoL = dot(n, l);
                    if (NoL > 0.0f && sDist > orbLightRadius) {
                        if (traceShadowRay(shadowOrig, l, sDist - orbLightRadius * 0.15f)) {
                            float area = 2.0f * PI * orbLightRadius * orbLightRadius;
                            float3 brdf = evalBrdf(n, v, l, hit.diffAlbedo, hit.specAlbedo, alpha);
                            float3 contrib = throughput * brdf * orbLightColor * (NoL * area / max(sDist2, 0.04f));
                            radiance += min(contrib, float3(25.0f, 25.0f, 25.0f));
                        }
                    }
                }

                // 3) NEE: Equirectangular HDR IBL Importance Sampling + Power-Heuristic MIS
                if (enableIbl != 0u && iblWidth > 0u && iblHeight > 0u) {
                    float3 iblDir, iblRad;
                    float pdfIbl;
                    sampleIbl(rand01(rng), rand01(rng), iblDir, iblRad, pdfIbl);
                    float NoL = dot(n, iblDir);
                    if (NoL > 0.0f && pdfIbl > 1e-6f) {
                        if (traceShadowRay(shadowOrig, iblDir, 1e4f)) {
                            float3 brdf = evalBrdf(n, v, iblDir, hit.diffAlbedo, hit.specAlbedo, alpha);
                            float pdfBrdf = evalBrdfPdf(n, v, iblDir, specProb, alpha);
                            float wMis = powerHeuristic(pdfIbl, pdfBrdf);
                            float3 contrib = throughput * brdf * iblRad * (NoL * wMis / pdfIbl);
                            radiance += min(contrib, float3(25.0f, 25.0f, 25.0f));
                        }
                    }
                }

                if (bounce + 1u >= maxBounces) break;

                // 4) Indirect bounce: Bounded VNDF Smith-GGX (Eto & Tokuyoshi 2023) + Cosine Diffuse mixture
                float3 t, b;
                buildOrthonormalBasis(n, t, b);
                float3 vLocal = float3(dot(v, t), dot(v, b), max(dot(v, n), 1e-5f));

                float3 lLocal;
                if (rand01(rng) < specProb) {
                    lLocal = sampleGGXBoundedVNDF(vLocal, alpha, rand01(rng), rand01(rng));
                } else {
                    lLocal = sampleCosineHemisphereLocal(rand01(rng), rand01(rng));
                }
                if (lLocal.z <= 1e-5f) break;

                float3 nextDir = normalize(t * lLocal.x + b * lLocal.y + n * lLocal.z);
                float NoL = dot(n, nextDir);
                if (NoL <= 1e-5f) break;

                float brdfPdf = evalBrdfPdf(n, v, nextDir, specProb, alpha);
                if (brdfPdf <= 1e-6f) break;

                float3 brdf = evalBrdf(n, v, nextDir, hit.diffAlbedo, hit.specAlbedo, alpha);
                throughput *= min(brdf * (NoL / brdfPdf), float3(10.0f, 10.0f, 10.0f));

                // Russian roulette
                if (bounce >= 1u) {
                    float pSurvive = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.1f, 0.95f);
                    if (rand01(rng) > pSurvive) break;
                    throughput /= pSurvive;
                }

                rayDir = nextDir;
                hit = traceClosestHit(shadowOrig, rayDir);
                if (!hit.hit) {
                    if (enableIbl != 0u && iblWidth > 0u && iblHeight > 0u) {
                        float3 iblRad;
                        float pdfIbl;
                        evalIbl(rayDir, iblRad, pdfIbl);
                        float wMis = powerHeuristic(brdfPdf, pdfIbl);
                        radiance += min(throughput * iblRad * wMis, float3(25.0f, 25.0f, 25.0f));
                    }
                    break;
                }
            }

            totalRad += radiance;
        }
        totalRad /= float(numSamples);
    }

    // Write all OIDN 3 G-Buffer + Lighting outputs in 1 Dispatch (interleaved float32 HWC)
    uint base3 = pixIdx * 3u;
    OutColor[base3 + 0u]      = totalRad.x;
    OutColor[base3 + 1u]      = totalRad.y;
    OutColor[base3 + 2u]      = totalRad.z;

    OutAlbedo[base3 + 0u]     = outAlb.x;
    OutAlbedo[base3 + 1u]     = outAlb.y;
    OutAlbedo[base3 + 2u]     = outAlb.z;

    OutSpecAlbedo[base3 + 0u] = outSpecAlb.x;
    OutSpecAlbedo[base3 + 1u] = outSpecAlb.y;
    OutSpecAlbedo[base3 + 2u] = outSpecAlb.z;

    OutNormal[base3 + 0u]     = outNrm.x;
    OutNormal[base3 + 1u]     = outNrm.y;
    OutNormal[base3 + 2u]     = outNrm.z;

    OutRoughness[pixIdx]      = outRough;
    OutDepth[pixIdx]          = outDepth;

    OutMotion[base3 + 0u]     = outMotion.x;
    OutMotion[base3 + 1u]     = outMotion.y;
    OutMotion[base3 + 2u]     = outMotion.z;
}
