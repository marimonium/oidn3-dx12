#include "raytrace_scene.h"
#include "oidn3_dx12.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace oidn3_sample {

namespace {

constexpr float kPi = 3.14159265358979323846f;

void checkHr(HRESULT hr, const char* msg) {
  if (FAILED(hr)) {
    std::ostringstream oss;
    oss << msg << " (HRESULT=0x" << std::hex << static_cast<uint32_t>(hr) << ")";
    throw std::runtime_error(oss.str());
  }
}

Float3 operator+(Float3 a, Float3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
Float3 operator-(Float3 a, Float3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
Float3 operator*(Float3 a, float s)  { return { a.x * s,   a.y * s,   a.z * s   }; }

float dot3(Float3 a, Float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Float3 cross3(Float3 a, Float3 b) {
  return { a.y * b.z - a.z * b.y,
           a.z * b.x - a.x * b.z,
           a.x * b.y - a.y * b.x };
}
Float3 normalize3(Float3 v) {
  float len = std::sqrt(std::max(dot3(v, v), 1e-12f));
  return { v.x / len, v.y / len, v.z / len };
}

Mat4 matIdentity() {
  Mat4 r{};
  r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
  return r;
}

Mat4 matMul(const Mat4& a, const Mat4& b) {
  Mat4 r{};
  for (int row = 0; row < 4; ++row) {
    for (int col = 0; col < 4; ++col) {
      float sum = 0.0f;
      for (int k = 0; k < 4; ++k) sum += a.m[row * 4 + k] * b.m[k * 4 + col];
      r.m[row * 4 + col] = sum;
    }
  }
  return r;
}

Mat4 matScale(float sx, float sy, float sz) {
  Mat4 r{};
  r.m[0] = sx; r.m[5] = sy; r.m[10] = sz; r.m[15] = 1.0f;
  return r;
}

Mat4 matTranslate(float tx, float ty, float tz) {
  Mat4 r = matIdentity();
  r.m[12] = tx; r.m[13] = ty; r.m[14] = tz;
  return r;
}

Mat4 matRotX(float a) {
  Mat4 r = matIdentity();
  float c = std::cos(a), s = std::sin(a);
  r.m[5] = c;  r.m[6] = s;
  r.m[9] = -s; r.m[10] = c;
  return r;
}

Mat4 matRotY(float a) {
  Mat4 r = matIdentity();
  float c = std::cos(a), s = std::sin(a);
  r.m[0] = c; r.m[2] = -s;
  r.m[8] = s; r.m[10] = c;
  return r;
}

Mat4 matRotZ(float a) {
  Mat4 r = matIdentity();
  float c = std::cos(a), s = std::sin(a);
  r.m[0] = c;  r.m[1] = s;
  r.m[4] = -s; r.m[5] = c;
  return r;
}

Mat4 buildCameraViewProj(Float3 pos, Float3 right, Float3 up, Float3 fwd, float aspect, float tanHalfFov) {
  float sx = 1.0f / (aspect * tanHalfFov);
  float sy = 1.0f / tanHalfFov;
  Mat4 vp{};
  vp.m[0]  = right.x * sx;  vp.m[1]  = up.x * sy;  vp.m[2]  = fwd.x;  vp.m[3]  = fwd.x;
  vp.m[4]  = right.y * sx;  vp.m[5]  = up.y * sy;  vp.m[6]  = fwd.y;  vp.m[7]  = fwd.y;
  vp.m[8]  = right.z * sx;  vp.m[9]  = up.z * sy;  vp.m[10] = fwd.z;  vp.m[11] = fwd.z;
  vp.m[12] = -dot3(pos, right) * sx;
  vp.m[13] = -dot3(pos, up) * sy;
  vp.m[14] = -dot3(pos, fwd);
  vp.m[15] = -dot3(pos, fwd);
  return vp;
}

void writeDxrTransform(const Mat4& world, float out[3][4]) {
  for (int row = 0; row < 3; ++row) {
    out[row][0] = world.m[0 * 4 + row];
    out[row][1] = world.m[1 * 4 + row];
    out[row][2] = world.m[2 * 4 + row];
    out[row][3] = world.m[3 * 4 + row];
  }
}

float halton(uint32_t idx, uint32_t base) {
  float f = 1.0f;
  float r = 0.0f;
  while (idx > 0u) {
    f /= static_cast<float>(base);
    r += f * static_cast<float>(idx % base);
    idx /= base;
  }
  return r;
}

ComPtr<ID3D12Resource> createBuffer(ID3D12Device* dev, uint64_t bytes, D3D12_HEAP_TYPE heap,
                                    D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initState) {
  bytes = std::max<uint64_t>(bytes, 256);
  bytes = (bytes + 255ull) & ~255ull;
  D3D12_HEAP_PROPERTIES hp{};
  hp.Type = heap;
  D3D12_RESOURCE_DESC rd{};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  rd.Width = bytes;
  rd.Height = 1;
  rd.DepthOrArraySize = 1;
  rd.MipLevels = 1;
  rd.SampleDesc = { 1, 0 };
  rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  rd.Flags = flags;
  ComPtr<ID3D12Resource> res;
  checkHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initState, nullptr,
                                       IID_PPV_ARGS(&res)),
          "CreateCommittedResource failed");
  return res;
}

void appendQuad(std::vector<Vertex>& verts, std::vector<uint32_t>& idxs) {
  verts.push_back({ { -1.0f, 0.0f, -1.0f }, { 0.0f, 1.0f, 0.0f } });
  verts.push_back({ {  1.0f, 0.0f, -1.0f }, { 0.0f, 1.0f, 0.0f } });
  verts.push_back({ {  1.0f, 0.0f,  1.0f }, { 0.0f, 1.0f, 0.0f } });
  verts.push_back({ { -1.0f, 0.0f,  1.0f }, { 0.0f, 1.0f, 0.0f } });
  idxs.insert(idxs.end(), { 0u, 1u, 2u, 0u, 2u, 3u });
}

void appendBox(std::vector<Vertex>& verts, std::vector<uint32_t>& idxs) {
  struct Face { float n[3]; float p[4][3]; };
  const Face faces[6] = {
    { {  0,  0,  1 }, { { -0.5f,-0.5f, 0.5f }, {  0.5f,-0.5f, 0.5f }, {  0.5f, 0.5f, 0.5f }, { -0.5f, 0.5f, 0.5f } } },
    { {  0,  0, -1 }, { {  0.5f,-0.5f,-0.5f }, { -0.5f,-0.5f,-0.5f }, { -0.5f, 0.5f,-0.5f }, {  0.5f, 0.5f,-0.5f } } },
    { {  1,  0,  0 }, { {  0.5f,-0.5f, 0.5f }, {  0.5f,-0.5f,-0.5f }, {  0.5f, 0.5f,-0.5f }, {  0.5f, 0.5f, 0.5f } } },
    { { -1,  0,  0 }, { { -0.5f,-0.5f,-0.5f }, { -0.5f,-0.5f, 0.5f }, { -0.5f, 0.5f, 0.5f }, { -0.5f, 0.5f,-0.5f } } },
    { {  0,  1,  0 }, { { -0.5f, 0.5f, 0.5f }, {  0.5f, 0.5f, 0.5f }, {  0.5f, 0.5f,-0.5f }, { -0.5f, 0.5f,-0.5f } } },
    { {  0, -1,  0 }, { { -0.5f,-0.5f,-0.5f }, {  0.5f,-0.5f,-0.5f }, {  0.5f,-0.5f, 0.5f }, { -0.5f,-0.5f, 0.5f } } },
  };
  for (int f = 0; f < 6; ++f) {
    uint32_t base = static_cast<uint32_t>(f * 4);
    for (int k = 0; k < 4; ++k) {
      verts.push_back({ { faces[f].p[k][0], faces[f].p[k][1], faces[f].p[k][2] },
                        { faces[f].n[0],    faces[f].n[1],    faces[f].n[2]    } });
    }
    idxs.insert(idxs.end(), { base + 0u, base + 1u, base + 2u, base + 0u, base + 2u, base + 3u });
  }
}

void appendSphere(std::vector<Vertex>& verts, std::vector<uint32_t>& idxs, uint32_t stacks = 20, uint32_t slices = 32) {
  for (uint32_t y = 0; y <= stacks; ++y) {
    float v = static_cast<float>(y) / static_cast<float>(stacks);
    float theta = v * kPi;
    float sinT = std::sin(theta);
    float cosT = std::cos(theta);
    for (uint32_t x = 0; x <= slices; ++x) {
      float u = static_cast<float>(x) / static_cast<float>(slices);
      float phi = u * 2.0f * kPi;
      float nx = sinT * std::cos(phi);
      float ny = cosT;
      float nz = sinT * std::sin(phi);
      verts.push_back({ { nx, ny, nz }, { nx, ny, nz } });
    }
  }
  uint32_t ring = slices + 1u;
  for (uint32_t y = 0; y < stacks; ++y) {
    for (uint32_t x = 0; x < slices; ++x) {
      uint32_t i0 = y * ring + x;
      uint32_t i1 = i0 + 1u;
      uint32_t i2 = (y + 1u) * ring + x;
      uint32_t i3 = i2 + 1u;
      idxs.insert(idxs.end(), { i0, i2, i1, i1, i2, i3 });
    }
  }
}

// Generates a rich procedural HDR equirectangular Sky + Sun + Studio Rim-Light IBL
void generateProceduralIbl(uint32_t w, uint32_t h, std::vector<float>& rgba) {
  rgba.resize(static_cast<size_t>(w) * h * 4);
  const Float3 sunDir  = normalize3({ -0.45f, 0.52f, -0.72f }); // Golden afternoon sun visible over back parapet
  const Float3 rimDir1 = normalize3({  0.75f, 0.42f,  0.50f }); // Cool studio fill
  const Float3 rimDir2 = normalize3({ -0.70f, 0.28f,  0.66f }); // Warm key fill

  for (uint32_t y = 0; y < h; ++y) {
    float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
    float theta = v * kPi;
    float sinT = std::sin(theta);
    float cosT = std::cos(theta);
    for (uint32_t x = 0; x < w; ++x) {
      float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
      float phi = u * 2.0f * kPi;
      Float3 dir = { sinT * std::cos(phi), cosT, sinT * std::sin(phi) };

      float r = 0.0f, g = 0.0f, b = 0.0f;
      if (dir.y >= 0.0f) {
        // Atmospheric zenith-to-horizon sky gradient
        float hGrad = std::pow(1.0f - dir.y, 3.2f);
        r = 0.16f + 0.95f * hGrad;
        g = 0.34f + 0.62f * hGrad;
        b = 0.78f + 0.25f * hGrad;
      } else {
        // Warm ground bounce below horizon
        float gGrad = std::min(-dir.y * 2.5f, 1.0f);
        r = 0.22f * (1.0f - 0.5f * gGrad);
        g = 0.19f * (1.0f - 0.5f * gGrad);
        b = 0.16f * (1.0f - 0.5f * gGrad);
      }

      // Soft atmospheric Mie halo + crisp HDR solar disk
      float sunCos = std::max(dot3(dir, sunDir), 0.0f);
      float halo = std::pow(sunCos, 16.0f) * 2.2f + std::pow(sunCos, 180.0f) * 14.0f;
      float disk = (sunCos > 0.9965f) ? 48.0f : 0.0f;
      r += (halo + disk) * 1.15f;
      g += (halo + disk) * 0.92f;
      b += (halo + disk) * 0.68f;

      // Subtle cool/warm studio softbox lobes for rich glossy reflections
      float rim1 = std::pow(std::max(dot3(dir, rimDir1), 0.0f), 28.0f) * 3.5f;
      r += rim1 * 0.55f; g += rim1 * 0.80f; b += rim1 * 1.20f;

      float rim2 = std::pow(std::max(dot3(dir, rimDir2), 0.0f), 24.0f) * 2.5f;
      r += rim2 * 1.10f; g += rim2 * 0.78f; b += rim2 * 0.52f;

      size_t idx = (static_cast<size_t>(y) * w + x) * 4;
      rgba[idx + 0] = r;
      rgba[idx + 1] = g;
      rgba[idx + 2] = b;
      rgba[idx + 3] = 1.0f;
    }
  }
}

void buildIblImportanceTables(uint32_t w, uint32_t h, const std::vector<float>& rgba,
                              std::vector<float>& marginalCdf,
                              std::vector<float>& condCdf,
                              std::vector<float>& pdfOmega) {
  marginalCdf.resize(h, 0.0f);
  condCdf.resize(static_cast<size_t>(w) * h, 0.0f);
  pdfOmega.resize(static_cast<size_t>(w) * h, 0.0f);

  std::vector<double> rowSums(h, 0.0);
  double totalWeight = 0.0;

  for (uint32_t y = 0; y < h; ++y) {
    double theta = (static_cast<double>(y) + 0.5) * kPi / static_cast<double>(h);
    double sinT  = std::max(std::sin(theta), 1e-6);
    double rowSum = 0.0;
    for (uint32_t x = 0; x < w; ++x) {
      size_t idx = (static_cast<size_t>(y) * w + x) * 4;
      double r = std::max<double>(rgba[idx + 0], 0.0);
      double g = std::max<double>(rgba[idx + 1], 0.0);
      double b = std::max<double>(rgba[idx + 2], 0.0);
      double lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      double wt = std::max(lum, 1e-5) * sinT;
      rowSum += wt;
      condCdf[static_cast<size_t>(y) * w + x] = static_cast<float>(rowSum);
    }
    rowSums[y] = rowSum;
    totalWeight += rowSum;
  }

  const double invTotal = (totalWeight > 0.0) ? (1.0 / totalWeight) : 0.0;
  const double texelScale = static_cast<double>(w) * static_cast<double>(h) / (2.0 * kPi * kPi);

  double margAccum = 0.0;
  for (uint32_t y = 0; y < h; ++y) {
    double theta = (static_cast<double>(y) + 0.5) * kPi / static_cast<double>(h);
    double sinT  = std::max(std::sin(theta), 1e-6);
    double invRow = (rowSums[y] > 0.0) ? (1.0 / rowSums[y]) : 0.0;
    double prevCdf = 0.0;
    for (uint32_t x = 0; x < w; ++x) {
      size_t off = static_cast<size_t>(y) * w + x;
      double raw = static_cast<double>(condCdf[off]);
      double wt  = raw - prevCdf;
      prevCdf = raw;
      condCdf[off] = (x + 1u == w) ? 1.0f : static_cast<float>(raw * invRow);
      // Exact solid-angle PDF: P(x,y) / dOmega = (wt / totalWeight) * (W*H) / (2 * PI^2 * sin(theta))
      pdfOmega[off] = static_cast<float>((wt * invTotal) * texelScale / sinT);
    }
    margAccum += rowSums[y];
    marginalCdf[y] = (y + 1u == h) ? 1.0f : static_cast<float>(margAccum * invTotal);
  }
}

} // namespace

void RaytraceScene::init(ID3D12Device5* device, ID3D12CommandQueue* queue,
                         ID3D12CommandAllocator* cmdAlloc, ID3D12GraphicsCommandList4* cmdList,
                         const std::string& iblExrPath) {
  std::vector<Vertex> allVerts;
  std::vector<uint32_t> allIdxs;

  auto buildSlice = [&](auto&& generator, MeshSlice& slice) {
    slice.vbOffset = static_cast<uint32_t>(allVerts.size());
    slice.ibOffset = static_cast<uint32_t>(allIdxs.size());
    generator(allVerts, allIdxs);
    slice.vbCount = static_cast<uint32_t>(allVerts.size()) - slice.vbOffset;
    slice.ibCount = static_cast<uint32_t>(allIdxs.size()) - slice.ibOffset;
  };

  buildSlice(appendQuad, quadMesh_);
  buildSlice(appendBox, boxMesh_);
  buildSlice([](auto& v, auto& i) { appendSphere(v, i, 20, 32); }, sphereMesh_);

  // Prepare HDR IBL + 2D importance sampling CDF/PDF
  std::vector<float> iblRgba;
  if (!iblExrPath.empty()) {
    auto img = oidn3_dx12::loadImage(iblExrPath);
    iblW_ = static_cast<uint32_t>(img.width);
    iblH_ = static_cast<uint32_t>(img.height);
    iblRgba.resize(static_cast<size_t>(iblW_) * iblH_ * 4);
    for (size_t p = 0; p < static_cast<size_t>(iblW_) * iblH_; ++p) {
      float r = img.data[p * img.channels + 0];
      float g = (img.channels > 1) ? img.data[p * img.channels + 1] : r;
      float b = (img.channels > 2) ? img.data[p * img.channels + 2] : g;
      iblRgba[p * 4 + 0] = std::isfinite(r) ? std::max(r, 0.0f) : 0.0f;
      iblRgba[p * 4 + 1] = std::isfinite(g) ? std::max(g, 0.0f) : 0.0f;
      iblRgba[p * 4 + 2] = std::isfinite(b) ? std::max(b, 0.0f) : 0.0f;
      iblRgba[p * 4 + 3] = 1.0f;
    }
    std::cout << "IBL     : Loaded EXR " << iblExrPath << " (" << iblW_ << "x" << iblH_ << ")\n";
  } else {
    iblW_ = 256u;
    iblH_ = 128u;
    generateProceduralIbl(iblW_, iblH_, iblRgba);
    std::cout << "IBL     : Procedural HDR Sky + Sun + Studio (" << iblW_ << "x" << iblH_ << ")\n";
  }

  std::vector<float> marginalCdf, condCdf, pdfOmega;
  buildIblImportanceTables(iblW_, iblH_, iblRgba, marginalCdf, condCdf, pdfOmega);

  const uint64_t vbBytes   = allVerts.size() * sizeof(Vertex);
  const uint64_t ibBytes   = allIdxs.size() * sizeof(uint32_t);
  const uint64_t envBytes  = iblRgba.size() * sizeof(float);
  const uint64_t margBytes = marginalCdf.size() * sizeof(float);
  const uint64_t condBytes = condCdf.size() * sizeof(float);
  const uint64_t pdfBytes  = pdfOmega.size() * sizeof(float);

  std::vector<ComPtr<ID3D12Resource>> uploadsKeepAlive;
  auto makeStaticSrv = [&](const void* data, uint64_t bytes) -> ComPtr<ID3D12Resource> {
    auto dst = createBuffer(device, bytes, D3D12_HEAP_TYPE_DEFAULT,
                            D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto up  = createBuffer(device, bytes, D3D12_HEAP_TYPE_UPLOAD,
                            D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* p = nullptr;
    checkHr(up->Map(0, nullptr, &p), "Map static upload failed");
    std::memcpy(p, data, static_cast<size_t>(bytes));
    up->Unmap(0, nullptr);
    cmdList->CopyBufferRegion(dst.Get(), 0, up.Get(), 0, bytes);
    uploadsKeepAlive.push_back(std::move(up));
    return dst;
  };

  checkHr(cmdAlloc->Reset(), "Scene init cmdAlloc->Reset failed");
  checkHr(cmdList->Reset(cmdAlloc, nullptr), "Scene init cmdList->Reset failed");

  vertexBuf_         = makeStaticSrv(allVerts.data(), vbBytes);
  indexBuf_          = makeStaticSrv(allIdxs.data(), ibBytes);
  iblEnvBuf_         = makeStaticSrv(iblRgba.data(), envBytes);
  iblMarginalCdfBuf_ = makeStaticSrv(marginalCdf.data(), margBytes);
  iblCondCdfBuf_     = makeStaticSrv(condCdf.data(), condBytes);
  iblPdfBuf_         = makeStaticSrv(pdfOmega.data(), pdfBytes);

  ID3D12Resource* copiedRes[6] = {
    vertexBuf_.Get(), indexBuf_.Get(),
    iblEnvBuf_.Get(), iblMarginalCdfBuf_.Get(), iblCondCdfBuf_.Get(), iblPdfBuf_.Get()
  };
  D3D12_RESOURCE_BARRIER copyDone[6]{};
  for (int i = 0; i < 6; ++i) {
    copyDone[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    copyDone[i].Transition = { copiedRes[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                               D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
  }
  cmdList->ResourceBarrier(6, copyDone);

  // Build 3 BLASes (Quad, Box, Sphere)
  std::vector<ComPtr<ID3D12Resource>> scratchKeepAlive;
  auto buildBlas = [&](MeshSlice& slice) {
    D3D12_RAYTRACING_GEOMETRY_DESC geom{};
    geom.Type  = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
    geom.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
    geom.Triangles.VertexBuffer.StartAddress  = vertexBuf_->GetGPUVirtualAddress() + slice.vbOffset * sizeof(Vertex);
    geom.Triangles.VertexBuffer.StrideInBytes = sizeof(Vertex);
    geom.Triangles.VertexCount  = slice.vbCount;
    geom.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
    geom.Triangles.IndexBuffer  = indexBuf_->GetGPUVirtualAddress() + slice.ibOffset * sizeof(uint32_t);
    geom.Triangles.IndexCount   = slice.ibCount;
    geom.Triangles.IndexFormat  = DXGI_FORMAT_R32_UINT;

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
    inputs.Type           = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
    inputs.Flags          = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    inputs.NumDescs       = 1;
    inputs.DescsLayout    = D3D12_ELEMENTS_LAYOUT_ARRAY;
    inputs.pGeometryDescs = &geom;

    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO prebuild{};
    device->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &prebuild);

    slice.blas = createBuffer(device, prebuild.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                              D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
    auto scratch = createBuffer(device, prebuild.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_COMMON);

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC buildDesc{};
    buildDesc.DestAccelerationStructureData    = slice.blas->GetGPUVirtualAddress();
    buildDesc.Inputs                           = inputs;
    buildDesc.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
    cmdList->BuildRaytracingAccelerationStructure(&buildDesc, 0, nullptr);

    D3D12_RESOURCE_BARRIER uav{};
    uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav.UAV.pResource = slice.blas.Get();
    cmdList->ResourceBarrier(1, &uav);

    scratchKeepAlive.push_back(std::move(scratch));
  };

  buildBlas(quadMesh_);
  buildBlas(boxMesh_);
  buildBlas(sphereMesh_);

  checkHr(cmdList->Close(), "Scene init cmdList->Close failed");
  ID3D12CommandList* lists[] = { cmdList };
  queue->ExecuteCommandLists(1, lists);

  ComPtr<ID3D12Fence> fence;
  checkHr(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence failed");
  HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  checkHr(queue->Signal(fence.Get(), 1), "Signal failed");
  if (fence->GetCompletedValue() < 1) {
    checkHr(fence->SetEventOnCompletion(1, ev), "SetEventOnCompletion failed");
    WaitForSingleObject(ev, INFINITE);
  }
  CloseHandle(ev);

  // Allocate dynamic TLAS + per-frame upload buffers
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS tlasInputs{};
  tlasInputs.Type        = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
  tlasInputs.Flags       = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
  tlasInputs.NumDescs    = kNumInstances;
  tlasInputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;

  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tlasPrebuild{};
  device->GetRaytracingAccelerationStructurePrebuildInfo(&tlasInputs, &tlasPrebuild);

  tlasBuf_     = createBuffer(device, tlasPrebuild.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                              D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE);
  tlasScratch_ = createBuffer(device, tlasPrebuild.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                              D3D12_RESOURCE_STATE_COMMON);

  instanceDescUpload_ = createBuffer(device, kNumInstances * sizeof(D3D12_RAYTRACING_INSTANCE_DESC),
                                     D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                     D3D12_RESOURCE_STATE_GENERIC_READ);
  instanceInfoUpload_ = createBuffer(device, kNumInstances * sizeof(InstanceInfoGpu),
                                     D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                     D3D12_RESOURCE_STATE_GENERIC_READ);
  cbUpload_           = createBuffer(device, sizeof(PathTraceCB),
                                     D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
                                     D3D12_RESOURCE_STATE_GENERIC_READ);
}

void RaytraceScene::updateAndBuildTlas(ID3D12GraphicsCommandList4* cmdList,
                                       float animTimeSec,
                                       uint32_t width, uint32_t height,
                                       uint32_t frameIndex, uint32_t spp, uint32_t maxBounces,
                                       bool isTemporal, bool enableIbl, float iblIntensity,
                                       bool resetPrevTransforms,
                                       float& outJitterX, float& outJitterY) {
  // Seamless 6-second animation loop
  const float loopPhase = (animTimeSec / 6.0f) * 2.0f * kPi;

  // Subtle orbiting camera for rich Temporal motion vectors & parallax
  const Float3 camPos = {
    std::sin(loopPhase) * 0.48f,
    1.56f + std::sin(loopPhase * 2.0f) * 0.08f,
    4.85f + std::cos(loopPhase) * 0.20f
  };
  const Float3 lookAt = { 0.0f, 1.12f, -0.25f };
  const Float3 worldUp = { 0.0f, 1.0f, 0.0f };
  const Float3 camForward = normalize3(lookAt - camPos);
  const Float3 camRight   = normalize3(cross3(camForward, worldUp));
  const Float3 camUp      = cross3(camRight, camForward);

  const float fovY = 46.0f * (kPi / 180.0f);
  const float tanHalfFov = std::tan(fovY * 0.5f);
  const float aspect = static_cast<float>(width) / static_cast<float>(height);
  const Mat4 currViewProj = buildCameraViewProj(camPos, camRight, camUp, camForward, aspect, tanHalfFov);

  if (isTemporal) {
    uint32_t hIdx = (frameIndex % 16u) + 1u;
    outJitterX = halton(hIdx, 2u) - 0.5f;
    outJitterY = halton(hIdx, 3u) - 0.5f;
  } else {
    outJitterX = 0.0f;
    outJitterY = 0.0f;
  }

  // Animated metallic gold cube (medium roughness 0.24)
  const float boxY = 0.85f + 0.16f * std::sin(loopPhase * 2.0f);
  const Mat4 boxWorld = matMul(
      matMul(matScale(0.76f, 0.76f, 0.76f),
             matMul(matRotY(loopPhase), matRotX(0.35f * std::sin(loopPhase)))),
      matTranslate(0.82f, boxY, 0.10f));

  // Animated orbiting glossy ceramic sphere (roughness 0.16)
  const float ceramicX = 0.0f + 0.88f * std::cos(loopPhase);
  const float ceramicZ = -0.35f + 0.68f * std::sin(loopPhase);
  const float ceramicY = 0.42f + 0.15f * std::abs(std::sin(loopPhase * 2.0f));
  const Mat4 ceramicSphereWorld = matMul(matScale(0.38f, 0.38f, 0.38f),
                                         matTranslate(ceramicX, ceramicY, ceramicZ));

  // Static low-roughness chrome mirror sphere (roughness 0.08) reflecting sky IBL & moving objects
  const Mat4 chromeSphereWorld = matMul(matScale(0.54f, 0.54f, 0.54f),
                                        matTranslate(-1.05f, 0.54f, -0.40f));

  // Brushed rough copper pedestal under the rotating cube (high roughness 0.48 -> showcases Bounded VNDF!)
  const Mat4 pedestalWorld = matMul(matScale(1.15f, 0.24f, 1.15f),
                                    matTranslate(0.82f, 0.12f, 0.10f));

  // Orbiting emissive accent orb
  const Float3 orbPos = {
    1.22f * std::sin(loopPhase + 1.1f),
    2.10f + 0.24f * std::cos(loopPhase * 2.0f),
    -0.25f + 0.92f * std::cos(loopPhase + 1.1f)
  };
  const float orbRadius = 0.13f;
  const Mat4 orbWorld = matMul(matScale(orbRadius, orbRadius, orbRadius),
                               matTranslate(orbPos.x, orbPos.y, orbPos.z));

  struct InstSetup {
    const MeshSlice* mesh;
    Mat4 world;
    float baseCol[3];
    float metallic;
    float emissive[3];
    float roughness;
    uint32_t flags;
  };

  // Open-skylight architectural Cornell studio so HDR IBL sky/sun illuminates & reflects cleanly!
  const InstSetup setups[kNumInstances] = {
    // 0: Floor (checkerboard flag=1, slightly glossy roughness=0.42 to reflect IBL & objects)
    { &quadMesh_, matScale(2.5f, 1.0f, 2.5f),
      { 0.78f, 0.76f, 0.73f }, 0.0f, { 0.0f, 0.0f, 0.0f }, 0.42f, 1u },
    // 1: Back parapet wall (Y in [0..1.75] so open sky & HDR sun shine over the top!)
    { &quadMesh_, matMul(matMul(matScale(2.5f, 1.0f, 0.875f), matRotX(kPi * 0.5f)), matTranslate(0.0f, 0.875f, -2.5f)),
      { 0.76f, 0.76f, 0.78f }, 0.0f, { 0.0f, 0.0f, 0.0f }, 0.80f, 0u },
    // 2: Left wall (Cornell red, open above Y=2.6)
    { &quadMesh_, matMul(matMul(matScale(1.3f, 1.0f, 2.5f), matRotZ(-kPi * 0.5f)), matTranslate(-2.5f, 1.3f, 0.0f)),
      { 0.74f, 0.14f, 0.12f }, 0.0f, { 0.0f, 0.0f, 0.0f }, 0.82f, 0u },
    // 3: Right wall (Cornell green/teal, open above Y=2.6)
    { &quadMesh_, matMul(matMul(matScale(1.3f, 1.0f, 2.5f), matRotZ(kPi * 0.5f)), matTranslate(2.5f, 1.3f, 0.0f)),
      { 0.14f, 0.60f, 0.28f }, 0.0f, { 0.0f, 0.0f, 0.0f }, 0.82f, 0u },
    // 4: Floating studio overhead area light panel (open skylight all around it!)
    { &quadMesh_, matMul(matMul(matScale(0.65f, 1.0f, 0.55f), matRotX(kPi)), matTranslate(0.0f, 3.25f, -0.15f)),
      { 1.0f, 0.96f, 0.90f }, 0.0f, { 14.0f, 13.0f, 11.0f }, 1.0f, 0u },
    // 5: Animated rotating metallic gold cube (roughness 0.24)
    { &boxMesh_, boxWorld,
      { 0.96f, 0.74f, 0.30f }, 0.92f, { 0.0f, 0.0f, 0.0f }, 0.24f, 0u },
    // 6: Animated orbiting glossy ceramic sphere (roughness 0.16)
    { &sphereMesh_, ceramicSphereWorld,
      { 0.20f, 0.52f, 0.95f }, 0.12f, { 0.0f, 0.0f, 0.0f }, 0.16f, 0u },
    // 7: Static mirror/chrome sphere (roughness 0.08)
    { &sphereMesh_, chromeSphereWorld,
      { 0.96f, 0.96f, 0.98f }, 0.98f, { 0.0f, 0.0f, 0.0f }, 0.08f, 0u },
    // 8: Brushed rough copper pedestal (roughness 0.48 -> highlights Bounded VNDF variance reduction!)
    { &boxMesh_, pedestalWorld,
      { 0.86f, 0.46f, 0.34f }, 0.85f, { 0.0f, 0.0f, 0.0f }, 0.48f, 0u },
    // 9: Orbiting emissive cyan accent orb
    { &sphereMesh_, orbWorld,
      { 0.65f, 0.92f, 1.0f }, 0.0f, { 12.0f, 22.0f, 32.0f }, 1.0f, 0u },
  };

  if (!hasPrevFrame_ || resetPrevTransforms) {
    for (uint32_t i = 0; i < kNumInstances; ++i) prevWorlds_[i] = setups[i].world;
    prevViewProj_   = currViewProj;
    prevCamPos_     = camPos;
    prevCamForward_ = camForward;
    hasPrevFrame_   = true;
  }

  D3D12_RAYTRACING_INSTANCE_DESC* dxrDescs = nullptr;
  checkHr(instanceDescUpload_->Map(0, nullptr, reinterpret_cast<void**>(&dxrDescs)), "Map instanceDescUpload failed");
  InstanceInfoGpu* infos = nullptr;
  checkHr(instanceInfoUpload_->Map(0, nullptr, reinterpret_cast<void**>(&infos)), "Map instanceInfoUpload failed");

  for (uint32_t i = 0; i < kNumInstances; ++i) {
    D3D12_RAYTRACING_INSTANCE_DESC desc{};
    writeDxrTransform(setups[i].world, desc.Transform);
    desc.InstanceID                          = i;
    desc.InstanceMask                        = 0xFF;
    desc.InstanceContributionToHitGroupIndex = 0;
    desc.Flags                               = D3D12_RAYTRACING_INSTANCE_FLAG_NONE;
    desc.AccelerationStructure               = setups[i].mesh->blas->GetGPUVirtualAddress();
    dxrDescs[i] = desc;

    InstanceInfoGpu info{};
    info.currWorld = setups[i].world;
    info.prevWorld = prevWorlds_[i];
    info.baseColorMetal[0] = setups[i].baseCol[0];
    info.baseColorMetal[1] = setups[i].baseCol[1];
    info.baseColorMetal[2] = setups[i].baseCol[2];
    info.baseColorMetal[3] = setups[i].metallic;
    info.emissiveRough[0]  = setups[i].emissive[0];
    info.emissiveRough[1]  = setups[i].emissive[1];
    info.emissiveRough[2]  = setups[i].emissive[2];
    info.emissiveRough[3]  = setups[i].roughness;
    info.vbOffset = setups[i].mesh->vbOffset;
    info.ibOffset = setups[i].mesh->ibOffset;
    info.flags    = setups[i].flags;
    infos[i] = info;
  }
  instanceDescUpload_->Unmap(0, nullptr);
  instanceInfoUpload_->Unmap(0, nullptr);

  PathTraceCB cb{};
  cb.currViewProj = currViewProj;
  cb.prevViewProj = prevViewProj_;
  cb.camPos[0] = camPos.x; cb.camPos[1] = camPos.y; cb.camPos[2] = camPos.z;
  cb.tanHalfFov = tanHalfFov;
  cb.camRight[0] = camRight.x; cb.camRight[1] = camRight.y; cb.camRight[2] = camRight.z;
  cb.aspect = aspect;
  cb.camUp[0] = camUp.x; cb.camUp[1] = camUp.y; cb.camUp[2] = camUp.z;
  cb.width = width;
  cb.camForward[0] = camForward.x; cb.camForward[1] = camForward.y; cb.camForward[2] = camForward.z;
  cb.height = height;
  cb.prevCamPos[0] = prevCamPos_.x; cb.prevCamPos[1] = prevCamPos_.y; cb.prevCamPos[2] = prevCamPos_.z;
  cb.frameIndex = frameIndex;
  cb.prevCamForward[0] = prevCamForward_.x; cb.prevCamForward[1] = prevCamForward_.y; cb.prevCamForward[2] = prevCamForward_.z;
  cb.spp = spp;
  cb.jitterX = outJitterX;
  cb.jitterY = outJitterY;
  cb.isTemporal = isTemporal ? 1u : 0u;
  cb.maxBounces = maxBounces;
  cb.areaLightCenter[0] = 0.0f; cb.areaLightCenter[1] = 3.25f; cb.areaLightCenter[2] = -0.15f;
  cb.areaLightHalfX = 0.65f;
  cb.areaLightColor[0] = 14.0f; cb.areaLightColor[1] = 13.0f; cb.areaLightColor[2] = 11.0f;
  cb.areaLightHalfZ = 0.55f;
  cb.orbLightPos[0] = orbPos.x; cb.orbLightPos[1] = orbPos.y; cb.orbLightPos[2] = orbPos.z;
  cb.orbLightRadius = orbRadius;
  cb.orbLightColor[0] = 12.0f; cb.orbLightColor[1] = 22.0f; cb.orbLightColor[2] = 32.0f;
  cb.animTime = animTimeSec;
  cb.iblWidth = iblW_;
  cb.iblHeight = iblH_;
  cb.enableIbl = enableIbl ? 1u : 0u;
  cb.iblIntensity = iblIntensity;

  void* cbMapped = nullptr;
  checkHr(cbUpload_->Map(0, nullptr, &cbMapped), "Map cbUpload failed");
  std::memcpy(cbMapped, &cb, sizeof(cb));
  cbUpload_->Unmap(0, nullptr);

  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC tlasDesc{};
  tlasDesc.DestAccelerationStructureData    = tlasBuf_->GetGPUVirtualAddress();
  tlasDesc.ScratchAccelerationStructureData = tlasScratch_->GetGPUVirtualAddress();
  tlasDesc.Inputs.Type                      = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
  tlasDesc.Inputs.Flags                     = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
  tlasDesc.Inputs.NumDescs                  = kNumInstances;
  tlasDesc.Inputs.DescsLayout               = D3D12_ELEMENTS_LAYOUT_ARRAY;
  tlasDesc.Inputs.InstanceDescs             = instanceDescUpload_->GetGPUVirtualAddress();
  cmdList->BuildRaytracingAccelerationStructure(&tlasDesc, 0, nullptr);

  D3D12_RESOURCE_BARRIER uav{};
  uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  uav.UAV.pResource = tlasBuf_.Get();
  cmdList->ResourceBarrier(1, &uav);

  for (uint32_t i = 0; i < kNumInstances; ++i) prevWorlds_[i] = setups[i].world;
  prevViewProj_   = currViewProj;
  prevCamPos_     = camPos;
  prevCamForward_ = camForward;
}

} // namespace oidn3_sample
