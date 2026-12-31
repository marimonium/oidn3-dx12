#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace oidn3_sample {

using Microsoft::WRL::ComPtr;

struct Float3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

struct Mat4 {
  float m[16]{}; // row-major row-vector matrix: p' = p * M
};

struct Vertex {
  float pos[3];
  float normal[3];
};

struct alignas(16) InstanceInfoGpu {
  Mat4  currWorld;
  Mat4  prevWorld;
  float baseColorMetal[4]; // rgb = baseColor, a = metallic
  float emissiveRough[4];  // rgb = emissive,  a = roughness
  uint32_t vbOffset;
  uint32_t ibOffset;
  uint32_t flags;
  uint32_t _pad;
};

struct alignas(256) PathTraceCB {
  Mat4     currViewProj;
  Mat4     prevViewProj;
  float    camPos[3];
  float    tanHalfFov;
  float    camRight[3];
  float    aspect;
  float    camUp[3];
  uint32_t width;
  float    camForward[3];
  uint32_t height;
  float    prevCamPos[3];
  uint32_t frameIndex;
  float    prevCamForward[3];
  uint32_t spp;
  float    jitterX;
  float    jitterY;
  uint32_t isTemporal;
  uint32_t maxBounces;
  float    areaLightCenter[3];
  float    areaLightHalfX;
  float    areaLightColor[3];
  float    areaLightHalfZ;
  float    orbLightPos[3];
  float    orbLightRadius;
  float    orbLightColor[3];
  float    animTime;
  uint32_t iblWidth;
  uint32_t iblHeight;
  uint32_t enableIbl;
  float    iblIntensity;
};

class RaytraceScene {
public:
  // Builds static procedural meshes (Quad, Box, Sphere), DXR 1.1 BLASes, dynamic TLAS buffers,
  // and the HDR equirectangular IBL + 2D importance-sampling CDF/PDF tables.
  // If iblExrPath is non-empty, loads the equirectangular HDR EXR from disk; otherwise generates a procedural HDR studio/sky IBL.
  void init(ID3D12Device5* device, ID3D12CommandQueue* queue,
            ID3D12CommandAllocator* cmdAlloc, ID3D12GraphicsCommandList4* cmdList,
            const std::string& iblExrPath = "");

  // Updates looping animation transforms & camera, uploads instance metadata, and records TLAS build on cmdList.
  void updateAndBuildTlas(ID3D12GraphicsCommandList4* cmdList,
                          float animTimeSec,
                          uint32_t width, uint32_t height,
                          uint32_t frameIndex, uint32_t spp, uint32_t maxBounces,
                          bool isTemporal, bool enableIbl, float iblIntensity,
                          bool resetPrevTransforms,
                          float& outJitterX, float& outJitterY);

  D3D12_GPU_VIRTUAL_ADDRESS tlasGpuAddress() const { return tlasBuf_->GetGPUVirtualAddress(); }
  D3D12_GPU_VIRTUAL_ADDRESS verticesGpuAddress() const { return vertexBuf_->GetGPUVirtualAddress(); }
  D3D12_GPU_VIRTUAL_ADDRESS indicesGpuAddress() const { return indexBuf_->GetGPUVirtualAddress(); }
  D3D12_GPU_VIRTUAL_ADDRESS instancesGpuAddress() const { return instanceInfoUpload_->GetGPUVirtualAddress(); }
  D3D12_GPU_VIRTUAL_ADDRESS cbGpuAddress() const { return cbUpload_->GetGPUVirtualAddress(); }
  D3D12_GPU_VIRTUAL_ADDRESS iblEnvGpuAddress() const { return iblEnvBuf_->GetGPUVirtualAddress(); }
  D3D12_GPU_VIRTUAL_ADDRESS iblMarginalCdfGpuAddress() const { return iblMarginalCdfBuf_->GetGPUVirtualAddress(); }
  D3D12_GPU_VIRTUAL_ADDRESS iblCondCdfGpuAddress() const { return iblCondCdfBuf_->GetGPUVirtualAddress(); }
  D3D12_GPU_VIRTUAL_ADDRESS iblPdfGpuAddress() const { return iblPdfBuf_->GetGPUVirtualAddress(); }

  uint32_t iblWidth() const { return iblW_; }
  uint32_t iblHeight() const { return iblH_; }

private:
  struct MeshSlice {
    uint32_t vbOffset = 0;
    uint32_t vbCount  = 0;
    uint32_t ibOffset = 0;
    uint32_t ibCount  = 0;
    ComPtr<ID3D12Resource> blas;
  };

  static constexpr uint32_t kNumInstances = 10;

  MeshSlice quadMesh_{};
  MeshSlice boxMesh_{};
  MeshSlice sphereMesh_{};

  ComPtr<ID3D12Resource> vertexBuf_;
  ComPtr<ID3D12Resource> indexBuf_;
  ComPtr<ID3D12Resource> tlasBuf_;
  ComPtr<ID3D12Resource> tlasScratch_;
  ComPtr<ID3D12Resource> instanceDescUpload_;
  ComPtr<ID3D12Resource> instanceInfoUpload_;
  ComPtr<ID3D12Resource> cbUpload_;

  // HDR IBL environment map + 2D importance sampling CDF/PDF buffers
  uint32_t iblW_ = 0;
  uint32_t iblH_ = 0;
  ComPtr<ID3D12Resource> iblEnvBuf_;         // [iblH][iblW] float4 (rgb, 1)
  ComPtr<ID3D12Resource> iblMarginalCdfBuf_; // [iblH] float
  ComPtr<ID3D12Resource> iblCondCdfBuf_;     // [iblH][iblW] float
  ComPtr<ID3D12Resource> iblPdfBuf_;         // [iblH][iblW] float (solid-angle PDF)

  std::array<Mat4, kNumInstances> prevWorlds_{};
  Mat4   prevViewProj_{};
  Float3 prevCamPos_{};
  Float3 prevCamForward_{ 0.0f, 0.0f, -1.0f };
  bool   hasPrevFrame_ = false;
};

} // namespace oidn3_sample
