#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include "oidn3_dx12.h"

#include <cstdint>
#include <string>
#include <vector>

namespace oidn3_dx12 {

using Microsoft::WRL::ComPtr;

struct GpuBuffer {
  ComPtr<ID3D12Resource> resource;
  uint64_t size = 0;
  D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;

  D3D12_GPU_VIRTUAL_ADDRESS gpuAddress() const {
    return resource ? resource->GetGPUVirtualAddress() : 0;
  }
};

class Dx12Context {
public:
  ~Dx12Context();

  void init(const DeviceConfig& config);
  const DeviceInfo& info() const { return info_; }
  DeviceInfo& mutableInfo() { return info_; }

  ID3D12Device* device() const { return device_.Get(); }
  ID3D12GraphicsCommandList* cmdList() const { return externalCmdList_ ? externalCmdList_ : cmdList_.Get(); }
  void setExternalCommandList(ID3D12GraphicsCommandList* cmd) {
    externalCmdList_ = cmd;
    pendingBarriers_.clear();
  }

  GpuBuffer createDefaultBuffer(uint64_t byteSize, bool allowUav = true,
                                D3D12_RESOURCE_STATES initialState = D3D12_RESOURCE_STATE_COMMON);
  GpuBuffer createUploadBuffer(uint64_t byteSize);
  GpuBuffer createReadbackBuffer(uint64_t byteSize);

  void uploadBufferSync(GpuBuffer& dst, const void* data, uint64_t byteSize);
  void readbackBufferSync(GpuBuffer& src, void* dstData, uint64_t byteSize);

  // Convert a batch of [numRows x numCols] RowMajor matrices to ColumnMajor on GPU
  // via ID3D12GraphicsCommandList13::ConvertLinearAlgebraMatrix (returns true if GPU-converted).
  bool convertMatrixRowToColMajor(GpuBuffer& srcRowMajor, GpuBuffer& dstColMajor,
                                  uint32_t numRows, uint32_t numCols,
                                  uint32_t elemBytes, uint32_t batchCount = 1);

  // Convert a [numRows x numCols] matrix (or batchCount matrices) to hardware MulOptimal layout on GPU.
  // Returns true and populates dstMulOpt (allocated to outDestSize * batchCount) on success.
  bool convertMatrixToMulOptimal(const void* srcData, uint32_t numRows, uint32_t numCols,
                                 uint32_t elemBytes, bool isSignedInt8,
                                 D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT srcLayout, uint32_t srcStride,
                                 GpuBuffer& dstMulOpt, uint32_t& outDestSize,
                                 uint32_t batchCount = 1u);

  void transition(GpuBuffer& buf, D3D12_RESOURCE_STATES newState);
  void queueTransition(GpuBuffer& buf, D3D12_RESOURCE_STATES newState);
  void flushBarriers();
  void uavBarrier(const GpuBuffer* buf = nullptr);
  void zeroBuffer(GpuBuffer& dst);

  ComPtr<ID3D12RootSignature> createComputeRootSignature(uint32_t numSrvs, uint32_t numUavs,
                                                         uint32_t num32BitConsts);
  ComPtr<ID3D12PipelineState> createComputePsoFromFile(ID3D12RootSignature* rs,
                                                       const std::string& dxilPath);

  void beginCommands();
  double endCommandsAndWait(); // returns elapsed ms via GPU timestamp (or QPC)

  // RGP / PIX markers + per-pass GPU timestamp profiling
  void beginPass(const char* name);
  void endPass();
  const std::vector<PassTiming>& lastPassTimings() const { return lastPassTimings_; }

private:
  DeviceInfo info_{};
  bool profilingEnabled_ = false;
  static constexpr uint32_t kMaxTimestampQueries = 256;
  std::vector<std::string> pendingPassNames_;
  std::vector<PassTiming> lastPassTimings_;
  uint32_t nextQueryIdx_ = 2; // 0 and 1 reserved for total frame start/end
  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12CommandQueue> queue_;
  ComPtr<ID3D12CommandAllocator> cmdAlloc_;
  ComPtr<ID3D12GraphicsCommandList> cmdList_;
  ID3D12GraphicsCommandList* externalCmdList_ = nullptr;
  ComPtr<ID3D12Fence> fence_;
  HANDLE fenceEvent_ = nullptr;
  uint64_t fenceValue_ = 0;

  ComPtr<ID3D12QueryHeap> queryHeap_;
  GpuBuffer queryReadback_;
  uint64_t timestampFreq_ = 0;
  std::vector<D3D12_RESOURCE_BARRIER> pendingBarriers_;
};

} // namespace oidn3_dx12
