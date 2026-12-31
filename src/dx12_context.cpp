#include "dx12_context.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace oidn3_dx12 {

namespace {

void checkHr(HRESULT hr, const char* msg) {
  if (FAILED(hr)) {
    std::ostringstream oss;
    oss << msg << " (HRESULT=0x" << std::hex << static_cast<uint32_t>(hr) << ")";
    throw std::runtime_error(oss.str());
  }
}

std::string wideToUtf8(const wchar_t* wstr) {
  if (!wstr) return "";
  int len = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, nullptr, 0, nullptr, nullptr);
  if (len <= 1) return "";
  std::string out(static_cast<size_t>(len - 1), '\0');
  WideCharToMultiByte(CP_UTF8, 0, wstr, -1, out.data(), len, nullptr, nullptr);
  return out;
}

std::vector<uint8_t> readBinaryFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("Failed to open shader DXIL: " + path);
  size_t sz = static_cast<size_t>(f.tellg());
  f.seekg(0);
  std::vector<uint8_t> data(sz);
  if (!f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(sz)))
    throw std::runtime_error("Failed to read shader DXIL: " + path);
  return data;
}

} // namespace

Dx12Context::~Dx12Context() {
  if (fenceEvent_) {
    CloseHandle(fenceEvent_);
    fenceEvent_ = nullptr;
  }
}

void Dx12Context::init(const DeviceConfig& config) {
  if (config.externalDevice && config.externalQueue) {
    device_ = config.externalDevice;
    queue_  = config.externalQueue;
    ComPtr<IDXGIFactory4> factory;
    if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) {
      ComPtr<IDXGIAdapter1> adapter;
      LUID luid = device_->GetAdapterLuid();
      if (SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter)))) {
        DXGI_ADAPTER_DESC1 desc{};
        adapter->GetDesc1(&desc);
        info_.adapterName = wideToUtf8(desc.Description);
        info_.vendorId = desc.VendorId;
        info_.deviceId = desc.DeviceId;
        info_.isWarp = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
      }
    }
  } else {
    if (config.useWarp && !config.warpDllPath.empty()) {
      // Preload redistributable WARP 1.0.23+ (supports SM 6.10 & LinearAlgebra Tier 1.0)
      HMODULE h = LoadLibraryA(config.warpDllPath.c_str());
      if (!h) {
        // Also try relative to executable directory
        char exePath[MAX_PATH]{};
        if (GetModuleFileNameA(nullptr, exePath, MAX_PATH) > 0) {
          std::string dir(exePath);
          auto slash = dir.find_last_of("\\/");
          if (slash != std::string::npos) {
            std::string full = dir.substr(0, slash + 1) + config.warpDllPath;
            LoadLibraryA(full.c_str());
          }
        }
      }
    }

    if (config.enableDebugLayer) {
      ComPtr<ID3D12Debug> debug;
      if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) {
        debug->EnableDebugLayer();
      }
    }

    ComPtr<IDXGIFactory6> factory;
    checkHr(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2 failed");

    ComPtr<IDXGIAdapter1> adapter;
    if (config.useWarp) {
      checkHr(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)), "EnumWarpAdapter failed");
      info_.isWarp = true;
    } else {
      checkHr(factory->EnumAdapterByGpuPreference(
                  config.adapterIndex, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)),
              "EnumAdapterByGpuPreference failed");
      info_.isWarp = false;
    }

    DXGI_ADAPTER_DESC1 desc{};
    adapter->GetDesc1(&desc);
    info_.adapterName = wideToUtf8(desc.Description);
    info_.vendorId = desc.VendorId;
    info_.deviceId = desc.DeviceId;

    checkHr(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device_)),
            "D3D12CreateDevice failed");
  }

  D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_10 };
  if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)))) {
    info_.highestShaderModel = static_cast<uint32_t>(sm.HighestShaderModel);
  }

  D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT linalg{};
  if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT, &linalg, sizeof(linalg)))) {
    info_.linearAlgebraTier = static_cast<uint32_t>(linalg.LinearAlgebraTier);
  }

  const bool hasLinAlg =
      (info_.highestShaderModel >= D3D_SHADER_MODEL_6_10) &&
      (info_.linearAlgebraTier >= D3D12_LINEAR_ALGEBRA_TIER_1_0);

  // Check whether Wave32 (16,16,16) or ThreadGroup (16,16,16) is supported for INT8 & FP16
  constexpr auto matAType = D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8;
  constexpr auto matBType = D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8;
  constexpr auto accType  = D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32;

  bool supportsWave32 = false;
  bool supportsThreadGroup = false;
  if (hasLinAlg) {
    auto checkWave = [&](D3D12_LINEAR_ALGEBRA_DATATYPE a, D3D12_LINEAR_ALGEBRA_DATATYPE b,
                         D3D12_LINEAR_ALGEBRA_DATATYPE acc) {
      D3D12_FEATURE_DATA_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT s{};
      s.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_WAVE_MATRIX_MULTIPLY;
      s.WaveMatrixMultiply.Inputs = { 32u, a, b, acc };
      s.WaveMatrixMultiply.Shape = { 16u, 16u, 16u };
      return SUCCEEDED(device_->CheckFeatureSupport(
                 D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &s, sizeof(s))) &&
             (s.WaveMatrixMultiply.SupportFlags & D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED);
    };
    supportsWave32 =
        checkWave(matAType, matBType, accType) &&
        checkWave(D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16,
                  D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32);

    auto checkTG = [&](D3D12_LINEAR_ALGEBRA_DATATYPE a, D3D12_LINEAR_ALGEBRA_DATATYPE b,
                       D3D12_LINEAR_ALGEBRA_DATATYPE acc) {
      D3D12_FEATURE_DATA_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT s{};
      s.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREADGROUP_MATRIX_MULTIPLY;
      s.ThreadGroupMatrixMultiply.WaveInputs = { 16u, a, b, acc };
      s.ThreadGroupMatrixMultiply.Shape = { 16u, 16u, 16u };
      s.ThreadGroupMatrixMultiply.ThreadGroupSize = 32u;
      return SUCCEEDED(device_->CheckFeatureSupport(
                 D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &s, sizeof(s))) &&
             (s.ThreadGroupMatrixMultiply.SupportFlags & D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED);
    };
    supportsThreadGroup =
        checkTG(matAType, matBType, accType) &&
        checkTG(D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16,
                D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT32);

    auto checkThread = [&](D3D12_LINEAR_ALGEBRA_DATATYPE vecIn,
                           D3D12_LINEAR_ALGEBRA_DATATYPE matIn,
                           D3D12_LINEAR_ALGEBRA_DATATYPE biasIn,
                           D3D12_LINEAR_ALGEBRA_DATATYPE vecOut) {
      D3D12_FEATURE_DATA_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT s{};
      s.OperationType = D3D12_LINEAR_ALGEBRA_OPERATION_TYPE_THREAD_VECTOR_MATRIX_MULTIPLY;
      s.ThreadVectorMatrixMultiply.VectorInputType  = vecIn;
      s.ThreadVectorMatrixMultiply.MatrixInputType  = matIn;
      s.ThreadVectorMatrixMultiply.BiasInputType    = biasIn;
      s.ThreadVectorMatrixMultiply.VectorResultType = vecOut;
      return SUCCEEDED(device_->CheckFeatureSupport(
                 D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT, &s, sizeof(s))) &&
             (s.ThreadVectorMatrixMultiply.SupportFlags & D3D12_LINEAR_ALGEBRA_MULTIPLICATION_SUPPORT_FLAG_SUPPORTED);
    };
    info_.supportsThreadMulOptF16 = checkThread(
        D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16,
        D3D12_LINEAR_ALGEBRA_DATATYPE_NONE, D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16);
    info_.supportsThreadMulOptI8 = checkThread(
        D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8, D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8,
        D3D12_LINEAR_ALGEBRA_DATATYPE_NONE, D3D12_LINEAR_ALGEBRA_DATATYPE_SINT32);
  }

  const bool canUseLinAlg = hasLinAlg && (supportsWave32 || supportsThreadGroup);

  if (config.backend == BackendMode::LinAlg) {
    if (!canUseLinAlg) {
      throw std::runtime_error(
          "BackendMode::LinAlg requested, but adapter '" + info_.adapterName +
          "' does not support 16x16x16 Wave32 or ThreadGroup LinAlg (U8xI8->I32, F16xF16->F32)");
    }
    info_.usingLinAlg = true;
    info_.usingWaveScope = supportsWave32;
  } else if (config.backend == BackendMode::Fallback) {
    info_.usingLinAlg = false;
    info_.usingWaveScope = false;
  } else {
    info_.usingLinAlg = canUseLinAlg;
    info_.usingWaveScope = supportsWave32;
  }

  if (!queue_) {
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    checkHr(device_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_)), "CreateCommandQueue failed");
  }
  queue_->GetTimestampFrequency(&timestampFreq_);

  checkHr(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&cmdAlloc_)),
          "CreateCommandAllocator failed");
  checkHr(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, cmdAlloc_.Get(), nullptr,
                                     IID_PPV_ARGS(&cmdList_)),
          "CreateCommandList failed");
  checkHr(cmdList_->Close(), "Initial Close failed");

  checkHr(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)), "CreateFence failed");
  fenceEvent_ = CreateEvent(nullptr, FALSE, FALSE, nullptr);
  if (!fenceEvent_) throw std::runtime_error("CreateEvent failed");

  D3D12_QUERY_HEAP_DESC qhd{};
  qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
  qhd.Count = kMaxTimestampQueries;
  profilingEnabled_ = config.enableProfiling;
  if (SUCCEEDED(device_->CreateQueryHeap(&qhd, IID_PPV_ARGS(&queryHeap_)))) {
    queryReadback_ = createReadbackBuffer(kMaxTimestampQueries * sizeof(uint64_t));
  }
}

GpuBuffer Dx12Context::createDefaultBuffer(uint64_t byteSize, bool allowUav,
                                           D3D12_RESOURCE_STATES initialState) {
  byteSize = std::max<uint64_t>(byteSize, 256);
  byteSize = (byteSize + 255u) & ~255ull;

  D3D12_HEAP_PROPERTIES hp{};
  hp.Type = D3D12_HEAP_TYPE_DEFAULT;

  D3D12_RESOURCE_DESC rd{};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  rd.Width = byteSize;
  rd.Height = 1;
  rd.DepthOrArraySize = 1;
  rd.MipLevels = 1;
  rd.SampleDesc = { 1, 0 };
  rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  rd.Flags = allowUav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;

  GpuBuffer buf;
  buf.size = byteSize;
  buf.state = initialState;
  checkHr(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initialState, nullptr,
                                           IID_PPV_ARGS(&buf.resource)),
          "CreateCommittedResource(DEFAULT) failed");
  return buf;
}

GpuBuffer Dx12Context::createUploadBuffer(uint64_t byteSize) {
  byteSize = std::max<uint64_t>(byteSize, 256);
  byteSize = (byteSize + 255u) & ~255ull;

  D3D12_HEAP_PROPERTIES hp{};
  hp.Type = D3D12_HEAP_TYPE_UPLOAD;

  D3D12_RESOURCE_DESC rd{};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  rd.Width = byteSize;
  rd.Height = 1;
  rd.DepthOrArraySize = 1;
  rd.MipLevels = 1;
  rd.SampleDesc = { 1, 0 };
  rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

  GpuBuffer buf;
  buf.size = byteSize;
  buf.state = D3D12_RESOURCE_STATE_GENERIC_READ;
  checkHr(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                           D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                           IID_PPV_ARGS(&buf.resource)),
          "CreateCommittedResource(UPLOAD) failed");
  return buf;
}

GpuBuffer Dx12Context::createReadbackBuffer(uint64_t byteSize) {
  byteSize = std::max<uint64_t>(byteSize, 256);
  byteSize = (byteSize + 255u) & ~255ull;

  D3D12_HEAP_PROPERTIES hp{};
  hp.Type = D3D12_HEAP_TYPE_READBACK;

  D3D12_RESOURCE_DESC rd{};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  rd.Width = byteSize;
  rd.Height = 1;
  rd.DepthOrArraySize = 1;
  rd.MipLevels = 1;
  rd.SampleDesc = { 1, 0 };
  rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

  GpuBuffer buf;
  buf.size = byteSize;
  buf.state = D3D12_RESOURCE_STATE_COPY_DEST;
  checkHr(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                           D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                           IID_PPV_ARGS(&buf.resource)),
          "CreateCommittedResource(READBACK) failed");
  return buf;
}

void Dx12Context::transition(GpuBuffer& buf, D3D12_RESOURCE_STATES newState) {
  if (!buf.resource || buf.state == newState) return;
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition.pResource = buf.resource.Get();
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = buf.state;
  b.Transition.StateAfter = newState;
  cmdList()->ResourceBarrier(1, &b);
  buf.state = newState;
}

void Dx12Context::queueTransition(GpuBuffer& buf, D3D12_RESOURCE_STATES newState) {
  if (!buf.resource || buf.state == newState) return;
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition.pResource = buf.resource.Get();
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = buf.state;
  b.Transition.StateAfter = newState;
  pendingBarriers_.push_back(b);
  buf.state = newState;
}

void Dx12Context::flushBarriers() {
  if (pendingBarriers_.empty()) return;
  cmdList()->ResourceBarrier(static_cast<UINT>(pendingBarriers_.size()), pendingBarriers_.data());
  pendingBarriers_.clear();
}

void Dx12Context::uavBarrier(const GpuBuffer* buf) {
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  b.UAV.pResource = buf ? buf->resource.Get() : nullptr;
  cmdList()->ResourceBarrier(1, &b);
}

void Dx12Context::uploadBufferSync(GpuBuffer& dst, const void* data, uint64_t byteSize) {
  if (byteSize == 0) return;
  auto upload = createUploadBuffer(byteSize);
  void* mapped = nullptr;
  checkHr(upload.resource->Map(0, nullptr, &mapped), "Map(upload) failed");
  std::memcpy(mapped, data, static_cast<size_t>(byteSize));
  upload.resource->Unmap(0, nullptr);

  beginCommands();
  transition(dst, D3D12_RESOURCE_STATE_COPY_DEST);
  cmdList_->CopyBufferRegion(dst.resource.Get(), 0, upload.resource.Get(), 0, byteSize);
  transition(dst, D3D12_RESOURCE_STATE_COMMON);
  endCommandsAndWait();
}

bool Dx12Context::convertMatrixRowToColMajor(GpuBuffer& srcRowMajor, GpuBuffer& dstColMajor,
                                             uint32_t numRows, uint32_t numCols,
                                             uint32_t elemBytes, uint32_t batchCount) {
  ComPtr<ID3D12Device17> dev17;
  ComPtr<ID3D12GraphicsCommandList13> cmd13;
  if (FAILED(device_->QueryInterface(IID_PPV_ARGS(&dev17))) ||
      FAILED(cmdList_->QueryInterface(IID_PPV_ARGS(&cmd13)))) {
    return false;
  }

  D3D12_LINEAR_ALGEBRA_DATATYPE dt =
      (elemBytes == 2u) ? D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16 : D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8;
  const uint32_t matBytes = numRows * numCols * elemBytes;

  D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_DEST_INFO destTemplate{};
  destTemplate.DestLayout   = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_COLUMN_MAJOR;
  destTemplate.DestStride   = numRows * elemBytes;
  destTemplate.NumRows      = numRows;
  destTemplate.NumColumns   = numCols;
  destTemplate.DestDataType = dt;
  dev17->GetLinearAlgebraMatrixConversionDestinationInfo(&destTemplate);
  if (destTemplate.DestSize == 0 || static_cast<uint64_t>(destTemplate.DestSize) * batchCount > dstColMajor.size) {
    return false;
  }

  std::vector<D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_INFO> infos(batchCount);
  for (uint32_t b = 0; b < batchCount; ++b) {
    infos[b].DestInfo = destTemplate;
    infos[b].SrcInfo.SrcSize     = matBytes;
    infos[b].SrcInfo.SrcDataType = dt;
    infos[b].SrcInfo.SrcLayout   = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_ROW_MAJOR;
    infos[b].SrcInfo.SrcStride   = numCols * elemBytes;
    infos[b].DataDesc.SrcVA      = srcRowMajor.gpuAddress() + static_cast<uint64_t>(b) * matBytes;
    infos[b].DataDesc.DestVA     = dstColMajor.gpuAddress() + static_cast<uint64_t>(b) * destTemplate.DestSize;
  }

  beginCommands();
  transition(srcRowMajor, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(dstColMajor, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  cmd13->ConvertLinearAlgebraMatrix(infos.data(), batchCount);
  uavBarrier(&dstColMajor);
  transition(dstColMajor, D3D12_RESOURCE_STATE_COMMON);
  endCommandsAndWait();
  return true;
}

bool Dx12Context::convertMatrixToMulOptimal(const void* srcData, uint32_t numRows, uint32_t numCols,
                                            uint32_t elemBytes, bool isSignedInt8,
                                            D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT srcLayout, uint32_t srcStride,
                                            GpuBuffer& dstMulOpt, uint32_t& outDestSize,
                                            uint32_t batchCount) {
  ComPtr<ID3D12Device17> dev17;
  ComPtr<ID3D12GraphicsCommandList13> cmd13;
  if (FAILED(device_->QueryInterface(IID_PPV_ARGS(&dev17))) ||
      FAILED(cmdList_->QueryInterface(IID_PPV_ARGS(&cmd13)))) {
    return false;
  }

  D3D12_LINEAR_ALGEBRA_DATATYPE dt =
      (elemBytes == 2u) ? D3D12_LINEAR_ALGEBRA_DATATYPE_FLOAT16
                        : (isSignedInt8 ? D3D12_LINEAR_ALGEBRA_DATATYPE_SINT8
                                        : D3D12_LINEAR_ALGEBRA_DATATYPE_UINT8);
  const uint32_t srcMatBytes = numRows * numCols * elemBytes;
  const uint64_t totalSrcBytes = static_cast<uint64_t>(srcMatBytes) * batchCount;

  D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_DEST_INFO destInfo{};
  destInfo.DestLayout   = D3D12_LINEAR_ALGEBRA_MATRIX_LAYOUT_MUL_OPTIMAL;
  destInfo.DestStride   = 0u;
  destInfo.NumRows      = numRows;
  destInfo.NumColumns   = numCols;
  destInfo.DestDataType = dt;
  dev17->GetLinearAlgebraMatrixConversionDestinationInfo(&destInfo);
  if (destInfo.DestSize == 0) {
    return false;
  }

  GpuBuffer srcBuf = createDefaultBuffer(totalSrcBytes, false);
  uploadBufferSync(srcBuf, srcData, totalSrcBytes);
  dstMulOpt = createDefaultBuffer(static_cast<uint64_t>(destInfo.DestSize) * batchCount, true);
  outDestSize = destInfo.DestSize;

  std::vector<D3D12_LINEAR_ALGEBRA_MATRIX_CONVERSION_INFO> infos(batchCount);
  for (uint32_t b = 0; b < batchCount; ++b) {
    infos[b].DestInfo            = destInfo;
    infos[b].SrcInfo.SrcSize     = srcMatBytes;
    infos[b].SrcInfo.SrcDataType = dt;
    infos[b].SrcInfo.SrcLayout   = srcLayout;
    infos[b].SrcInfo.SrcStride   = srcStride;
    infos[b].DataDesc.SrcVA      = srcBuf.gpuAddress() + static_cast<uint64_t>(b) * srcMatBytes;
    infos[b].DataDesc.DestVA     = dstMulOpt.gpuAddress() + static_cast<uint64_t>(b) * destInfo.DestSize;
  }

  beginCommands();
  transition(srcBuf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(dstMulOpt, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  cmd13->ConvertLinearAlgebraMatrix(infos.data(), batchCount);
  uavBarrier(&dstMulOpt);
  transition(dstMulOpt, D3D12_RESOURCE_STATE_COMMON);
  endCommandsAndWait();
  return true;
}

void Dx12Context::zeroBuffer(GpuBuffer& dst) {
  if (!dst.resource || dst.size == 0) return;
  std::vector<uint8_t> zeros(static_cast<size_t>(dst.size), 0);
  uploadBufferSync(dst, zeros.data(), dst.size);
}

void Dx12Context::readbackBufferSync(GpuBuffer& src, void* dstData, uint64_t byteSize) {
  if (byteSize == 0) return;
  auto rb = createReadbackBuffer(byteSize);
  beginCommands();
  D3D12_RESOURCE_STATES prev = src.state;
  transition(src, D3D12_RESOURCE_STATE_COPY_SOURCE);
  cmdList_->CopyBufferRegion(rb.resource.Get(), 0, src.resource.Get(), 0, byteSize);
  transition(src, prev);
  endCommandsAndWait();

  void* mapped = nullptr;
  D3D12_RANGE range{ 0, static_cast<SIZE_T>(byteSize) };
  checkHr(rb.resource->Map(0, &range, &mapped), "Map(readback) failed");
  std::memcpy(dstData, mapped, static_cast<size_t>(byteSize));
  D3D12_RANGE empty{ 0, 0 };
  rb.resource->Unmap(0, &empty);
}

ComPtr<ID3D12RootSignature> Dx12Context::createComputeRootSignature(
    uint32_t numSrvs, uint32_t numUavs, uint32_t num32BitConsts) {
  std::vector<D3D12_ROOT_PARAMETER1> params;
  // Parameter 0: root constants at b0
  if (num32BitConsts > 0) {
    D3D12_ROOT_PARAMETER1 p{};
    p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    p.Constants.ShaderRegister = 0;
    p.Constants.RegisterSpace = 0;
    p.Constants.Num32BitValues = num32BitConsts;
    p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params.push_back(p);
  }
  // SRVs t0..t(numSrvs-1)
  for (uint32_t i = 0; i < numSrvs; ++i) {
    D3D12_ROOT_PARAMETER1 p{};
    p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    p.Descriptor.ShaderRegister = i;
    p.Descriptor.RegisterSpace = 0;
    p.Descriptor.Flags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
    p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params.push_back(p);
  }
  // UAVs u0..u(numUavs-1)
  for (uint32_t i = 0; i < numUavs; ++i) {
    D3D12_ROOT_PARAMETER1 p{};
    p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    p.Descriptor.ShaderRegister = i;
    p.Descriptor.RegisterSpace = 0;
    p.Descriptor.Flags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
    p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params.push_back(p);
  }

  D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsd{};
  rsd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
  rsd.Desc_1_1.NumParameters = static_cast<UINT>(params.size());
  rsd.Desc_1_1.pParameters = params.data();
  rsd.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

  ComPtr<ID3DBlob> sigBlob, errBlob;
  HRESULT hr = D3D12SerializeVersionedRootSignature(&rsd, &sigBlob, &errBlob);
  if (FAILED(hr)) {
    std::string err = errBlob ? std::string(static_cast<const char*>(errBlob->GetBufferPointer()),
                                            errBlob->GetBufferSize())
                              : "";
    throw std::runtime_error("D3D12SerializeVersionedRootSignature failed: " + err);
  }

  ComPtr<ID3D12RootSignature> rs;
  checkHr(device_->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(),
                                       IID_PPV_ARGS(&rs)),
          "CreateRootSignature failed");
  return rs;
}

ComPtr<ID3D12PipelineState> Dx12Context::createComputePsoFromFile(
    ID3D12RootSignature* rs, const std::string& dxilPath) {
  auto dxil = readBinaryFile(dxilPath);
  D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
  desc.pRootSignature = rs;
  desc.CS = { dxil.data(), dxil.size() };

  ComPtr<ID3D12PipelineState> pso;
  checkHr(device_->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso)),
          ("CreateComputePipelineState failed for " + dxilPath).c_str());
  return pso;
}

void Dx12Context::beginCommands() {
  checkHr(cmdAlloc_->Reset(), "CommandAllocator::Reset failed");
  checkHr(cmdList_->Reset(cmdAlloc_.Get(), nullptr), "CommandList::Reset failed");
  pendingPassNames_.clear();
  pendingBarriers_.clear();
  nextQueryIdx_ = 2;
  if (queryHeap_) {
    cmdList_->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
  }
}

void Dx12Context::beginPass(const char* name) {
  auto* cmd = cmdList();
  // Emit D3D12/PIX/RGP ASCII event marker (visible in Radeon GPU Profiler & PIX)
  if (cmd && name) {
    // Metadata 1 = ANSI string marker for PIX/RGP
    cmd->BeginEvent(1, name, static_cast<UINT>(std::strlen(name) + 1));
  }
  if (!externalCmdList_ && profilingEnabled_ && queryHeap_ && nextQueryIdx_ + 2 <= kMaxTimestampQueries) {
    pendingPassNames_.emplace_back(name ? name : "");
    cmdList_->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, nextQueryIdx_);
    nextQueryIdx_++;
  }
}

void Dx12Context::endPass() {
  if (!externalCmdList_ && profilingEnabled_ && queryHeap_ && !pendingPassNames_.empty() && nextQueryIdx_ <= kMaxTimestampQueries) {
    // Ensure only paired queries are written
    if ((nextQueryIdx_ & 1u) == 1u) {
      cmdList_->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, nextQueryIdx_);
      nextQueryIdx_++;
    }
  }
  if (auto* cmd = cmdList()) {
    cmd->EndEvent();
  }
}

double Dx12Context::endCommandsAndWait() {
  if (queryHeap_) {
    cmdList_->EndQuery(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    cmdList_->ResolveQueryData(queryHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, nextQueryIdx_,
                               queryReadback_.resource.Get(), 0);
  }
  checkHr(cmdList_->Close(), "CommandList::Close failed");

  LARGE_INTEGER t0{}, t1{}, freq{};
  QueryPerformanceFrequency(&freq);
  QueryPerformanceCounter(&t0);

  ID3D12CommandList* lists[] = { cmdList_.Get() };
  queue_->ExecuteCommandLists(1, lists);

  fenceValue_++;
  checkHr(queue_->Signal(fence_.Get(), fenceValue_), "Queue::Signal failed");
  if (fence_->GetCompletedValue() < fenceValue_) {
    checkHr(fence_->SetEventOnCompletion(fenceValue_, fenceEvent_), "SetEventOnCompletion failed");
    WaitForSingleObject(fenceEvent_, INFINITE);
  }
  QueryPerformanceCounter(&t1);

  if (queryHeap_ && timestampFreq_ > 0) {
    std::vector<uint64_t> ts(nextQueryIdx_, 0);
    void* p = nullptr;
    D3D12_RANGE range{ 0, nextQueryIdx_ * sizeof(uint64_t) };
    if (SUCCEEDED(queryReadback_.resource->Map(0, &range, &p))) {
      std::memcpy(ts.data(), p, nextQueryIdx_ * sizeof(uint64_t));
      D3D12_RANGE empty{ 0, 0 };
      queryReadback_.resource->Unmap(0, &empty);

      if (profilingEnabled_ && !pendingPassNames_.empty()) {
        const size_t nPasses = pendingPassNames_.size();
        lastPassTimings_.clear();
        lastPassTimings_.reserve(nPasses);
        for (size_t i = 0; i < nPasses; ++i) {
          uint64_t s = ts[2 + i * 2];
          uint64_t e = ts[2 + i * 2 + 1];
          double ms = (e >= s) ? (static_cast<double>(e - s) * 1000.0 / static_cast<double>(timestampFreq_)) : 0.0;
          lastPassTimings_.push_back({ pendingPassNames_[i], ms });
        }
      }
      if (ts[1] > ts[0]) {
        return static_cast<double>(ts[1] - ts[0]) * 1000.0 / static_cast<double>(timestampFreq_);
      }
    }
  }
  return static_cast<double>(t1.QuadPart - t0.QuadPart) * 1000.0 / static_cast<double>(freq.QuadPart);
}

} // namespace oidn3_dx12
