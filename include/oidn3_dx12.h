#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

struct ID3D12Device;
struct ID3D12CommandQueue;
struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

namespace oidn3_dx12 {

enum class BackendMode {
  Auto,     // Prefer SM 6.10 dx::linalg::Matrix when supported; otherwise SM 6.6 fallback
  LinAlg,   // Require SM 6.10 dx::linalg::Matrix (throws if unsupported)
  Fallback  // Force SM 6.6 fallback compute shaders
};

enum class FilterMode {
  Spatial,  // RTViewportSpatialDenoise (K=5, color + albedo + normal)
  Temporal  // RTViewportTemporalDenoiseUpscale (K=3, recurrent + 1x..3x upscaling)
};

struct PassTiming {
  std::string name;
  double gpuMs = 0.0;
};

struct DeviceConfig {
  bool useWarp = false;
  uint32_t adapterIndex = 0;
  bool enableDebugLayer = false;
  bool enableProfiling = false;
  bool enableFusion = true;
  bool enableDemodulate = false;      // Experimental: demodulate InputPyramid color path by effective Albedo and remodulate in OutputFilter L0
  bool enableThreadMulOptF16 = true;  // Use MatrixScope::Thread + MulOptimal F16 for input_embed when supported
  bool enableThreadMulOptI8 = false;  // Opt-in: MatrixScope::Thread + MulOptimal U8xI8->I32 for dec0 (AMD driver bug workaround: off by default)
  BackendMode backend = BackendMode::Auto;
  std::string shaderDir = "shaders";
  std::string warpDllPath = "WARP\\d3d10warp.dll";

  // Optional external D3D12 device & direct queue for zero-copy GPU-resident execution (recordGpu).
  // Both must be non-null to share an existing application device/queue.
  ID3D12Device* externalDevice = nullptr;
  ID3D12CommandQueue* externalQueue = nullptr;
};

struct DeviceInfo {
  std::string adapterName;
  uint32_t vendorId = 0;
  uint32_t deviceId = 0;
  uint32_t highestShaderModel = 0;
  uint32_t linearAlgebraTier = 0;
  bool usingLinAlg = false;
  bool usingWaveScope = false; // true = MatrixScope::Wave (Wave32), false = MatrixScope::ThreadGroup
  bool supportsThreadMulOptF16 = false;
  bool supportsThreadMulOptI8 = false;
  bool usingThreadMulOptF16 = false;
  bool usingThreadMulOptI8 = false;
  bool isWarp = false;
};

struct ImageView {
  float* data = nullptr; // Interleaved float32 [H][W][C]
  int width = 0;
  int height = 0;
  int channels = 0;

  bool valid() const { return data != nullptr && width > 0 && height > 0 && channels > 0; }
};

struct ConstImageView {
  const float* data = nullptr; // Interleaved float32 [H][W][C]
  int width = 0;
  int height = 0;
  int channels = 0;

  bool valid() const { return data != nullptr && width > 0 && height > 0 && channels > 0; }
};

struct FrameInputs {
  ConstImageView color;          // Required (1..4 channels, linear HDR)
  ConstImageView albedo;         // Spatial: albedo (3ch); Temporal: diffuseAlbedo (3ch)
  ConstImageView specularAlbedo; // Temporal only (3ch)
  ConstImageView normal;         // 3ch in [-1, 1]
  ConstImageView roughness;      // Temporal only (1ch)
  ConstImageView depth;          // Temporal only (1ch, linear or hwDepth)
  ConstImageView motionBack;     // Temporal only (3ch: mx, my, depthDelta)

  // Per-frame parameters
  std::optional<float> exposure; // Unset => automatic OIDN 3 autoexposure
  bool hwDepth = false;
  bool invertedDepth = false;
  float cameraNear = 0.0f;
  float cameraFar = 0.0f;
  float jitterX = 0.0f;
  float jitterY = 0.0f;
  float motionScaleX = 1.0f;
  float motionScaleY = 1.0f;
  bool resetHistory = false;
};

struct GpuFrameInputs {
  // Non-owning D3D12 GPU buffers in D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
  // Layout: interleaved float32 [H][W][C]
  ID3D12Resource* color = nullptr;          // Required ([srcH][srcW][channels])
  ID3D12Resource* albedo = nullptr;         // Spatial: albedo (3ch); Temporal: diffuseAlbedo (3ch)
  ID3D12Resource* specularAlbedo = nullptr; // Temporal only (3ch)
  ID3D12Resource* normal = nullptr;         // 3ch in [-1, 1]
  ID3D12Resource* roughness = nullptr;      // Temporal only (1ch)
  ID3D12Resource* depth = nullptr;          // Temporal only (1ch)
  ID3D12Resource* motionBack = nullptr;     // Temporal only (3ch: mx, my, depthDelta)

  // Output GPU buffer in D3D12_RESOURCE_STATE_UNORDERED_ACCESS ([outH][outW][channels] float32)
  ID3D12Resource* output = nullptr;

  int srcWidth = 0;
  int srcHeight = 0;
  int outWidth = 0;
  int outHeight = 0;
  int channels = 3;

  // Per-frame parameters
  std::optional<float> exposure;
  bool hwDepth = false;
  bool invertedDepth = false;
  float cameraNear = 0.0f;
  float cameraFar = 0.0f;
  float jitterX = 0.0f;
  float jitterY = 0.0f;
  float motionScaleX = 1.0f;
  float motionScaleY = 1.0f;
  bool resetHistory = false;
};

struct ImageMetrics {
  double meanAbsError = 0.0; // Matches oiiotool --diff "Mean error"
  double maxAbsError = 0.0;
  double rmse = 0.0;
  double psnrDb = 0.0;
  size_t numValues = 0;
};

struct HostImage {
  int width = 0;
  int height = 0;
  int channels = 0;
  bool isHalf = false;
  std::vector<float> data;

  ConstImageView constView() const { return { data.data(), width, height, channels }; }
  ImageView view() { return { data.data(), width, height, channels }; }
};

// Image I/O (EXR & PFM) and diff metrics
HostImage loadImage(const std::string& path);
void saveImage(const std::string& path, const HostImage& img, bool saveAsHalf = true);
ImageMetrics compareImages(const HostImage& a, const HostImage& b);

// Main DX12 OIDN 3 KPU-Net Denoiser
class Denoiser {
public:
  Denoiser();
  ~Denoiser();
  Denoiser(const Denoiser&) = delete;
  Denoiser& operator=(const Denoiser&) = delete;

  void init(const DeviceConfig& config, FilterMode mode, const std::string& tzaWeightsPath);
  const DeviceInfo& getDeviceInfo() const;

  // Executes full OIDN 3 pipeline (Autoexposure -> Disocclusion -> InputEmbed -> UNetFE -> InputPyramid -> OutputFilter)
  // Returns GPU execution time in milliseconds.
  double execute(const FrameInputs& inputs, const ImageView& output);

  // Zero-copy GPU-resident execution recorded directly onto an external open command list.
  // Input buffers must be in NON_PIXEL_SHADER_RESOURCE; output must be in UNORDERED_ACCESS.
  // Note: When resetHistory is requested or temporal resolution changes, call resetHistory() while GPU is idle.
  void recordGpu(ID3D12GraphicsCommandList* cmdList, const GpuFrameInputs& inputs);

  // Resets temporal recurrence state (and zeroes GPU history buffers if already allocated)
  void resetHistory();

  // Toggles experimental InputPyramid/OutputFilter Albedo demodulation (resets temporal history when changed)
  void setDemodulate(bool enable);
  bool getDemodulate() const;

  // Returns per-pass GPU timings from the last execute() when DeviceConfig::enableProfiling is true
  const std::vector<PassTiming>& getLastPassTimings() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};

// Exact C++ CPU reference implementation of OIDN 3 KPU-Net for numerical verification
class CpuReferenceDenoiser {
public:
  CpuReferenceDenoiser();
  ~CpuReferenceDenoiser();

  void init(FilterMode mode, const std::string& tzaWeightsPath);
  double execute(const FrameInputs& inputs, const ImageView& output);
  void resetHistory();

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};

} // namespace oidn3_dx12
