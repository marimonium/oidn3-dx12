#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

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
  bool enableThreadMulOptF16 = true;  // Use MatrixScope::Thread + MulOptimal F16 for input_embed when supported
  bool enableThreadMulOptI8 = false;  // Opt-in: MatrixScope::Thread + MulOptimal U8xI8->I32 for dec0 (AMD driver bug workaround: off by default)
  BackendMode backend = BackendMode::Auto;
  std::string shaderDir = "shaders";
  std::string warpDllPath = "WARP\\d3d10warp.dll";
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

  // Resets temporal recurrence state
  void resetHistory();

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
