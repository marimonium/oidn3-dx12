#include "oidn3_dx12.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shlobj.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Export DirectX 12 Agility SDK 1.621.0 (Shader Model 6.10 LinearAlgebra)
extern "C" {
  __declspec(dllexport) extern const unsigned int D3D12SDKVersion = 621;
  __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}

using namespace oidn3_dx12;

namespace {

void printUsage() {
  std::cout <<
    "OIDN 3 DirectX 12 LinearAlgebra (SM 6.10) Denoiser CLI\n"
    "Usage:\n"
    "  oidn3_dx12_cli [options]\n\n"
    "Options:\n"
    "  --mode spatial|temporal     Filter mode (default: spatial)\n"
    "  --weights <path.tza>        OIDN 3 TZA weights file\n"
    "  --color <path.exr|pfm>      Input noisy linear HDR color image (required)\n"
    "  --albedo <path.exr|pfm>     Albedo (spatial) or Diffuse Albedo (temporal)\n"
    "  --spec-albedo <path>        Specular Albedo (temporal)\n"
    "  --normal <path.exr|pfm>     World/View-space normal in [-1, 1]\n"
    "  --roughness <path>          Roughness (temporal)\n"
    "  --depth <path>              Linear depth (temporal)\n"
    "  --motion <path>             2.5D backward motion vector (temporal)\n"
    "  --output <path.exr|pfm>     Output denoised image (default: denoised.exr)\n"
    "  --out-width <N>             Output width (temporal upscaling up to 3x)\n"
    "  --out-height <N>            Output height (temporal upscaling up to 3x)\n"
    "  --exposure <val>            Fixed exposure (omit for OIDN 3 autoexposure)\n"
    "  --backend auto|linalg|fallback  Compute backend (default: auto)\n"
    "  --no-fuse                   Disable 1x1+pool/fe kernel fusion (for A/B profiling)\n"
    "  --no-thread-mulopt-f16      Disable Thread-scope MulOptimal F16 for input_embed (bit-exact F32 Wave path)\n"
    "  --thread-mulopt-i8          Enable opt-in Thread-scope MulOptimal U8xI8->I32 for dec0 (for non-AMD/newer drivers)\n"
    "  --iters <N>                 Timed benchmark iterations after 1 warmup (default: 1)\n"
    "  --profile                   Print per-pass GPU timestamp breakdown\n"
    "  --pix-capture [out.wpix]    Programmatic PIX GPU capture of 1 inference pass\n"
    "  --pix-dll <path>            Explicit path to WinPixGpuCapturer.dll (optional)\n"
    "  --warp                      Use WARP 1.0.23 software adapter (supports SM 6.10 LinAlg)\n"
    "  --shader-dir <dir>          Directory containing compiled .dxil shaders (default: shaders)\n"
    "  --debug                     Enable D3D12 debug layer\n"
    "  --compare <ref.exr|pfm>     Compare output against reference EXR/PFM image\n"
    "  --verify-cpu                Run exact CPU reference and compare against DX12 output\n"
    "  --gen-test-scene <dir> [W] [H]  Generate synthetic noisy HDR EXR test scene\n"
    "  --help                      Show this help\n";
}

void generateTestScene(const std::string& dir, int W, int H) {
  std::filesystem::create_directories(dir);
  HostImage clean{ W, H, 3, true, std::vector<float>(static_cast<size_t>(W) * H * 3) };
  HostImage noisy{ W, H, 3, true, std::vector<float>(static_cast<size_t>(W) * H * 3) };
  HostImage albedo{ W, H, 3, true, std::vector<float>(static_cast<size_t>(W) * H * 3) };
  HostImage normal{ W, H, 3, true, std::vector<float>(static_cast<size_t>(W) * H * 3) };

  std::mt19937 rng(42);
  std::normal_distribution<float> gauss(0.0f, 1.0f);

  // Cornell-like synthetic sphere + checkered floor + directional + sky lighting
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(W) * 2.0f - 1.0f;
      float v = 1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(H) * 2.0f;

      float alb[3]{ 0.6f, 0.6f, 0.6f };
      float nrm[3]{ 0.0f, 0.0f, 1.0f };
      float rad[3]{ 0.0f, 0.0f, 0.0f };

      float r2 = u * u + v * v;
      if (r2 < 0.36f) {
        // Center sphere
        float nx = u / 0.6f;
        float ny = v / 0.6f;
        float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
        nrm[0] = nx; nrm[1] = ny; nrm[2] = nz;
        alb[0] = 0.85f; alb[1] = 0.25f; alb[2] = 0.18f;
      } else if (v < -0.2f) {
        // Checkered ground plane
        nrm[0] = 0.0f; nrm[1] = 1.0f; nrm[2] = 0.0f;
        int cx = static_cast<int>(std::floor((u + 2.0f) * 6.0f));
        int cz = static_cast<int>(std::floor((1.0f / (-v)) * 2.0f));
        bool chk = ((cx + cz) & 1) != 0;
        alb[0] = chk ? 0.8f : 0.15f;
        alb[1] = chk ? 0.78f : 0.2f;
        alb[2] = chk ? 0.72f : 0.28f;
      } else {
        // Curved background wall
        nrm[0] = -0.2f * u; nrm[1] = 0.0f; nrm[2] = std::sqrt(std::max(0.0f, 1.0f - 0.04f * u * u));
        alb[0] = 0.35f + 0.25f * (u * 0.5f + 0.5f);
        alb[1] = 0.50f;
        alb[2] = 0.70f - 0.20f * (u * 0.5f + 0.5f);
      }

      // Key light + soft ambient HDR illumination
      float ldir[3] = { 0.57735f, 0.57735f, 0.57735f };
      float ndl = std::max(0.0f, nrm[0] * ldir[0] + nrm[1] * ldir[1] + nrm[2] * ldir[2]);
      float light[3] = { 2.8f * ndl + 0.25f, 2.5f * ndl + 0.30f, 2.1f * ndl + 0.40f };

      size_t idx = (static_cast<size_t>(y) * W + x) * 3;
      for (int c = 0; c < 3; ++c) {
        rad[c] = alb[c] * light[c];
        clean.data[idx + c] = rad[c];
        albedo.data[idx + c] = alb[c];
        normal.data[idx + c] = nrm[c];
        // Monte Carlo-like heteroscedastic noise + occasional fireflies
        float sigma = 0.30f * std::sqrt(rad[c] + 0.02f);
        float n = rad[c] + sigma * gauss(rng);
        noisy.data[idx + c] = std::max(0.0f, n);
      }
    }
  }

  saveImage(dir + "/reference.exr", clean, true);
  saveImage(dir + "/color.exr", noisy, true);
  saveImage(dir + "/albedo.exr", albedo, true);
  saveImage(dir + "/normal.exr", normal, true);

  // Also emit auxiliary AOVs for temporal + upscaling mode testing
  HostImage specAlb{ W, H, 3, true, std::vector<float>(static_cast<size_t>(W) * H * 3, 0.04f) };
  HostImage rough{ W, H, 1, true, std::vector<float>(static_cast<size_t>(W) * H, 0.5f) };
  HostImage depth{ W, H, 1, false, std::vector<float>(static_cast<size_t>(W) * H, 5.0f) };
  HostImage motion{ W, H, 3, true, std::vector<float>(static_cast<size_t>(W) * H * 3, 0.0f) };
  saveImage(dir + "/spec_albedo.exr", specAlb, true);
  saveImage(dir + "/roughness.exr", rough, true);
  saveImage(dir + "/depth.exr", depth, false);
  saveImage(dir + "/motion.exr", motion, true);

  std::cout << "Generated synthetic HDR EXR test scene (" << W << "x" << H << ") in " << dir << "\n";
}

void printMetrics(const char* label, const ImageMetrics& m) {
  std::printf("[%s] MeanAbsErr=%.6g  MaxAbsErr=%.6g  RMSE=%.6g  PSNR=%.2f dB\n",
              label, m.meanAbsError, m.maxAbsError, m.rmse, m.psnrDb);
}

struct PixGpuCapturer {
  // ABI matching Microsoft WinPixEventRuntime (pix3.h / pix3_win.h)
  struct GpuCaptureParameters {
    PCWSTR FileName;
  };
  using BeginCaptureFn  = HRESULT(WINAPI*)(const GpuCaptureParameters*);
  using EndCaptureFn    = HRESULT(WINAPI*)(BOOL discard);
  using IsAttachedFn    = BOOL(WINAPI*)();

  HMODULE mod = nullptr;
  BeginCaptureFn beginFn = nullptr;
  EndCaptureFn   endFn   = nullptr;
  IsAttachedFn   isAttachedFn = nullptr;
  bool           wasInjectedByPix = false;
  std::wstring   loadedPath;

  static std::wstring findLatestWinPixGpuCapturer() {
    PWSTR progFiles = nullptr;
    if (FAILED(SHGetKnownFolderPath(FOLDERID_ProgramFiles, 0, nullptr, &progFiles)) || !progFiles)
      return {};
    std::filesystem::path pixRoot = std::filesystem::path(progFiles) / L"Microsoft PIX";
    CoTaskMemFree(progFiles);
    if (!std::filesystem::exists(pixRoot)) return {};

    std::wstring newestVer;
    std::filesystem::path bestDll;
    for (const auto& entry : std::filesystem::directory_iterator(pixRoot)) {
      if (!entry.is_directory()) continue;
      auto candidate = entry.path() / L"WinPixGpuCapturer.dll";
      if (std::filesystem::exists(candidate)) {
        std::wstring ver = entry.path().filename().wstring();
        if (ver > newestVer) {
          newestVer = ver;
          bestDll = candidate;
        }
      }
    }
    return bestDll.wstring();
  }

  void loadBeforeDeviceCreation(const std::string& explicitDllPath) {
    mod = GetModuleHandleW(L"WinPixGpuCapturer.dll");
    if (mod) {
      wasInjectedByPix = true;
      wchar_t buf[MAX_PATH]{};
      GetModuleFileNameW(mod, buf, MAX_PATH);
      loadedPath = buf;
    } else {
      std::wstring dllPath;
      if (!explicitDllPath.empty()) {
        dllPath = std::filesystem::path(explicitDllPath).wstring();
      } else {
        dllPath = findLatestWinPixGpuCapturer();
      }
      if (dllPath.empty() || !std::filesystem::exists(dllPath)) {
        throw std::runtime_error(
            "WinPixGpuCapturer.dll not found. Install Microsoft PIX for Windows or pass --pix-dll <path>.");
      }
      mod = LoadLibraryW(dllPath.c_str());
      if (!mod) {
        throw std::runtime_error("LoadLibraryW failed for WinPixGpuCapturer.dll (err=" +
                                 std::to_string(GetLastError()) + ")");
      }
      loadedPath = dllPath;
    }
    beginFn      = reinterpret_cast<BeginCaptureFn>(GetProcAddress(mod, "BeginProgrammaticGpuCapture"));
    endFn        = reinterpret_cast<EndCaptureFn>(GetProcAddress(mod, "EndProgrammaticGpuCapture"));
    isAttachedFn = reinterpret_cast<IsAttachedFn>(GetProcAddress(mod, "GetIsAttachedToPix"));
    if (!beginFn || !endFn) {
      throw std::runtime_error("WinPixGpuCapturer.dll missing Begin/EndProgrammaticGpuCapture exports");
    }
  }

  bool isAttachedToPixUi() const {
    return wasInjectedByPix;
  }

  void beginCapture(const std::wstring& absWpixPath, bool explicitPath) {
    GpuCaptureParameters params{};
    // If attached to PIX GUI/pixtool without explicit output path, pass nullptr so PIX UI receives it
    params.FileName = (isAttachedToPixUi() && !explicitPath) ? nullptr : absWpixPath.c_str();
    HRESULT hr = beginFn(&params);
    if (FAILED(hr)) {
      char buf[128];
      std::snprintf(buf, sizeof(buf), "PIX BeginProgrammaticGpuCapture failed (HRESULT=0x%08X)",
                    static_cast<unsigned>(hr));
      throw std::runtime_error(buf);
    }
  }

  void endCapture(bool discard = false) {
    if (!endFn) return;
    HRESULT hr = endFn(discard ? TRUE : FALSE);
    if (FAILED(hr)) {
      char buf[128];
      std::snprintf(buf, sizeof(buf), "PIX EndProgrammaticGpuCapture failed (HRESULT=0x%08X)",
                    static_cast<unsigned>(hr));
      throw std::runtime_error(buf);
    }
  }
};

} // namespace

int main(int argc, char** argv) {
  try {
    FilterMode mode = FilterMode::Spatial;
    DeviceConfig cfg;
    std::string weightsPath;
    std::string colorPath, albedoPath, specAlbedoPath, normalPath, roughnessPath, depthPath, motionPath;
    std::string outputPath = "denoised.exr";
    std::string comparePath;
    int outW = 0, outH = 0;
    int benchIters = 1;
    std::optional<float> fixedExposure;
    bool verifyCpu = false;
    bool pixCapture = false;
    bool pixCaptureExplicitPath = false;
    std::string pixCapturePath = "oidn3_capture.wpix";
    std::string pixDllPath;

    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
        return argv[++i];
      };
      if (arg == "--help" || arg == "-h") { printUsage(); return 0; }
      else if (arg == "--gen-test-scene") {
        std::string dir = next();
        int w = (i + 1 < argc && argv[i + 1][0] != '-') ? std::stoi(argv[++i]) : 128;
        int h = (i + 1 < argc && argv[i + 1][0] != '-') ? std::stoi(argv[++i]) : 128;
        generateTestScene(dir, w, h);
        return 0;
      }
      else if (arg == "--mode") {
        std::string v = next();
        if (v == "spatial") mode = FilterMode::Spatial;
        else if (v == "temporal") mode = FilterMode::Temporal;
        else throw std::runtime_error("Invalid --mode: " + v);
      }
      else if (arg == "--weights") weightsPath = next();
      else if (arg == "--color") colorPath = next();
      else if (arg == "--albedo") albedoPath = next();
      else if (arg == "--spec-albedo") specAlbedoPath = next();
      else if (arg == "--normal") normalPath = next();
      else if (arg == "--roughness") roughnessPath = next();
      else if (arg == "--depth") depthPath = next();
      else if (arg == "--motion") motionPath = next();
      else if (arg == "--output") outputPath = next();
      else if (arg == "--out-width") outW = std::stoi(next());
      else if (arg == "--out-height") outH = std::stoi(next());
      else if (arg == "--exposure") fixedExposure = std::stof(next());
      else if (arg == "--backend") {
        std::string v = next();
        if (v == "auto") cfg.backend = BackendMode::Auto;
        else if (v == "linalg") cfg.backend = BackendMode::LinAlg;
        else if (v == "fallback") cfg.backend = BackendMode::Fallback;
        else throw std::runtime_error("Invalid --backend: " + v);
      }
      else if (arg == "--iters") benchIters = std::max(1, std::stoi(next()));
      else if (arg == "--profile") cfg.enableProfiling = true;
      else if (arg == "--no-fuse") cfg.enableFusion = false;
      else if (arg == "--no-thread-mulopt-f16") cfg.enableThreadMulOptF16 = false;
      else if (arg == "--thread-mulopt-i8") cfg.enableThreadMulOptI8 = true;
      else if (arg == "--pix-capture") {
        pixCapture = true;
        if (i + 1 < argc && argv[i + 1][0] != '-') {
          pixCapturePath = argv[++i];
          pixCaptureExplicitPath = true;
        }
      }
      else if (arg == "--pix-dll") pixDllPath = next();
      else if (arg == "--warp") cfg.useWarp = true;
      else if (arg == "--shader-dir") cfg.shaderDir = next();
      else if (arg == "--debug") cfg.enableDebugLayer = true;
      else if (arg == "--compare") comparePath = next();
      else if (arg == "--verify-cpu") verifyCpu = true;
      else throw std::runtime_error("Unknown argument: " + arg);
    }

    if (colorPath.empty()) {
      printUsage();
      return 1;
    }

    if (weightsPath.empty()) {
      weightsPath = (mode == FilterMode::Spatial)
                        ? "third_party/oidn/weights/rtvsd_col_alb_nrm_i8.tza"
                        : "third_party/oidn/weights/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza";
    }

    // Resolve shader directory relative to executable if not found in CWD
    if (!std::filesystem::exists(cfg.shaderDir + "/conv3x3_linalg_wave.dxil")) {
      std::filesystem::path exeDir = std::filesystem::path(argv[0]).parent_path();
      if (std::filesystem::exists(exeDir / cfg.shaderDir / "conv3x3_linalg_wave.dxil")) {
        cfg.shaderDir = (exeDir / cfg.shaderDir).string();
      }
    }

    HostImage colorImg = loadImage(colorPath);
    HostImage albedoImg, specImg, normalImg, roughImg, depthImg, motionImg;
    if (!albedoPath.empty()) albedoImg = loadImage(albedoPath);
    if (!specAlbedoPath.empty()) specImg = loadImage(specAlbedoPath);
    if (!normalPath.empty()) normalImg = loadImage(normalPath);
    if (!roughnessPath.empty()) roughImg = loadImage(roughnessPath);
    if (!depthPath.empty()) depthImg = loadImage(depthPath);
    if (!motionPath.empty()) motionImg = loadImage(motionPath);

    FrameInputs inputs{};
    inputs.color = colorImg.constView();
    if (!albedoImg.data.empty()) inputs.albedo = albedoImg.constView();
    if (!specImg.data.empty()) inputs.specularAlbedo = specImg.constView();
    if (!normalImg.data.empty()) inputs.normal = normalImg.constView();
    if (!roughImg.data.empty()) inputs.roughness = roughImg.constView();
    if (!depthImg.data.empty()) inputs.depth = depthImg.constView();
    if (!motionImg.data.empty()) inputs.motionBack = motionImg.constView();
    inputs.exposure = fixedExposure;

    if (outW <= 0) outW = colorImg.width;
    if (outH <= 0) outH = colorImg.height;
    HostImage outImg{ outW, outH, colorImg.channels, true,
                      std::vector<float>(static_cast<size_t>(outW) * outH * colorImg.channels, 0.0f) };

    PixGpuCapturer pix;
    std::filesystem::path absPixPath;
    if (pixCapture) {
      pix.loadBeforeDeviceCreation(pixDllPath);
      absPixPath = std::filesystem::absolute(pixCapturePath);
      if (absPixPath.has_parent_path()) {
        std::filesystem::create_directories(absPixPath.parent_path());
      }
      std::printf("PIX DLL : %ls (attached=%d)\n", pix.loadedPath.c_str(), pix.isAttachedToPixUi() ? 1 : 0);
    }

    Denoiser denoiser;
    denoiser.init(cfg, mode, weightsPath);
    const auto& info = denoiser.getDeviceInfo();
    std::printf("Adapter : %s (Vendor=0x%04X Device=0x%04X WARP=%d)\n",
                info.adapterName.c_str(), info.vendorId, info.deviceId, info.isWarp ? 1 : 0);
    const char* backendName = !info.usingLinAlg
                                  ? "SM6.6_Fallback(INT8)"
                                  : (info.usingWaveScope ? "SM6.10_dx::linalg::Matrix(Wave32,INT8)"
                                                         : "SM6.10_dx::linalg::Matrix(ThreadGroup,INT8)");
    std::printf("SM / LA : SM 6.%u | LinearAlgebraTier=0x%X | ActiveBackend=%s | ThreadMulOpt(F16=%d/%d,I8=%d/%d)\n",
                info.highestShaderModel & 0xFu, info.linearAlgebraTier, backendName,
                info.usingThreadMulOptF16 ? 1 : 0, info.supportsThreadMulOptF16 ? 1 : 0,
                info.usingThreadMulOptI8 ? 1 : 0, info.supportsThreadMulOptI8 ? 1 : 0);
    std::printf("Input   : %dx%dx%d -> Output: %dx%dx%d | Weights: %s\n",
                colorImg.width, colorImg.height, colorImg.channels,
                outImg.width, outImg.height, outImg.channels, weightsPath.c_str());

    double ms = 0.0;
    if (pixCapture) {
      // 1 warmup pass outside capture so working buffers are allocated cleanly
      denoiser.execute(inputs, outImg.view());
      if (mode == FilterMode::Temporal) denoiser.resetHistory();

      pix.beginCapture(absPixPath.wstring(), pixCaptureExplicitPath);
      ms = denoiser.execute(inputs, outImg.view());
      pix.endCapture(false);

      if (!pix.isAttachedToPixUi() || pixCaptureExplicitPath) {
        std::printf("PIX Capture saved: %s (captured pass: %.2f ms)\n",
                    absPixPath.string().c_str(), ms);
      } else {
        std::printf("PIX Capture completed in attached PIX session (captured pass: %.2f ms)\n", ms);
      }
    } else {
      ms = denoiser.execute(inputs, outImg.view());
    }
    if (benchIters > 1) {
      // First run was warmup; collect benchIters timed runs and report median & avg
      std::vector<double> times;
      times.reserve(static_cast<size_t>(benchIters));
      double sum = 0.0;
      for (int it = 0; it < benchIters; ++it) {
        if (mode == FilterMode::Temporal) denoiser.resetHistory();
        double t = denoiser.execute(inputs, outImg.view());
        times.push_back(t);
        sum += t;
      }
      std::sort(times.begin(), times.end());
      double med = times[times.size() / 2];
      std::printf("DX12 Execute (%d iters): median=%.2f ms  avg=%.2f ms  min=%.2f ms\n",
                  benchIters, med, sum / benchIters, times.front());
    } else {
      std::printf("DX12 Execute: %.2f ms\n", ms);
    }

    if (cfg.enableProfiling) {
      const auto& passes = denoiser.getLastPassTimings();
      double totalPassMs = 0.0;
      for (const auto& pt : passes) totalPassMs += pt.gpuMs;
      std::printf("\n--- Per-Pass GPU Profile (sum=%.3f ms) ---\n", totalPassMs);
      std::printf("%-26s %9s %7s\n", "Pass", "Time(ms)", "Share");
      for (const auto& pt : passes) {
        double pct = (totalPassMs > 0.0) ? (100.0 * pt.gpuMs / totalPassMs) : 0.0;
        std::printf("%-26s %9.3f %6.1f%%\n", pt.name.c_str(), pt.gpuMs, pct);
      }
      // Group summary by pass category
      double tSpat = 0, tFused = 0, tExpd = 0, tProj = 0, tFe = 0, tPool = 0, tEmbed = 0, tPost = 0, tOther = 0;
      for (const auto& pt : passes) {
        if (pt.name.find(".spat_conv") != std::string::npos) tSpat += pt.gpuMs;
        else if (pt.name.find(".fused_") != std::string::npos) tFused += pt.gpuMs;
        else if (pt.name.find(".expd_conv") != std::string::npos) tExpd += pt.gpuMs;
        else if (pt.name.find(".proj_conv") != std::string::npos) tProj += pt.gpuMs;
        else if (pt.name.find(".fe_conv") != std::string::npos) tFe += pt.gpuMs;
        else if (pt.name.find(".pool") != std::string::npos) tPool += pt.gpuMs;
        else if (pt.name == "input_embed") tEmbed += pt.gpuMs;
        else if (pt.name == "input_pyramid" || pt.name.find("output_filter") != std::string::npos) tPost += pt.gpuMs;
        else tOther += pt.gpuMs;
      }
      auto pctOf = [&](double v) { return (totalPassMs > 0.0) ? (100.0 * v / totalPassMs) : 0.0; };
      std::printf("--- Category Breakdown ---\n");
      std::printf("  spat_conv (3x3) : %7.3f ms (%5.1f%%)\n", tSpat, pctOf(tSpat));
      if (tFused > 0.0)
        std::printf("  fused_1x1(+pool): %7.3f ms (%5.1f%%)\n", tFused, pctOf(tFused));
      if (tExpd > 0.0)
        std::printf("  expd_conv (1x1) : %7.3f ms (%5.1f%%)\n", tExpd, pctOf(tExpd));
      if (tProj > 0.0)
        std::printf("  proj_conv (1x1) : %7.3f ms (%5.1f%%)\n", tProj, pctOf(tProj));
      std::printf("  fe_conv   (1x1) : %7.3f ms (%5.1f%%)\n", tFe, pctOf(tFe));
      std::printf("  input_embed     : %7.3f ms (%5.1f%%)\n", tEmbed, pctOf(tEmbed));
      if (tPool > 0.0)
        std::printf("  maxpool2x2      : %7.3f ms (%5.1f%%)\n", tPool, pctOf(tPool));
      std::printf("  pyramid+outfilt : %7.3f ms (%5.1f%%)\n", tPost, pctOf(tPost));
      std::printf("  other (ae/dis)  : %7.3f ms (%5.1f%%)\n\n", tOther, pctOf(tOther));
    }

    saveImage(outputPath, outImg, true);
    std::printf("Saved output: %s\n", outputPath.c_str());

    if (!comparePath.empty()) {
      HostImage refImg = loadImage(comparePath);
      if (colorImg.width == refImg.width && colorImg.height == refImg.height &&
          colorImg.channels == refImg.channels) {
        printMetrics("Noisy vs Ref", compareImages(colorImg, refImg));
      }
      printMetrics("DX12  vs Ref", compareImages(outImg, refImg));
    }

    if (verifyCpu) {
      CpuReferenceDenoiser cpuRef;
      cpuRef.init(mode, weightsPath);
      HostImage cpuOut{ outW, outH, colorImg.channels, true,
                        std::vector<float>(static_cast<size_t>(outW) * outH * colorImg.channels, 0.0f) };
      double cpuMs = cpuRef.execute(inputs, cpuOut.view());
      std::printf("CPU Ref Execute: %.2f ms\n", cpuMs);
      printMetrics("DX12 vs CPU Ref", compareImages(outImg, cpuOut));
    }

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
