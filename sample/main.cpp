// Real-Time DirectX 12 RayQuery Path Tracing + OIDN 3 SM 6.10 LinearAlgebra Denoiser Sample
//
// Features:
//   - 1-Dispatch DXR 1.1 RayQuery path tracer generating noisy HDR lighting + full OIDN 3 G-Buffer
//     (Albedo, SpecularAlbedo, Normal, Roughness, Depth, 2.5D Motion Vector) on an animated looping scene
//   - Zero-copy GPU-resident OIDN 3 denoising (Denoiser::recordGpu) on shared D3D12 device/queue
//   - Switchable Spatial (K=5) and Temporal (K=3, with optional 1.5x/2x upscaling) modes via CLI or 'M' hotkey
//   - Interactive Win32/DXGI SwapChain viewport with Split-Screen & AOV inspection + headless EXR capture mode

#include "oidn3_dx12.h"
#include "raytrace_scene.h"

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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Export DirectX 12 Agility SDK 1.621.0 (Shader Model 6.10 LinearAlgebra)
extern "C" {
  __declspec(dllexport) extern const unsigned int D3D12SDKVersion = 621;
  __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}

using Microsoft::WRL::ComPtr;
using namespace oidn3_dx12;
using namespace oidn3_sample;

namespace {

void checkHr(HRESULT hr, const char* msg) {
  if (FAILED(hr)) {
    std::ostringstream oss;
    oss << msg << " (HRESULT=0x" << std::hex << static_cast<uint32_t>(hr) << ")";
    throw std::runtime_error(oss.str());
  }
}

std::vector<uint8_t> readBinary(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("Failed to open shader DXIL: " + path);
  size_t sz = static_cast<size_t>(f.tellg());
  f.seekg(0);
  std::vector<uint8_t> data(sz);
  if (!f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(sz)))
    throw std::runtime_error("Failed to read shader DXIL: " + path);
  return data;
}

std::string getExeDir() {
  char buf[MAX_PATH]{};
  if (GetModuleFileNameA(nullptr, buf, MAX_PATH) > 0) {
    std::string p(buf);
    auto pos = p.find_last_of("\\/");
    if (pos != std::string::npos) return p.substr(0, pos);
  }
  return ".";
}

std::string resolvePath(const std::string& preferred, const std::vector<std::string>& candidates) {
  if (!preferred.empty() && std::filesystem::exists(preferred)) return preferred;
  for (const auto& c : candidates) {
    if (std::filesystem::exists(c)) return c;
  }
  return preferred.empty() ? (candidates.empty() ? "" : candidates.front()) : preferred;
}

struct SampleOptions {
  FilterMode mode = FilterMode::Spatial;
  BackendMode backend = BackendMode::Auto;
  uint32_t width = 1280;
  uint32_t height = 720;
  uint32_t outWidth = 0;  // 0 => same as width (set > width for Temporal upscaling!)
  uint32_t outHeight = 0;
  uint32_t spp = 1;
  uint32_t maxBounces = 3;
  uint32_t headlessFrames = 0;
  bool enableDenoise = true;
  bool splitScreen = false;
  bool enableIbl = true;
  float iblIntensity = 1.0f;
  bool enableDebug = false;
  bool enableThreadMulOptF16 = true;
  bool enableThreadMulOptI8 = false;
  int liteTier = 0; // 0 = Full, 1 = Lite-A, 2 = Lite-B
  bool demodulate = false;
  bool vsync = false;
  std::string iblPath;
  std::string spatialWeights;
  std::string temporalWeights;
  std::string liteWeights;
  std::string liteBWeights;
  std::string shaderDir;
  std::string savePrefix;
};

void printUsage() {
  std::cout <<
    "OIDN 3 DX12 Real-Time RayQuery Path Tracing + Denoiser Sample\n"
    "Usage:\n"
    "  oidn3_dx12_sample [options]\n\n"
    "Options:\n"
    "  --mode spatial|temporal        Initial denoiser mode (default: spatial)\n"
    "  --width <N> --height <N>       Path tracing G-Buffer resolution (default: 1280x720)\n"
    "  --out-width <N> --out-height   Output resolution (Temporal upscaling up to 3x; default: same as render)\n"
    "  --spp <N>                      Path-tracing samples per pixel per frame (default: 1, any N >= 1)\n"
    "  --bounces <N>                  Max path-tracing bounces (default: 3)\n"
    "  --ibl <env.exr>                Custom equirectangular HDR EXR IBL map (default: procedural sky+sun+studio)\n"
    "  --ibl-intensity <val>          IBL radiance multiplier (default: 1.0)\n"
    "  --no-ibl                       Disable IBL environment sampling (room lights only)\n"
    "  --split                        Start in Split-Screen comparison (Left: Noisy, Right: Denoised)\n"
    "  --no-denoise                   Start with denoiser bypassed (raw path-traced view)\n"
    "  --vsync                        Enable VSync presentation\n"
    "  --spatial-weights <path.tza>   Spatial OIDN 3 weights (auto-detected if omitted)\n"
    "  --temporal-weights <path.tza>  Temporal OIDN 3 weights (auto-detected if omitted)\n"
    "  --lite-weights <path.tza>      Lite-A Temporal OIDN 3 weights (auto-detected if omitted)\n"
    "  --lite-b-weights <path.tza>    Lite-B Temporal OIDN 3 weights (auto-detected if omitted)\n"
    "  --lite                         Start in Lite-A Temporal mode\n"
    "  --lite-b                       Start in Lite-B Temporal mode\n"
    "  --demodulate                   Experimental: demodulate InputPyramid color path by effective Albedo\n"
    "  --shader-dir <dir>             Shader DXIL directory (auto-detected if omitted)\n"
    "  --backend auto|linalg|fallback Compute backend (default: auto)\n"
    "  --no-thread-mulopt-f16         Disable Thread-scope MulOptimal F16 for input_embed\n"
    "  --thread-mulopt-i8             Enable opt-in Thread-scope MulOptimal U8xI8->I32 for dec0\n"
    "  --debug                        Enable D3D12 Debug Layer\n"
    "  --headless <N>                 Run N animated frames without window and print GPU timings\n"
    "  --save-prefix <path>           Save last frame EXRs (<path>_noisy.exr, _denoised.exr, _albedo.exr, _normal.exr)\n"
    "  --help                         Show this help\n\n"
    "Interactive Window Controls:\n"
    "  M          Toggle Spatial <-> Temporal denoiser mode live\n"
    "  L          Cycle Temporal model: Normal -> Lite-A -> Lite-B live\n"
    "  A          Toggle Experimental Albedo Demodulation ON / OFF\n"
    "  D          Toggle Denoiser ON / OFF\n"
    "  S          Toggle Split-Screen (Noisy vs Denoised)\n"
    "  1..6       View: 1=Denoised/Split, 2=Noisy, 3=Albedo, 4=Normal, 5=Rough/Depth, 6=Motion\n"
    "  Space      Pause / Resume looping animation\n"
    "  I          Toggle HDR IBL Importance Sampling ON / OFF\n"
    "  + / -      Increase / Decrease SPP (1..64)\n"
    "  R          Reset Temporal history\n"
    "  Esc        Exit\n";
}

struct PresentCB {
  uint32_t outW;
  uint32_t outH;
  uint32_t srcW;
  uint32_t srcH;
  uint32_t viewMode;
  uint32_t splitMode;
  float    exposure;
  float    splitRatio;
};

struct RuntimeState {
  FilterMode mode = FilterMode::Spatial;
  int liteTier = 0; // 0 = Full, 1 = Lite-A, 2 = Lite-B
  bool demodulate = false;
  bool denoiseEnabled = true;
  bool splitMode = false;
  bool iblEnabled = true;
  uint32_t viewMode = 0; // 0=Denoised/Split, 1=Noisy, 2=Albedo, 3=Normal, 4=Rough/Depth, 5=Motion
  uint32_t spp = 1;
  bool paused = false;
  bool requestModeSwitch = false;
  bool requestLiteSwitch = false;
  bool requestDemodSwitch = false;
  bool requestHistoryReset = false;
  bool running = true;
};

LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
  auto* st = reinterpret_cast<RuntimeState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
  switch (msg) {
    case WM_DESTROY:
      if (st) st->running = false;
      PostQuitMessage(0);
      return 0;
    case WM_KEYDOWN:
      if (!st) break;
      switch (wParam) {
        case VK_ESCAPE:
          st->running = false;
          PostQuitMessage(0);
          return 0;
        case 'M':
          st->requestModeSwitch = true;
          return 0;
        case 'L':
          st->requestLiteSwitch = true;
          return 0;
        case 'A':
          st->requestDemodSwitch = true;
          return 0;
        case 'D':
          st->denoiseEnabled = !st->denoiseEnabled;
          return 0;
        case 'S':
          st->splitMode = !st->splitMode;
          st->viewMode = 0;
          return 0;
        case 'I':
          st->iblEnabled = !st->iblEnabled;
          return 0;
        case VK_SPACE:
          st->paused = !st->paused;
          return 0;
        case 'R':
          st->requestHistoryReset = true;
          return 0;
        case '1': st->viewMode = 0; return 0;
        case '2': st->viewMode = 1; return 0;
        case '3': st->viewMode = 2; return 0;
        case '4': st->viewMode = 3; return 0;
        case '5': st->viewMode = 4; return 0;
        case '6': st->viewMode = 5; return 0;
        case VK_OEM_PLUS:
        case VK_ADD:
          st->spp = std::min(st->spp + 1u, 64u);
          return 0;
        case VK_OEM_MINUS:
        case VK_SUBTRACT:
          st->spp = std::max(st->spp, 2u) - 1u;
          return 0;
        default: break;
      }
      break;
    default: break;
  }
  return DefWindowProcW(hwnd, msg, wParam, lParam);
}

ComPtr<ID3D12Resource> createGpuBuffer(ID3D12Device* dev, uint64_t bytes, D3D12_HEAP_TYPE heap,
                                       D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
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
  checkHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&res)),
          "CreateCommittedResource(buffer) failed");
  return res;
}

ComPtr<ID3D12PipelineState> createComputePso(ID3D12Device* dev, ID3D12RootSignature* rs, const std::string& dxilPath) {
  auto bin = readBinary(dxilPath);
  D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
  desc.pRootSignature = rs;
  desc.CS = { bin.data(), bin.size() };
  ComPtr<ID3D12PipelineState> pso;
  checkHr(dev->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso)),
          ("CreateComputePipelineState failed: " + dxilPath).c_str());
  return pso;
}

void saveGpuFloatBufferAsExr(ID3D12Device* dev, ID3D12CommandQueue* queue,
                             ID3D12CommandAllocator* alloc, ID3D12GraphicsCommandList* cmd,
                             ID3D12Fence* fence, HANDLE fenceEvent, uint64_t& fenceVal,
                             ID3D12Resource* srcBuf, D3D12_RESOURCE_STATES currState,
                             uint32_t w, uint32_t h, uint32_t ch, const std::string& outPath) {
  const uint64_t bytes = static_cast<uint64_t>(w) * h * ch * sizeof(float);
  auto rb = createGpuBuffer(dev, bytes, D3D12_HEAP_TYPE_READBACK,
                            D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

  checkHr(alloc->Reset(), "readback alloc->Reset failed");
  checkHr(cmd->Reset(alloc, nullptr), "readback cmd->Reset failed");
  D3D12_RESOURCE_BARRIER b1{};
  b1.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b1.Transition = { srcBuf, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, currState, D3D12_RESOURCE_STATE_COPY_SOURCE };
  cmd->ResourceBarrier(1, &b1);
  cmd->CopyBufferRegion(rb.Get(), 0, srcBuf, 0, bytes);
  D3D12_RESOURCE_BARRIER b2{};
  b2.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b2.Transition = { srcBuf, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_SOURCE, currState };
  cmd->ResourceBarrier(1, &b2);
  checkHr(cmd->Close(), "readback cmd->Close failed");

  ID3D12CommandList* lists[] = { cmd };
  queue->ExecuteCommandLists(1, lists);
  fenceVal++;
  checkHr(queue->Signal(fence, fenceVal), "readback Signal failed");
  if (fence->GetCompletedValue() < fenceVal) {
    checkHr(fence->SetEventOnCompletion(fenceVal, fenceEvent), "SetEventOnCompletion failed");
    WaitForSingleObject(fenceEvent, INFINITE);
  }

  HostImage img;
  img.width = static_cast<int>(w);
  img.height = static_cast<int>(h);
  img.channels = static_cast<int>(ch);
  img.data.resize(static_cast<size_t>(w) * h * ch);
  void* mapped = nullptr;
  D3D12_RANGE range{ 0, static_cast<SIZE_T>(bytes) };
  checkHr(rb->Map(0, &range, &mapped), "readback Map failed");
  std::memcpy(img.data.data(), mapped, static_cast<size_t>(bytes));
  D3D12_RANGE empty{ 0, 0 };
  rb->Unmap(0, &empty);

  saveImage(outPath, img, true);
  std::cout << "Saved: " << outPath << " (" << w << "x" << h << "x" << ch << ")\n";
}

} // namespace

int main(int argc, char** argv) {
  try {
    SampleOptions opt;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto need = [&](const char* name) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
        return argv[++i];
      };
      if (a == "--help" || a == "-h") { printUsage(); return 0; }
      else if (a == "--mode") {
        std::string m = need("--mode");
        if (m == "spatial")       opt.mode = FilterMode::Spatial;
        else if (m == "temporal") opt.mode = FilterMode::Temporal;
        else throw std::runtime_error("Unknown --mode: " + m);
      } else if (a == "--backend") {
        std::string b = need("--backend");
        if (b == "auto")          opt.backend = BackendMode::Auto;
        else if (b == "linalg")   opt.backend = BackendMode::LinAlg;
        else if (b == "fallback") opt.backend = BackendMode::Fallback;
        else throw std::runtime_error("Unknown --backend: " + b);
      }
      else if (a == "--width")            opt.width = static_cast<uint32_t>(std::stoul(need("--width")));
      else if (a == "--height")           opt.height = static_cast<uint32_t>(std::stoul(need("--height")));
      else if (a == "--out-width")        opt.outWidth = static_cast<uint32_t>(std::stoul(need("--out-width")));
      else if (a == "--out-height")       opt.outHeight = static_cast<uint32_t>(std::stoul(need("--out-height")));
      else if (a == "--spp")              opt.spp = std::max(1u, static_cast<uint32_t>(std::stoul(need("--spp"))));
      else if (a == "--bounces")          opt.maxBounces = std::max(1u, static_cast<uint32_t>(std::stoul(need("--bounces"))));
      else if (a == "--ibl")              opt.iblPath = need("--ibl");
      else if (a == "--ibl-intensity")    opt.iblIntensity = std::stof(need("--ibl-intensity"));
      else if (a == "--no-ibl")           opt.enableIbl = false;
      else if (a == "--headless")         opt.headlessFrames = static_cast<uint32_t>(std::stoul(need("--headless")));
      else if (a == "--split")            opt.splitScreen = true;
      else if (a == "--no-denoise")       opt.enableDenoise = false;
      else if (a == "--vsync")            opt.vsync = true;
      else if (a == "--debug")            opt.enableDebug = true;
      else if (a == "--no-thread-mulopt-f16") opt.enableThreadMulOptF16 = false;
      else if (a == "--thread-mulopt-i8") opt.enableThreadMulOptI8 = true;
      else if (a == "--spatial-weights")  opt.spatialWeights = need("--spatial-weights");
      else if (a == "--temporal-weights") opt.temporalWeights = need("--temporal-weights");
      else if (a == "--lite-weights")     opt.liteWeights = need("--lite-weights");
      else if (a == "--lite-b-weights")   opt.liteBWeights = need("--lite-b-weights");
      else if (a == "--lite")             opt.liteTier = 1;
      else if (a == "--lite-b")           opt.liteTier = 2;
      else if (a == "--demodulate")       opt.demodulate = true;
      else if (a == "--shader-dir")       opt.shaderDir = need("--shader-dir");
      else if (a == "--save-prefix")      opt.savePrefix = need("--save-prefix");
      else throw std::runtime_error("Unknown argument: " + a);
    }

    if (opt.outWidth == 0)  opt.outWidth  = opt.width;
    if (opt.outHeight == 0) opt.outHeight = opt.height;

    const std::string exeDir = getExeDir();
    opt.shaderDir = resolvePath(opt.shaderDir, {
      exeDir + "\\shaders", "build\\shaders", "shaders"
    });
    opt.spatialWeights = resolvePath(opt.spatialWeights, {
      "third_party\\oidn\\weights\\rtvsd_col_alb_nrm_i8.tza",
      exeDir + "\\..\\third_party\\oidn\\weights\\rtvsd_col_alb_nrm_i8.tza",
      exeDir + "\\..\\..\\third_party\\oidn\\weights\\rtvsd_col_alb_nrm_i8.tza"
    });
    opt.temporalWeights = resolvePath(opt.temporalWeights, {
      "third_party\\oidn\\weights\\rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza",
      exeDir + "\\..\\third_party\\oidn\\weights\\rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza",
      exeDir + "\\..\\..\\third_party\\oidn\\weights\\rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza"
    });
    opt.liteWeights = resolvePath(opt.liteWeights, {
      "third_party\\oidn\\weights\\rtvtdu_lite_a_i8.tza",
      exeDir + "\\..\\third_party\\oidn\\weights\\rtvtdu_lite_a_i8.tza",
      exeDir + "\\..\\..\\third_party\\oidn\\weights\\rtvtdu_lite_a_i8.tza"
    });
    opt.liteBWeights = resolvePath(opt.liteBWeights, {
      "third_party\\oidn\\weights\\rtvtdu_lite_b_i8.tza",
      exeDir + "\\..\\third_party\\oidn\\weights\\rtvtdu_lite_b_i8.tza",
      exeDir + "\\..\\..\\third_party\\oidn\\weights\\rtvtdu_lite_b_i8.tza"
    });

    if (opt.mode == FilterMode::Spatial && (opt.outWidth != opt.width || opt.outHeight != opt.height)) {
      std::cout << "[Info] Spatial mode runs at 1x resolution; ignoring upscale outWidth/outHeight until switched to Temporal.\n";
    }

    // 1. Create D3D12 Device5 (DXR 1.1 + SM 6.10 LinearAlgebra) & Direct Queue
    if (opt.enableDebug) {
      ComPtr<ID3D12Debug> dbg;
      if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) dbg->EnableDebugLayer();
    }

    ComPtr<IDXGIFactory6> factory;
    checkHr(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2 failed");

    ComPtr<IDXGIAdapter1> adapter;
    checkHr(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)),
            "EnumAdapterByGpuPreference failed");

    ComPtr<ID3D12Device5> device;
    checkHr(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)),
            "D3D12CreateDevice(Device5) failed");

    D3D12_FEATURE_DATA_D3D12_OPTIONS5 opts5{};
    checkHr(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &opts5, sizeof(opts5)),
            "CheckFeatureSupport(OPTIONS5) failed");
    if (opts5.RaytracingTier < D3D12_RAYTRACING_TIER_1_1) {
      throw std::runtime_error("Adapter does not support DXR Tier 1.1 (RayQuery) required by this sample");
    }

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    checkHr(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)), "CreateCommandQueue failed");

    uint64_t tsFreq = 0;
    queue->GetTimestampFrequency(&tsFreq);

    ComPtr<ID3D12CommandAllocator> cmdAlloc;
    checkHr(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&cmdAlloc)),
            "CreateCommandAllocator failed");
    ComPtr<ID3D12GraphicsCommandList4> cmdList;
    checkHr(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, cmdAlloc.Get(), nullptr,
                                      IID_PPV_ARGS(&cmdList)),
            "CreateCommandList4 failed");
    checkHr(cmdList->Close(), "Initial cmdList->Close failed");

    ComPtr<ID3D12Fence> fence;
    checkHr(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence failed");
    HANDLE fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    uint64_t fenceValue = 0;

    auto waitGpuIdle = [&]() {
      fenceValue++;
      checkHr(queue->Signal(fence.Get(), fenceValue), "Signal failed");
      if (fence->GetCompletedValue() < fenceValue) {
        checkHr(fence->SetEventOnCompletion(fenceValue, fenceEvent), "SetEventOnCompletion failed");
        WaitForSingleObject(fenceEvent, INFINITE);
      }
    };

    // 2. Initialize OIDN 3 Denoisers sharing the exact same D3D12Device & Queue (zero-copy!)
    auto makeDenoiser = [&](FilterMode m, const std::string& weightsPath) -> std::unique_ptr<Denoiser> {
      if (weightsPath.empty() || !std::filesystem::exists(weightsPath)) {
        throw std::runtime_error("Weights file not found: " + weightsPath +
                                 " (run scripts\\setup_deps.ps1 first)");
      }
      DeviceConfig cfg;
      cfg.externalDevice = device.Get();
      cfg.externalQueue  = queue.Get();
      cfg.backend = opt.backend;
      cfg.shaderDir = opt.shaderDir;
      cfg.enableThreadMulOptF16 = opt.enableThreadMulOptF16;
      cfg.enableThreadMulOptI8  = opt.enableThreadMulOptI8;
      cfg.enableDemodulate      = opt.demodulate;
      auto d = std::make_unique<Denoiser>();
      d->init(cfg, m, weightsPath);
      return d;
    };

    std::unique_ptr<Denoiser> spatialDenoiser;
    std::unique_ptr<Denoiser> temporalDenoiser;
    std::unique_ptr<Denoiser> liteTemporalDenoiser;
    std::unique_ptr<Denoiser> liteBTemporalDenoiser;

    bool activeDemodulate = opt.demodulate;
    auto ensureDenoiserForMode = [&](FilterMode m, int tier = 0) -> Denoiser& {
      Denoiser* ptr = nullptr;
      if (m == FilterMode::Spatial) {
        if (!spatialDenoiser) spatialDenoiser = makeDenoiser(FilterMode::Spatial, opt.spatialWeights);
        ptr = spatialDenoiser.get();
      } else if (tier == 1) {
        if (!liteTemporalDenoiser) liteTemporalDenoiser = makeDenoiser(FilterMode::Temporal, opt.liteWeights);
        ptr = liteTemporalDenoiser.get();
      } else if (tier == 2) {
        if (!liteBTemporalDenoiser) liteBTemporalDenoiser = makeDenoiser(FilterMode::Temporal, opt.liteBWeights);
        ptr = liteBTemporalDenoiser.get();
      } else {
        if (!temporalDenoiser) temporalDenoiser = makeDenoiser(FilterMode::Temporal, opt.temporalWeights);
        ptr = temporalDenoiser.get();
      }
      ptr->setDemodulate(activeDemodulate);
      return *ptr;
    };

    auto temporalTierName = [](int tier) -> const char* {
      return (tier == 1) ? "Temporal(Lite-A)" : ((tier == 2) ? "Temporal(Lite-B)" : "Temporal");
    };

    if (opt.liteTier > 0 && opt.mode != FilterMode::Temporal) {
      std::cout << "[Info] --lite" << (opt.liteTier == 2 ? "-b" : "") << " enables " << temporalTierName(opt.liteTier)
                << "; switching mode to Temporal.\n";
      opt.mode = FilterMode::Temporal;
    }

    Denoiser& initialDenoiser = ensureDenoiserForMode(opt.mode, opt.liteTier);
    const auto& info = initialDenoiser.getDeviceInfo();
    std::cout << "Adapter : " << info.adapterName << " (DXR Tier 1.1 + SM 6." << (info.highestShaderModel & 0xF) << ")\n";
    std::cout << "OIDN 3  : " << (info.usingLinAlg ? "SM6.10_dx::linalg::Matrix" : "SM6.6_Fallback")
              << " | ThreadMulOpt(F16=" << info.usingThreadMulOptF16 << ",I8=" << info.usingThreadMulOptI8 << ")\n";
    std::cout << "Mode    : " << (opt.mode == FilterMode::Temporal ? temporalTierName(opt.liteTier) : "Spatial")
              << " | Render=" << opt.width << "x" << opt.height
              << " -> Output=" << opt.outWidth << "x" << opt.outHeight
              << " | SPP=" << opt.spp << " | Bounces=" << opt.maxBounces << "\n";

    // 3. Build DXR 1.1 RayQuery Scene (BLAS + dynamic TLAS + HDR IBL & 2D CDFs)
    RaytraceScene scene;
    scene.init(device.Get(), queue.Get(), cmdAlloc.Get(), cmdList.Get(), opt.iblPath);

    // 4. Create PathTrace & Present Root Signatures + PSOs
    ComPtr<ID3D12RootSignature> rsPathTrace;
    {
      D3D12_ROOT_PARAMETER1 params[16]{};
      // 0: CBV b0
      params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
      params[0].Descriptor = { 0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
      params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
      // 1..8: SRV t0..t7 (TLAS, Vertices, Indices, Instances, IblEnv, IblMarginalCdf, IblCondCdf, IblPdf)
      for (uint32_t i = 0; i < 8; ++i) {
        params[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1 + i].Descriptor = { i, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
        params[1 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
      }
      // 9..15: UAV u0..u6 (Color, Albedo, SpecAlbedo, Normal, Roughness, Depth, Motion)
      for (uint32_t i = 0; i < 7; ++i) {
        params[9 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[9 + i].Descriptor = { i, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
        params[9 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
      }
      D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsd{};
      rsd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
      rsd.Desc_1_1 = { 16, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
      ComPtr<ID3DBlob> blob, err;
      checkHr(D3D12SerializeVersionedRootSignature(&rsd, &blob, &err), "Serialize rsPathTrace failed");
      checkHr(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                          IID_PPV_ARGS(&rsPathTrace)),
              "CreateRootSignature(rsPathTrace) failed");
    }

    ComPtr<ID3D12RootSignature> rsPresent;
    {
      D3D12_DESCRIPTOR_RANGE1 uavRange{};
      uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
      uavRange.NumDescriptors = 1;
      uavRange.BaseShaderRegister = 0;
      uavRange.RegisterSpace = 0;
      uavRange.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
      uavRange.OffsetInDescriptorsFromTableStart = 0;

      D3D12_ROOT_PARAMETER1 params[9]{};
      params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
      params[0].Constants = { 0, 0, sizeof(PresentCB) / 4 };
      params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
      for (uint32_t i = 0; i < 7; ++i) {
        params[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1 + i].Descriptor = { i, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE };
        params[1 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
      }
      params[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
      params[8].DescriptorTable = { 1, &uavRange };
      params[8].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

      D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsd{};
      rsd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
      rsd.Desc_1_1 = { 9, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
      ComPtr<ID3DBlob> blob, err;
      checkHr(D3D12SerializeVersionedRootSignature(&rsd, &blob, &err), "Serialize rsPresent failed");
      checkHr(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                          IID_PPV_ARGS(&rsPresent)),
              "CreateRootSignature(rsPresent) failed");
    }

    auto psoPathTrace = createComputePso(device.Get(), rsPathTrace.Get(), opt.shaderDir + "\\sample_pathtrace_rayquery.dxil");
    auto psoPresent   = createComputePso(device.Get(), rsPresent.Get(),   opt.shaderDir + "\\sample_present_tonemap.dxil");

    // 5. Allocate GPU-Resident G-Buffer + Lighting + Denoised Output Buffers (shared directly with OIDN 3!)
    const uint64_t srcPix = static_cast<uint64_t>(opt.width) * opt.height;
    const uint64_t outPix = static_cast<uint64_t>(opt.outWidth) * opt.outHeight;

    auto makeUavBuf = [&](uint64_t floats) {
      return createGpuBuffer(device.Get(), floats * sizeof(float), D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                             D3D12_RESOURCE_STATE_COMMON);
    };
    ComPtr<ID3D12Resource> gColor      = makeUavBuf(srcPix * 3);
    ComPtr<ID3D12Resource> gAlbedo     = makeUavBuf(srcPix * 3);
    ComPtr<ID3D12Resource> gSpecAlbedo = makeUavBuf(srcPix * 3);
    ComPtr<ID3D12Resource> gNormal     = makeUavBuf(srcPix * 3);
    ComPtr<ID3D12Resource> gRoughness  = makeUavBuf(srcPix * 1);
    ComPtr<ID3D12Resource> gDepth      = makeUavBuf(srcPix * 1);
    ComPtr<ID3D12Resource> gMotion     = makeUavBuf(srcPix * 3);
    ComPtr<ID3D12Resource> gDenoised   = makeUavBuf(outPix * 3);

    ID3D12Resource* gBuffers[7] = {
      gColor.Get(), gAlbedo.Get(), gSpecAlbedo.Get(), gNormal.Get(),
      gRoughness.Get(), gDepth.Get(), gMotion.Get()
    };
    D3D12_RESOURCE_STATES gBufState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES gDenoisedState = D3D12_RESOURCE_STATE_COMMON;

    // 6. GPU Timestamp Query Heap (4 timestamps per frame: start, after PT, after OIDN3, after Present)
    D3D12_QUERY_HEAP_DESC qhd{};
    qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhd.Count = 4;
    ComPtr<ID3D12QueryHeap> queryHeap;
    checkHr(device->CreateQueryHeap(&qhd, IID_PPV_ARGS(&queryHeap)), "CreateQueryHeap failed");
    auto queryReadback = createGpuBuffer(device.Get(), 4 * sizeof(uint64_t), D3D12_HEAP_TYPE_READBACK,
                                         D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

    // 7. Optional Interactive Win32 Window + DXGI SwapChain + Display UAV Texture
    RuntimeState state;
    state.mode = opt.mode;
    state.liteTier = opt.liteTier;
    state.demodulate = opt.demodulate;
    state.denoiseEnabled = opt.enableDenoise;
    state.splitMode = opt.splitScreen;
    state.iblEnabled = opt.enableIbl;
    state.spp = opt.spp;

    HWND hwnd = nullptr;
    ComPtr<IDXGISwapChain3> swapChain;
    ComPtr<ID3D12Resource> backBuffers[2];
    ComPtr<ID3D12Resource> displayTex;
    ComPtr<ID3D12DescriptorHeap> uavHeap;

    const bool interactive = (opt.headlessFrames == 0);
    if (interactive) {
      WNDCLASSW wc{};
      wc.lpfnWndProc   = wndProc;
      wc.hInstance     = GetModuleHandleW(nullptr);
      wc.lpszClassName = L"OIDN3DX12SampleWnd";
      wc.hCursor       = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512)); // IDC_ARROW
      RegisterClassW(&wc);

      RECT rc{ 0, 0, static_cast<LONG>(opt.outWidth), static_cast<LONG>(opt.outHeight) };
      AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);
      hwnd = CreateWindowExW(0, wc.lpszClassName, L"OIDN 3 DX12 RayQuery Path Tracing Sample",
                             WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                             CW_USEDEFAULT, CW_USEDEFAULT, rc.right - rc.left, rc.bottom - rc.top,
                             nullptr, nullptr, wc.hInstance, nullptr);
      SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&state));

      DXGI_SWAP_CHAIN_DESC1 scd{};
      scd.Width       = opt.outWidth;
      scd.Height      = opt.outHeight;
      scd.Format      = DXGI_FORMAT_R8G8B8A8_UNORM;
      scd.SampleDesc  = { 1, 0 };
      scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
      scd.BufferCount = 2;
      scd.SwapEffect  = DXGI_SWAP_EFFECT_FLIP_DISCARD;

      ComPtr<IDXGISwapChain1> sc1;
      checkHr(factory->CreateSwapChainForHwnd(queue.Get(), hwnd, &scd, nullptr, nullptr, &sc1),
              "CreateSwapChainForHwnd failed");
      checkHr(sc1.As(&swapChain), "QueryInterface(IDXGISwapChain3) failed");
      for (uint32_t i = 0; i < 2; ++i) {
        checkHr(swapChain->GetBuffer(i, IID_PPV_ARGS(&backBuffers[i])), "GetBuffer failed");
      }

      D3D12_HEAP_PROPERTIES hp{};
      hp.Type = D3D12_HEAP_TYPE_DEFAULT;
      D3D12_RESOURCE_DESC td{};
      td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
      td.Width = opt.outWidth;
      td.Height = opt.outHeight;
      td.DepthOrArraySize = 1;
      td.MipLevels = 1;
      td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
      td.SampleDesc = { 1, 0 };
      td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
      checkHr(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td,
                                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                              IID_PPV_ARGS(&displayTex)),
              "CreateCommittedResource(displayTex) failed");

      D3D12_DESCRIPTOR_HEAP_DESC hd{};
      hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
      hd.NumDescriptors = 1;
      hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
      checkHr(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&uavHeap)), "CreateDescriptorHeap failed");

      D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
      uavDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
      uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
      device->CreateUnorderedAccessView(displayTex.Get(), nullptr, &uavDesc, uavHeap->GetCPUDescriptorHandleForHeapStart());
    }

    // 8. Main Real-Time Loop (Interactive or Headless N frames)
    uint32_t frameIdx = 0;
    float animTime = 0.0f;
    auto prevWall = std::chrono::steady_clock::now();
    auto lastTitleUpdate = prevWall;
    double sumPtMs = 0.0, sumDnMs = 0.0, sumTotMs = 0.0;
    uint32_t statFrames = 0;

    while (state.running) {
      if (interactive) {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
          TranslateMessage(&msg);
          DispatchMessageW(&msg);
        }
        if (!state.running) break;
      } else if (frameIdx >= opt.headlessFrames) {
        break;
      }

      if (state.requestModeSwitch) {
        state.requestModeSwitch = false;
        state.mode = (state.mode == FilterMode::Spatial) ? FilterMode::Temporal : FilterMode::Spatial;
        ensureDenoiserForMode(state.mode, state.liteTier).resetHistory();
        state.requestHistoryReset = true;
        std::cout << "[Mode Switch] Active OIDN 3 mode: "
                  << (state.mode == FilterMode::Temporal ? temporalTierName(state.liteTier) : "Spatial (K=5)") << "\n";
      }

      if (state.requestLiteSwitch) {
        state.requestLiteSwitch = false;
        state.mode = FilterMode::Temporal;
        int nextTier = (state.liteTier + 1) % 3;
        if (nextTier == 1 && !std::filesystem::exists(opt.liteWeights))  nextTier = 2;
        if (nextTier == 2 && !std::filesystem::exists(opt.liteBWeights)) nextTier = 0;
        state.liteTier = nextTier;
        ensureDenoiserForMode(state.mode, state.liteTier).resetHistory();
        state.requestHistoryReset = true;
        std::cout << "[Lite Switch] Active Temporal model: "
                  << (state.liteTier == 1 ? "Lite-A (mca=64, mc=64, ec0=64, dc0=64)"
                    : state.liteTier == 2 ? "Lite-B (mca=32, mc=64, ec0=48, ec1=64, ec2=96, dc0=64)"
                                          : "Normal (full OIDN 3)") << "\n";
      }

      if (state.requestDemodSwitch) {
        state.requestDemodSwitch = false;
        state.demodulate = !state.demodulate;
        activeDemodulate = state.demodulate;
        if (spatialDenoiser)       spatialDenoiser->setDemodulate(state.demodulate);
        if (temporalDenoiser)      temporalDenoiser->setDemodulate(state.demodulate);
        if (liteTemporalDenoiser)  liteTemporalDenoiser->setDemodulate(state.demodulate);
        if (liteBTemporalDenoiser) liteBTemporalDenoiser->setDemodulate(state.demodulate);
        ensureDenoiserForMode(state.mode, state.liteTier).setDemodulate(state.demodulate);
        state.requestHistoryReset = true;
        std::cout << "[Demodulate Switch] Pyramid Albedo Demodulation: "
                  << (state.demodulate ? "ON" : "OFF") << "\n";
      }

      bool resetPrev = false;
      if (state.requestHistoryReset) {
        state.requestHistoryReset = false;
        ensureDenoiserForMode(state.mode, state.liteTier).resetHistory();
        resetPrev = true;
      }

      auto now = std::chrono::steady_clock::now();
      float dt = std::chrono::duration<float>(now - prevWall).count();
      prevWall = now;
      if (!state.paused) {
        animTime += interactive ? std::min(dt, 0.05f) : (1.0f / 60.0f);
      }

      const bool isTemporal = (state.mode == FilterMode::Temporal);
      const uint32_t activeOutW = isTemporal ? opt.outWidth  : opt.width;
      const uint32_t activeOutH = isTemporal ? opt.outHeight : opt.height;

      // Record single frame: TLAS Update -> 1-Dispatch RayQuery PT -> OIDN 3 Denoise -> Tonemap/Present
      checkHr(cmdAlloc->Reset(), "Frame cmdAlloc->Reset failed");
      checkHr(cmdList->Reset(cmdAlloc.Get(), nullptr), "Frame cmdList->Reset failed");

      cmdList->EndQuery(queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);

      // (A) Update scene & rebuild TLAS
      cmdList->BeginEvent(1, "RayQuery_PathTrace_1Dispatch", 27);
      float jitterX = 0.0f, jitterY = 0.0f;
      scene.updateAndBuildTlas(cmdList.Get(), animTime, opt.width, opt.height,
                               frameIdx, state.spp, opt.maxBounces,
                               isTemporal, state.iblEnabled, opt.iblIntensity,
                               resetPrev, jitterX, jitterY);

      // Transition G-Buffer + Lighting buffers to UAV
      if (gBufState != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
        D3D12_RESOURCE_BARRIER bars[7]{};
        for (int i = 0; i < 7; ++i) {
          bars[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
          bars[i].Transition = { gBuffers[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 gBufState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
        }
        cmdList->ResourceBarrier(7, bars);
        gBufState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
      }

      // (B) 1-Dispatch RayQuery Path Tracing (Bounded VNDF Smith-GGX + 2D CDF IBL MIS) + Full G-Buffer Output
      cmdList->SetComputeRootSignature(rsPathTrace.Get());
      cmdList->SetPipelineState(psoPathTrace.Get());
      cmdList->SetComputeRootConstantBufferView(0, scene.cbGpuAddress());
      cmdList->SetComputeRootShaderResourceView(1, scene.tlasGpuAddress());
      cmdList->SetComputeRootShaderResourceView(2, scene.verticesGpuAddress());
      cmdList->SetComputeRootShaderResourceView(3, scene.indicesGpuAddress());
      cmdList->SetComputeRootShaderResourceView(4, scene.instancesGpuAddress());
      cmdList->SetComputeRootShaderResourceView(5, scene.iblEnvGpuAddress());
      cmdList->SetComputeRootShaderResourceView(6, scene.iblMarginalCdfGpuAddress());
      cmdList->SetComputeRootShaderResourceView(7, scene.iblCondCdfGpuAddress());
      cmdList->SetComputeRootShaderResourceView(8, scene.iblPdfGpuAddress());
      for (uint32_t i = 0; i < 7; ++i) {
        cmdList->SetComputeRootUnorderedAccessView(9 + i, gBuffers[i]->GetGPUVirtualAddress());
      }
      cmdList->Dispatch((opt.width + 7u) / 8u, (opt.height + 7u) / 8u, 1u);
      cmdList->EndEvent();

      cmdList->EndQuery(queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);

      // Transition G-Buffer + Lighting buffers UAV -> SRV, and gDenoised -> UAV
      {
        D3D12_RESOURCE_BARRIER bars[8]{};
        uint32_t nBars = 0;
        for (int i = 0; i < 7; ++i) {
          bars[nBars].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
          bars[nBars].Transition = { gBuffers[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                     gBufState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
          nBars++;
        }
        gBufState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

        if (gDenoisedState != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
          bars[nBars].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
          bars[nBars].Transition = { gDenoised.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                     gDenoisedState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
          nBars++;
          gDenoisedState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        }
        cmdList->ResourceBarrier(nBars, bars);
      }

      // (C) Zero-Copy GPU-Resident OIDN 3 Denoising (Spatial or Temporal!)
      if (state.denoiseEnabled) {
        Denoiser& activeDenoiser = ensureDenoiserForMode(state.mode, state.liteTier);
        GpuFrameInputs gpuIn{};
        gpuIn.color          = gColor.Get();
        gpuIn.albedo         = gAlbedo.Get();
        gpuIn.specularAlbedo = gSpecAlbedo.Get();
        gpuIn.normal         = gNormal.Get();
        gpuIn.roughness      = gRoughness.Get();
        gpuIn.depth          = gDepth.Get();
        gpuIn.motionBack     = gMotion.Get();
        gpuIn.output         = gDenoised.Get();
        gpuIn.srcWidth       = static_cast<int>(opt.width);
        gpuIn.srcHeight      = static_cast<int>(opt.height);
        gpuIn.outWidth       = static_cast<int>(activeOutW);
        gpuIn.outHeight      = static_cast<int>(activeOutH);
        gpuIn.channels       = 3;
        gpuIn.jitterX        = jitterX;
        gpuIn.jitterY        = jitterY;
        gpuIn.motionScaleX   = 1.0f;
        gpuIn.motionScaleY   = 1.0f;
        gpuIn.resetHistory   = resetPrev;
        activeDenoiser.recordGpu(cmdList.Get(), gpuIn);
      }

      cmdList->EndQuery(queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);

      // (D) ACES Tonemap + Split-Screen / AOV Visualization -> SwapChain Present
      if (interactive) {
        D3D12_RESOURCE_BARRIER toSrv{};
        toSrv.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        toSrv.Transition = { gDenoised.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                             gDenoisedState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        cmdList->ResourceBarrier(1, &toSrv);
        gDenoisedState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

        cmdList->BeginEvent(1, "Tonemap_Present", 16);
        ID3D12DescriptorHeap* heaps[] = { uavHeap.Get() };
        cmdList->SetDescriptorHeaps(1, heaps);
        cmdList->SetComputeRootSignature(rsPresent.Get());
        cmdList->SetPipelineState(psoPresent.Get());

        PresentCB pcb{};
        pcb.outW       = opt.outWidth;
        pcb.outH       = opt.outHeight;
        pcb.srcW       = opt.width;
        pcb.srcH       = opt.height;
        pcb.viewMode   = (!state.denoiseEnabled && state.viewMode == 0) ? 1u : state.viewMode;
        pcb.splitMode  = (state.denoiseEnabled && state.splitMode) ? 1u : 0u;
        pcb.exposure   = 0.85f;
        pcb.splitRatio = 0.5f;

        // If Spatial mode is active when outW != width, sample from activeOutW/H or match buffers
        if (!isTemporal && (opt.outWidth != opt.width || opt.outHeight != opt.height)) {
          // Spatial denoised buffer has dimensions opt.width x opt.height
          pcb.outW = opt.width;
          pcb.outH = opt.height;
        }

        cmdList->SetComputeRoot32BitConstants(0, sizeof(pcb) / 4, &pcb, 0);
        cmdList->SetComputeRootShaderResourceView(1, gDenoised->GetGPUVirtualAddress());
        cmdList->SetComputeRootShaderResourceView(2, gColor->GetGPUVirtualAddress());
        cmdList->SetComputeRootShaderResourceView(3, gAlbedo->GetGPUVirtualAddress());
        cmdList->SetComputeRootShaderResourceView(4, gNormal->GetGPUVirtualAddress());
        cmdList->SetComputeRootShaderResourceView(5, gRoughness->GetGPUVirtualAddress());
        cmdList->SetComputeRootShaderResourceView(6, gDepth->GetGPUVirtualAddress());
        cmdList->SetComputeRootShaderResourceView(7, gMotion->GetGPUVirtualAddress());
        cmdList->SetComputeRootDescriptorTable(8, uavHeap->GetGPUDescriptorHandleForHeapStart());
        cmdList->Dispatch((pcb.outW + 7u) / 8u, (pcb.outH + 7u) / 8u, 1u);

        UINT bbIdx = swapChain->GetCurrentBackBufferIndex();
        ID3D12Resource* bb = backBuffers[bbIdx].Get();

        D3D12_RESOURCE_BARRIER preCopy[2]{};
        preCopy[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        preCopy[0].Transition = { displayTex.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE };
        preCopy[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        preCopy[1].Transition = { bb, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                  D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST };
        cmdList->ResourceBarrier(2, preCopy);

        cmdList->CopyResource(bb, displayTex.Get());

        D3D12_RESOURCE_BARRIER postCopy[2]{};
        postCopy[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        postCopy[0].Transition = { displayTex.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                  D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
        postCopy[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        postCopy[1].Transition = { bb, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                  D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT };
        cmdList->ResourceBarrier(2, postCopy);
        cmdList->EndEvent();
      }

      cmdList->EndQuery(queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 3);
      cmdList->ResolveQueryData(queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 4, queryReadback.Get(), 0);

      checkHr(cmdList->Close(), "Frame cmdList->Close failed");
      ID3D12CommandList* lists[] = { cmdList.Get() };
      queue->ExecuteCommandLists(1, lists);

      if (interactive) {
        checkHr(swapChain->Present(opt.vsync ? 1 : 0, 0), "Present failed");
      }
      waitGpuIdle();

      // Read GPU timestamps
      uint64_t ts[4]{};
      void* pTs = nullptr;
      D3D12_RANGE r{ 0, sizeof(ts) };
      if (SUCCEEDED(queryReadback->Map(0, &r, &pTs))) {
        std::memcpy(ts, pTs, sizeof(ts));
        D3D12_RANGE e{ 0, 0 };
        queryReadback->Unmap(0, &e);
      }
      double toMs = (tsFreq > 0) ? (1000.0 / static_cast<double>(tsFreq)) : 0.0;
      double ptMs  = (ts[1] >= ts[0]) ? (ts[1] - ts[0]) * toMs : 0.0;
      double dnMs  = (ts[2] >= ts[1]) ? (ts[2] - ts[1]) * toMs : 0.0;
      double totMs = (ts[3] >= ts[0]) ? (ts[3] - ts[0]) * toMs : 0.0;

      if (frameIdx > 0 || !interactive) {
        sumPtMs += ptMs;
        sumDnMs += dnMs;
        sumTotMs += totMs;
        statFrames++;
      }

      if (interactive && std::chrono::duration<double>(now - lastTitleUpdate).count() >= 0.35 && statFrames > 0) {
        double avgPt  = sumPtMs / statFrames;
        double avgDn  = sumDnMs / statFrames;
        double avgTot = sumTotMs / statFrames;
        double fps    = (avgTot > 0.01) ? (1000.0 / avgTot) : 0.0;
        static const wchar_t* kViews[] = { L"Denoised", L"Noisy", L"Albedo", L"Normal", L"Rough/Depth", L"Motion" };
        const wchar_t* viewStr = (state.viewMode == 0 && state.splitMode && state.denoiseEnabled)
                                     ? L"Split(Noisy|Denoised)"
                                     : (!state.denoiseEnabled && state.viewMode == 0 ? L"Noisy(Bypass)" : kViews[state.viewMode]);
        wchar_t title[256];
        swprintf_s(title,
                   L"OIDN 3 DX12 RayQuery | %ls%ls | %ls | %ux%u->%ux%u | %u spp | IBL:%ls | PT %.2fms + OIDN3 %.2fms = %.2fms (%.0f FPS) [M:Mode L:Lite A:Demod S:Split I:IBL +/-:SPP]",
                   isTemporal ? (state.liteTier == 1 ? L"Temporal-LiteA(K=3)" : (state.liteTier == 2 ? L"Temporal-LiteB(K=3)" : L"Temporal(K=3)")) : L"Spatial(K=5)",
                   state.demodulate ? L"+Demod" : L"",
                   viewStr, opt.width, opt.height, activeOutW, activeOutH, state.spp,
                   state.iblEnabled ? L"ON" : L"OFF",
                   avgPt, avgDn, avgTot, fps);
        SetWindowTextW(hwnd, title);
        sumPtMs = sumDnMs = sumTotMs = 0.0;
        statFrames = 0;
        lastTitleUpdate = now;
      }

      frameIdx++;
    }

    if (!interactive && statFrames > 0) {
      double avgPt  = sumPtMs / statFrames;
      double avgDn  = sumDnMs / statFrames;
      double avgTot = sumTotMs / statFrames;
      std::printf("Headless %u frames (%s, %ux%u -> %ux%u, %u spp):\n",
                  frameIdx, state.mode == FilterMode::Temporal ? "Temporal" : "Spatial",
                  opt.width, opt.height,
                  state.mode == FilterMode::Temporal ? opt.outWidth : opt.width,
                  state.mode == FilterMode::Temporal ? opt.outHeight : opt.height,
                  state.spp);
      std::printf("  RayQuery PathTrace (1 Dispatch): %.2f ms\n", avgPt);
      std::printf("  OIDN 3 Denoiser (Zero-Copy GPU): %.2f ms\n", avgDn);
      std::printf("  Total GPU Frame Time           : %.2f ms (%.1f FPS)\n",
                  avgTot, avgTot > 0.01 ? 1000.0 / avgTot : 0.0);
    }

    // Optional EXR export of last rendered frame (Noisy, Denoised, Albedo, Normal)
    if (!opt.savePrefix.empty()) {
      const uint32_t outW = (state.mode == FilterMode::Temporal) ? opt.outWidth  : opt.width;
      const uint32_t outH = (state.mode == FilterMode::Temporal) ? opt.outHeight : opt.height;
      saveGpuFloatBufferAsExr(device.Get(), queue.Get(), cmdAlloc.Get(), cmdList.Get(),
                              fence.Get(), fenceEvent, fenceValue,
                              gColor.Get(), gBufState, opt.width, opt.height, 3,
                              opt.savePrefix + "_noisy.exr");
      if (state.denoiseEnabled) {
        saveGpuFloatBufferAsExr(device.Get(), queue.Get(), cmdAlloc.Get(), cmdList.Get(),
                                fence.Get(), fenceEvent, fenceValue,
                                gDenoised.Get(), gDenoisedState, outW, outH, 3,
                                opt.savePrefix + "_denoised.exr");
      }
      saveGpuFloatBufferAsExr(device.Get(), queue.Get(), cmdAlloc.Get(), cmdList.Get(),
                              fence.Get(), fenceEvent, fenceValue,
                              gAlbedo.Get(), gBufState, opt.width, opt.height, 3,
                              opt.savePrefix + "_albedo.exr");
      saveGpuFloatBufferAsExr(device.Get(), queue.Get(), cmdAlloc.Get(), cmdList.Get(),
                              fence.Get(), fenceEvent, fenceValue,
                              gNormal.Get(), gBufState, opt.width, opt.height, 3,
                              opt.savePrefix + "_normal.exr");
    }

    waitGpuIdle();
    CloseHandle(fenceEvent);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "ERROR: " << ex.what() << "\n";
    return 1;
  }
}
