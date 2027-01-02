# OIDN 3 DirectX 12 LinearAlgebra Port (`oidn3_dx12`)

**English** | [日本語](README.ja.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A standalone C++20 DirectX 12 port of the **Intel® Open Image Denoise 3** ([`RenderKit/oidn` `oidn3` branch](https://github.com/RenderKit/oidn/tree/oidn3)) **Kernel-Predicting U-Net (KPU-Net)** denoiser using **DirectX 12 Agility SDK 1.621.0 / Shader Model 6.10 `dx::linalg::Matrix`**, bundled with a **real-time DXR 1.1 `RayQuery` path-tracing sample** (`sample/`).

Built purely on standard DirectX 12 (SM 6.10 LinearAlgebra), the same codebase runs across **AMD (RDNA 4), NVIDIA, and Intel GPUs**, **Microsoft WARP 1.0.23**, and **SM 6.6 DP4A fallback** hardware.

> Built with **Gemini Neon**.

![Real-Time DXR 1.1 RayQuery Path Tracing (Left: 1 spp Noisy) vs OIDN 3 SM 6.10 Temporal 1.5x Denoised 1080p at 87 FPS (Right)](docs/sample_preview.jpg)
*Real-time interactive sample on AMD Radeon RX 9060 XT (`1280×720 → 1920×1080` Temporal 1.5×, 1 spp DXR 1.1 RayQuery + Bounded VNDF Smith–GGX + HDR IBL MIS + Zero-Copy GPU OIDN 3: **87 FPS** in-window / **104 FPS** headless).*

---

## Real-Time RayQuery Path-Tracing Sample (`sample/`)

The included [`sample/`](sample/README.md) application (`oidn3_dx12_sample`) demonstrates end-to-end real-time path tracing and zero-copy GPU denoising on a single shared `ID3D12Device` / `ID3D12CommandQueue` / `ID3D12GraphicsCommandList`:

- **1-Dispatch DXR 1.1 `RayQuery` Path Tracer** (`sample/shaders/pathtrace_rayquery.hlsl`):
  - Outputs HDR noisy lighting + full OIDN 3 G-Buffer (`Color`, `Albedo`, `SpecAlbedo`, `Normal`, `Roughness`, `Depth`, and 2.5D backward `Motion` vectors) in **one compute dispatch**.
  - **Bounded VNDF Sampling for the Smith–GGX BRDF** (Eto & Tokuyoshi, SIGGRAPH Asia 2023) with height-correlated Smith G2 and one-sample diffuse/specular mixture MIS.
  - **Equirectangular HDR IBL Importance Sampling** (2D Marginal + Conditional CDF with `sin(θ)` solid-angle Jacobian + Power-Heuristic MIS). Includes a built-in procedural HDR sky/sun/studio IBL and supports custom `.exr` HDRIs via `--ibl <env.exr>`.
  - Configurable sample count via `--spp <N>` and live `+` / `-` hotkeys (`1..64` spp).
- **Zero-Copy GPU-Resident OIDN 3 (`Denoiser::recordGpu`)**:
  - Records the entire OIDN 3 inference graph directly onto the sample's command list with zero CPU-GPU copies.
  - Live **Spatial (`K=5`) ↔ Temporal (`K=3`, up to 3× upscaling + Halton jitter)** switching via `--mode` or the **`M`** hotkey, distilled Lite Temporal models (**Lite-A / Lite-B** via **`L`**), experimental Pyramid Albedo Demodulation (**`A`**), split-screen comparison (**`S`**), IBL toggle (**`I`**), and G-Buffer AOV views (**`1`–`6`**). See [docs/lite_distillation.md](docs/lite_distillation.md) for details.

---

## Architecture Overview

Implements the complete OIDN 3 Spatial (`rtvsd`) and Temporal+Upscaling (`rtvtdu`) pipelines in C++20 and HLSL:

1. **TZA v3 Weight Loader & GPU Matrix Layout Conversion (`src/tza_loader.cpp`, `src/kpunet_dx12.cpp`, `src/dx12_context.cpp`)**
   - Loads official OIDN 3 `.tza` v3 weight archives (`rtvsd_col_alb_nrm_i8.tza`, `rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza`).
   - Converts FP16 `InputEmbed` weights via `ConvertLinearAlgebraMatrix` to **`MatrixLayout::MulOptimal`** (Thread scope / Cooperative Vector) or `ColumnMajor` (Wave scope).
   - Packs INT8 convolution weights into **`[IC/16][tap][OC][16]` K-Sliced ColumnMajor** (`stride = 16 B`) so 16×16 WMMA `matB` loads coalesce into 2 contiguous L0 cache lines.
2. **Pre-Processing**
   - **Autoexposure** (`shaders/autoexposure.hlsl`): 16×16 bin luminance average, log2 geometric mean, temporal smoothing.
   - **Disocclusion** (`shaders/disocclusion.hlsl`): 3×3 min-depth dilation, depth slope, bilinear temporal disocclusion mask.
   - **InputEmbed** (`shaders/embed_linalg.hlsl` / `embed_fallback.hlsl`): PU transfer function, AOV sanitization, 16-tap Catmull-Rom history warp (native `vector<float16_t, 4>` 8 B/px history/warp buffers), FP16 1×1 `conv_a` → ReLU → `conv_b` → LSQ UINT8 quantization → 2×2 pixel-unshuffle. Uses **SM 6.10 `MatrixScope::Thread + MatrixLayout::MulOptimal` (`F16×F16→F16`)** by default (4 waves `[128]`, 1 thread = 1 pixel, 0 B activation LDS; `--no-thread-mulopt-f16` switches to the bit-exact F32-accumulated Wave32 path).
3. **KPU-Net Feature Extractor (`UNetFE`)**
   - **3×3 Spatial Convolution (`shaders/conv3x3_linalg.hlsl`)**: `Matrix<U8,16,16> × Matrix<I8,16,16> → Matrix<I32,16,16>` with optional fused `UpsampleAdd`. Wave32 path uses **`8×16` large tiles** (`10×18` halo), 12-Wave (`OC=96`) / 16-Wave (`OC=128`), K=32 halo loads, sliding-window `matA` reuse, compile-time static `IC`/`OC` specializations (`ic32_oc128`, `ic128_oc128`, `upsrc_ic128_oc128`), and a 2-barrier `gsC` 512-thread `Store4` epilogue.
   - **Fused 1×1 + Pool / FeConv (`shaders/conv1x1_fused_linalg.hlsl`, `shaders/conv1x1_fused_dec0_thread.hlsl`)**: Fuses `expd_conv` + `proj_conv` (+ residual) + `maxpool2x2` / `fe_conv` (+ E3M4 + 2×2 pixel-shuffle) in LDS, eliminating intermediate VRAM round-trips. Uses a **2-buffer LDS layout (`gsMid` + `gsC` only: `16.5 KB` for `MC=256` [7 WGs/WGP] / `10.5 KB` for `MC=192`)** with hybrid residual handling (VGPR residual cache on Encoder, L2-hot `InSrc` on Decoder). Includes opt-in `--thread-mulopt-i8` (`MatrixScope::Thread + MulOptimal U8×I8→I32` for `dec0`, verified bit-exact on WARP 1.0.23; disabled by default pending AMD driver PSO fix).
   - **SM 6.6 DP4A Fallback (`shaders/embed_fallback.hlsl`, `shaders/conv3x3_fallback.hlsl`, `shaders/conv1x1_fallback.hlsl`, `shaders/conv1x1_fused_fallback.hlsl`)**: Optimized SM 6.6 compatible path (`--backend auto|linalg|fallback`) featuring specialized Spatial/Temporal `InputEmbed` (pre-unpacked K$-uniform F32 weights + 4 KB `gsPack` `Store4` epilogue), LDS-tiled `dot4add_i8packed` 3×3 convolutions, and fused 1×1+pool/fe kernels (100% bit-exact with scalar fallback).
4. **Multi-Scale Post-Processing & Barrier Batching**
   - **InputPyramid** (`shaders/input_pyramid.hlsl`): Split into `pyramid_build_spatial.dxil` / `pyramid_build_temporal.dxil`; builds all 5 pyramid levels (L0–L4) in **one `[16,16,1]` dispatch** in packed FP16×4 (`8 B/px`). Temporal path cooperatively caches the 3×3 `InColor` resample halo in LDS (`gsSrc`).
   - **OutputFilter** (`shaders/output_filter.hlsl`): Specialized for `OUTPUT_K=5` (Spatial) and `OUTPUT_K=3` (Temporal), with `16×16` WG, `gsFine`/`gsCoarse` LDS, in-place unrolled softmax, unused `fw1` load elimination on K=3, and packed FP16×4 history output.
   - **Batched Resource Barriers & Profiling**: Consolidated D3D12 transition barriers (`0` D3D12 Debug Layer warnings), PIX/RGP `BeginEvent`/`EndEvent` markers on every pass, GPU timestamp profiling (`--profile`), programmatic PIX capture (`--pix-capture`), and automatic shader PDB output (`shader_pdbs/`).

---

## Benchmarks (AMD Radeon RX 9060 XT / Agility SDK 1.621.0 / DXC 1.10.2611.19)

### Standalone Denoiser (`oidn3_dx12_cli`)

| Test Case | Backend | GPU Time | Quality |
|---|---|---:|---|
| **Spatial 1024×1024** (`rtvsd`) | `SM6.10 LinAlg` | **4.39 ms** (`min`) / 5.89 ms (2.2 GHz) | PSNR **43.19 dB** |
| **Spatial 1920×1080** (`rtvsd`) | `SM6.10 LinAlg` | **8.21 ms** (`min`) / 11.23 ms (2.2 GHz) | PSNR **44.68 dB** |
| **Temporal 1.5× (`1280×720→1920×1080`)** | `SM6.10 LinAlg` | **8.88 ms** (`min`) / 12.36 ms (2.2 GHz) | Bit-exact (`--no-thread-mulopt-f16`) |
| **Temporal 2× (`960×540→1920×1080`)** | `SM6.10 LinAlg` | **~8.9 ms** (Boost) / 12.11 ms (2.2 GHz) | Bit-exact (`--no-thread-mulopt-f16`) |
| **Spatial 1024×1024** (`rtvsd`) | `SM6.6 Fallback` | **10.80 ms** (`min`) / 11.63 ms (`median`) | Bit-exact vs Scalar |
| **Spatial 1920×1080** (`rtvsd`) | `SM6.6 Fallback` | **23.22 ms** (`min`) / 27.42 ms (`median`) | Bit-exact vs Scalar |
| **Temporal 2× (`640×360→1280×720`)** | `SM6.6 Fallback` | **11.26 ms** (`min`) / 11.32 ms (`median`) | Bit-exact vs Scalar |

<details>
<summary><strong>Optimization History</strong></summary>

#### SM 6.10 LinearAlgebra
| Stage | Spatial 1024² | Spatial 1080p | Key Change |
|---|---:|---:|---|
| Initial | 31.95 ms | 76.52 ms | 1×1 RowMajor baseline |
| Latest | **4.39 ms** (**7.3×**) | **8.21 ms** (**9.3×**) | Wave32 K-Sliced weights, 8×16 conv3x3 + static `IC`/`OC`, 2-buffer fused 1×1 LDS, Thread-scope `MulOptimal` F16 `InputEmbed` |

#### SM 6.6 Fallback
| Stage | Spatial 1024² | Spatial 1080p | Temporal 2× (720p out) | Key Change |
|---|---:|---:|---:|---|
| Scalar Baseline | 136.96 ms | — | — | Initial SM 6.6 scalar loops |
| DP4A Baseline | 67.64 ms | 139.44 ms | 67.35 ms | `dot4add_i8packed` INT8 convs |
| LDS + Fused 1×1 (PR #1) | 19.16 ms | 41.66 ms | 23.89 ms | LDS-tiled 3×3 & fused 1×1+pool/fe |
| Optimized `InputEmbed` | **10.80 ms** (**12.7×**) | **23.22 ms** (**6.0×**) | **11.26 ms** (**6.0×**) | Specialized Spatial/Temporal, K$-uniform F32 weights, 4 KB `gsPack` `Store4` |

</details>

### Real-Time RayQuery Sample (`oidn3_dx12_sample`, Zero-Copy GPU, Bounded VNDF + HDR IBL MIS)

| Mode | Resolution | SPP | RayQuery PT (1 Dispatch) | OIDN 3 (Zero-Copy GPU) | Total GPU Time | FPS |
|---|---|---:|---:|---:|---:|---:|
| **Spatial** | `1280×720 → 1280×720` | 1 | 1.28 ms | 3.70 ms | **4.98 ms** | **200.8 FPS** |
| **Spatial** | `1280×720 → 1280×720` | 4 | 4.37 ms | 3.43 ms | **7.80 ms** | **128.3 FPS** |
| **Temporal 1.5×** | `1280×720 → 1920×1080` | 1 | 1.27 ms | 8.34 ms | **9.61 ms** | **104.1 FPS** |
| **Temporal 1.5× (Lite-B `dc0=128`)** | `1280×720 → 1920×1080` | 1 | 1.23 ms | **5.42 ms** | **6.65 ms** | **150.4 FPS** |
| **Temporal 1.5× (Lite-B `dc0=64`)** | `1280×720 → 1920×1080` | 1 | 1.18 ms | **4.45 ms** | **5.63 ms** | **177.5 FPS** |
| **Temporal 1.5×** | `1280×720 → 1920×1080` | 4 | 4.38 ms | 8.06 ms | **12.44 ms** | **80.4 FPS** |
| **Spatial 1080p** | `1920×1080 → 1920×1080` | 1 | 1.94 ms | **7.50 ms** | **9.44 ms** | **105.9 FPS** |

*(1 spp vs 64 spp reference on the sample scene: Noisy `40.21 dB` → OIDN 3 Denoised **`54.16 dB`** [+13.95 dB]; 4 spp: `46.58 dB` → **`55.61 dB`**.)*

---

## Build Instructions

Fetch the third-party dependencies (OIDN 3 `oidn3` branch & weights, Agility SDK 1.621.0, DXC 1.10, WARP 1.0.23) and build with CMake:

```powershell
# 1. Fetch dependencies into third_party/
.\scripts\setup_deps.ps1

# 2. Configure & build (compiles all 44 HLSL shaders with DXC 1.10 + library + CLI + RayQuery sample)
cmake -B build -A x64
cmake --build build --config Release
```

All 44 shaders are compiled into `shaders/`, shader PDBs for PIX debugging into `shader_pdbs/`, and Agility SDK 1.621.0 (`D3D12Core.dll`) + WARP 1.0.23 (`d3d10warp.dll`) are copied automatically beside the executables.

---

## Quick Start Examples

### Real-Time RayQuery Sample (`oidn3_dx12_sample`)

```powershell
# Interactive Spatial mode (720p, 4 spp, Split-Screen, press 'M' to toggle Temporal live)
.\build\Release\oidn3_dx12_sample.exe --mode spatial --width 1280 --height 720 --spp 4 --split

# Interactive Temporal 1.5x Upscaling (720p -> 1080p, 1 spp, Split-Screen)
.\build\Release\oidn3_dx12_sample.exe --mode temporal --width 1280 --height 720 --out-width 1920 --out-height 1080 --spp 1 --split

# Load a custom equirectangular HDR EXR environment map for IBL
.\build\Release\oidn3_dx12_sample.exe --mode temporal --ibl path/to/env.exr --ibl-intensity 1.2 --spp 2 --split
```

Controls: **`M`** Spatial↔Temporal | **`S`** Split-Screen | **`D`** Denoise ON/OFF | **`I`** IBL ON/OFF | **`+`/`-`** SPP (1–64) | **`1`–`6`** AOV views | **`Space`** Pause | **`R`** Reset History

### Standalone Denoiser CLI (`oidn3_dx12_cli`)

```powershell
# Generate a synthetic 1080p noisy HDR EXR test scene
.\build\Release\oidn3_dx12_cli.exe --gen-test-scene test_scene_1080p 1920 1080

# Run on GPU with per-pass timestamp profiling
.\build\Release\oidn3_dx12_cli.exe --weights third_party/oidn/weights/rtvsd_col_alb_nrm_i8.tza `
  --color test_scene_1080p/color.exr --albedo test_scene_1080p/albedo.exr --normal test_scene_1080p/normal.exr `
  --output test_scene_1080p/denoised.exr --compare test_scene_1080p/reference.exr --iters 20 --profile

# Verify bit-exact parity on WARP 1.0.23 against the C++ CPU reference
.\build\Release\oidn3_dx12_cli.exe --warp --backend linalg --no-thread-mulopt-f16 `
  --color test_scene/color.exr --albedo test_scene/albedo.exr --normal test_scene/normal.exr `
  --output test_scene/denoised_warp.exr --verify-cpu --debug
```

---

## License & Third-Party Notices

- **Original code in this repository**: Licensed under the **[MIT License](LICENSE)** — free for commercial and non-commercial use, modification, and redistribution.
- **Third-party components & attributions**: Portions derived from **Intel® Open Image Denoise 3** (KPU-Net architecture, mathematical formulations/constants, and `.tza` pre-trained weights) remain governed by the **Apache License 2.0**, and other build-time dependencies (TinyEXR, miniz, DirectX 12 Agility SDK, DXC, WARP) remain governed by their respective licenses. See **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)** for full attributions.
