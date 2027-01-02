# Temporal Lite Model Distillation & Albedo Demodulation Notes

**English** | [日本語](lite_distillation.ja.md)

This document summarizes the **Temporal Lite model support (Lite-A / Lite-B)**, the **dataset-free AVX2 weight-to-weight recurrent distillation tool (`tools/distill_lite_tza.cpp`)**, and the **experimental Pyramid Albedo Demodulation (`--demodulate` / `A` hotkey)** added to `oidn3_dx12`.

---

## 1. Summary of Changes

| Area | Files | Key Changes |
|---|---|---|
| **Public API** | `include/oidn3_dx12.h` | Added `DeviceConfig::enableDemodulate` and `Denoiser::setDemodulate(bool)` |
| **DX12 Runtime** | `src/kpunet_dx12.cpp` | Auto-detects `embedMidC`, `embedOutC`, and per-layer channel dims from `.tza`; dispatches Lite-A/B PSOs; adds `bufDemodAlbedoA/B` history buffers |
| **InputEmbed Shaders** | `shaders/embed_linalg.hlsl`, `shaders/embed_fallback.hlsl` | Compile-time `EMBED_MID_C` (64 / 32) and `EMBED_OUT_C` (32 / 16) specializations across Thread+MulOptimal, Wave32, and SM 6.6 Fallback |
| **3×3 Conv Shader** | `shaders/conv3x3_linalg.hlsl` | Added `CONV3X3_OC_TILE=64` (8-Wave `[256]`) and `48` (6-Wave `[192]`) variants plus `IC=48` (non-multiple of 32) halo load guards |
| **Fused 1×1 Shaders** | `shaders/conv1x1_fused_linalg.hlsl`, `shaders/conv1x1_fused_fallback.hlsl` | Added `FUSE_MC=128` (`IC=OC=64`: Enc/Dec0/Dec) and `FUSE_MC=96` (`IC=OC=48`: Enc, 6-Wave `[192]`) fused kernels |
| **Albedo Demodulation** | `shaders/input_pyramid.hlsl`, `shaders/output_filter.hlsl` | Color-path effective Albedo division + temporally reprojected Albedo history (FP16×4) in `InputPyramid`, remodulation at L0 in `OutputFilter` |
| **Distillation Tool** | `tools/distill_lite_tza.cpp` | AVX2 + multi-threaded 21-step recurrent synthetic rollout distillation (`--preset lite-a|lite-b`, `--dc0`, `--d0m`, `--distill-all`, `--k-exact`, `--slice-mcb`) |
| **Build** | `CMakeLists.txt` | Added Lite-A/B DXIL shader targets and `distill_lite_tza` executable |
| **DXR Sample** | `sample/main.cpp` | Added `--lite`, `--lite-b`, `--lite-weights`, `--lite-b-weights`, `--demodulate`, plus live **`L`** (Normal → Lite-A → Lite-B) and **`A`** (Demod ON/OFF) hotkeys |

---

## 2. Temporal Lite Channel Configurations

Roughly 76% of OIDN 3 Temporal (`rtvtdu`) MACs reside in L0 (`enc0` / `dec0`). Preserving U-Net additive skip coupling (`dc1=mc`, `dc2=ec0`, `dc3=ec1`, `ec4b=ec2`) and 16-channel WMMA/DP4A alignment:

| Model | `mca / mcb (mc)` | `ec0` | `ec1 / ec2 / ec3 / ec4a` | `dc0 (d0m)` | Notes |
|---|---|---|---|---|---|
| **Full Temporal** | `64 / 32 (128)` | 96 | `96 / 128 / 128 / 192` | `128 (256)` | Official baseline |
| **Lite-A** | `64 / 16 (64)` | 64 | `96 / 128 / 128 / 192` | `64 (128)` | L0-only reduction |
| **Lite-B (`dc0=64`)** | `32 / 16 (64)` | 48 | `64 / 96 / 128 / 192` | `64 (128)` | Fastest variant (LinAlg **4.45 ms**) |
| **Lite-B (`dc0=128`, Recommended)** | `32 / 16 (64)` | 48 | `64 / 96 / 128 / 192` | `128 (256)` | Compact Enc/Mid + full-capacity fused `dec0` (eliminates 2×2 boiling & ghosting, **5.42 ms**) |

Output feature channel counts consumed by `InputPyramid` / `OutputFilter` (30ch finest, 14ch middle, 9ch coarsest) are unchanged.

---

## 3. AVX2 Weight-to-Weight Recurrent Distillation (`tools/distill_lite_tza.cpp`)

Produces a quantized student `.tza` from the official teacher `.tza` in **~8–10 seconds** on CPU (32 threads + AVX2 `_mm256_maddubs_epi16` / FMA) with **zero external training dataset** (the DXR sample is used strictly for held-out evaluation):

1. **21-Step Teacher E3M4 Recurrent Rollout**: Generates 96 synthetic 64×64 temporal patches (edges, checkerboards, 1 spp MC noise, fireflies, moving soft shadows, moving specular highlights on static low-roughness metals, zero-depth-slope architectural corners, and disocclusions), running exact Teacher E3M4 (`÷32`) + 3×3 input resampling (`fe[20..28]`) across `targetAge ∈ {0, 1, 3, 7, 20}` with exact `disocclusion.hlsl` polarity (`1.0` = valid history, `0.0` = disoccluded/first-frame).
2. **Hybrid Exact-Sparse + Residual RRR `embed.conv_b` Distillation**: Builds a $32 \times 32$ downstream consumer Gram metric (`enc0.spat`, `dec0.spat`, `dec1.expd/fe`), keeping the top 12 sparse ReLU zero-gate channels while compressing 45% of the remaining 20 channels' energy into 4 RRR channels with shared `[2..150]` scaling to prevent `dec_add0` 255 saturation.
3. **Sequential Quantized-U8 Cascaded Ridge Regression**: Propagates actual quantized student U8 activations layer-by-layer with interior-only 3×3 Gram accumulation (removing 1px synthetic patch border bias), centered-variance adaptive ridge scaling, shift-invariant `fe_conv` softmax centering, **3.5× G-Buffer edge weighting**, **5.0× disocclusion rejection weighting** (`w_eff = 0.0286` = 97.1% rejection on disoccluded pixels), and Gram-weighted optimal INT8 clipping + mean bias correction.
4. **Full-Capacity Fused `dec0` (`dc0=128, d0m=256`)**: Because `dec0.fe_conv` predicts 120 logits (`30ch × 2×2 pixel-shuffle`), restoring full capacity to `dec0` (reusing `psoConv1x1FusedDec0_256`) drops `dec0.fe_conv relRMSE` from **`34.5% → 27.7%`**, removing 2×2 subpixel boiling on disoccluded surfaces while keeping the compact Lite-B encoder/mid-U-Net speed advantage.

---

## 4. Experimental Pyramid Albedo Demodulation (`--demodulate` / `A` Hotkey)

Sharpens high-contrast Albedo boundaries (checkerboard floors, wall-floor corners) without altering U-Net feature distributions:
- `InputEmbed` (26ch) and `bufHistOutput` remain modulated linear HDR so U-Net weights stay in-distribution.
- `shaders/input_pyramid.hlsl` resamples `effAlbedo = max(InAlbedo + InSpecAlbedo, 0.05)` with learned 3×3 `fe[20..28]` weights, temporally reprojects & accumulates `OutHistAlbedo` (FP16×4), and divides `outVal.xyz /= effAlbedo` before L0–L4 reduction.
- `shaders/output_filter.hlsl` remodulates `outVal.xyz *= effAlbedo` at L0 (`isFinest != 0 && demodulate != 0`).
- Standalone GPU overhead: **~`+0.15–0.35 ms`** at 1080p, 0 D3D12 Debug Layer warnings.

---

## 5. Benchmarks & Quality (AMD Radeon RX 9060 XT)

### GPU Performance (DXR 1.1 RayQuery Sample, `1280×720 → 1920×1080`, 1 spp, Headless)

| Model | Backend | Demod | OIDN 3 Time | Total GPU (PT+OIDN) | FPS |
|---|---|---|---:|---:|---:|
| **Full Temporal** | `SM6.10 LinAlg` | OFF | 8.26 ms | 9.49 ms | 105.3 |
| **Lite-A** (`dc0=64`) | `SM6.10 LinAlg` | OFF / ON | 4.92 / 5.16 ms | 6.14 / 6.37 ms | 162.9 / 157.1 |
| **Lite-B** (`dc0=64`) | `SM6.10 LinAlg` | OFF / ON | **4.45 / 4.73 ms** | **5.63 / 5.92 ms** | **177.5 / 169.0** |
| **Lite-B** (`dc0=128`, Recommended) | `SM6.10 LinAlg` | OFF / ON | **5.42 / 5.77 ms** | **6.65 / 6.98 ms** | **150.4 / 143.2** |
| **Lite-B** (`dc0=64`) | `SM6.6 Fallback` | OFF | 10.02 ms | 11.22 ms | 89.2 |
| **Lite-B** (`dc0=128`, Recommended) | `SM6.6 Fallback` | OFF | 13.47 ms | 14.71 ms | 68.0 |

### Quality vs Full Teacher (DXR Sample 1 spp, Frame 30 / Frame 120, Demod ON)

| Model | `dec0.fe` relRMSE | F30 Full MAD | F30 Sphere Ghost | F30 WhiteWall | F120 Full MAD | F120 RedWall-Floor | F120 GreenWall-Floor | F120 GoldCube |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lite-A (Full Distill) | 32.1% | 0.01989 | 19.49 dB | 32.68 dB | 0.02006 | 35.07 dB | 31.25 dB | 23.53 dB |
| Lite-B (`dc0=64`, RRR) | 33.4% | 0.01880 | 18.09 dB | 34.65 dB | 0.01919 | 37.06 dB | 36.43 dB | 23.00 dB |
| **Lite-B (`dc0=128`, Recommended)** | **27.7%** | **0.01434** | **19.13 dB** | **38.04 dB** | **0.01486** | **41.29 dB** | **39.55 dB** | **24.93 dB** |

---

## 6. Usage

```powershell
# 1. Distill the recommended Lite-B (dc0=128, d0m=256) weights from the official Teacher .tza (~9 s)
.\build\distill_lite_tza.exe --preset lite-b --dc0 128 --d0m 256

# 2. Launch the DXR sample with Lite-B + Albedo Demodulation (press L to cycle models, A to toggle Demod)
.\build\oidn3_dx12_sample.exe --mode temporal --lite-b --demodulate --width 1280 --height 720 --out-width 1920 --out-height 1080 --spp 1 --split
```
