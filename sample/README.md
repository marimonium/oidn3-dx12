# Real-Time RayQuery Path Tracing + OIDN 3 DX12 Denoiser Sample

**English** | [日本語](README.ja.md)

A real-time path-tracing sample integrating DirectX 12 **DXR 1.1 `RayQuery` (1 Dispatch)** with the **OIDN 3 SM 6.10 LinearAlgebra denoiser (zero-copy GPU execution via `Denoiser::recordGpu`)** on a single shared `ID3D12Device` / `ID3D12CommandQueue` / `ID3D12GraphicsCommandList`.

![Real-Time DXR 1.1 RayQuery Path Tracing (Left: 1 spp Noisy) vs OIDN 3 SM 6.10 Temporal 1.5x Denoised 1080p at 87 FPS (Right)](../docs/sample_preview.jpg)
*AMD Radeon RX 9060 XT (`1280×720 → 1920×1080` Temporal 1.5×, 1 spp DXR 1.1 RayQuery + Bounded VNDF Smith–GGX + HDR IBL MIS + Zero-Copy GPU OIDN 3: **87 FPS** in-window / **104 FPS** headless).*

---

## Pipeline Overview (1 Frame = 1 Command List)

1. **Dynamic TLAS Update & HDR IBL 2D Importance Sampling (`sample/raytrace_scene.cpp`)**
   - Rebuilds the DXR 1.1 TLAS every frame for a seamless 6-second looping open-skylight architectural Cornell studio (checkerboard floor, rotating metallic gold cube, orbiting glossy blue ceramic sphere, static chrome mirror sphere, brushed rough copper pedestal, orbiting cyan emissive orb, floating overhead area light, and subtle orbiting camera).
   - **HDR IBL**: Generates a procedural HDR Sky + Sun + Studio equirectangular environment map (`256×128`) by default, or loads any custom equirectangular `.exr` HDRI via `--ibl <env.exr>`. Builds exact 2D Marginal / Conditional CDFs (including the `sin(θ)` solid-angle Jacobian) and normalized solid-angle PDF tables on startup.
2. **1-Dispatch RayQuery Path Tracing + G-Buffer Generation (`sample/shaders/pathtrace_rayquery.hlsl`)**
   - **Configurable Sample Count**: Supports any `--spp <N>` (`N >= 1`) via CLI and live `1..64` spp via `+` / `-` hotkeys.
   - **BRDF Sampling**: Implements **Bounded VNDF Sampling for the Smith–GGX BRDF** (Kenta Eto & Yusuke Tokuyoshi, SIGGRAPH Asia 2023) with height-correlated Smith G2 and one-sample diffuse/specular mixture MIS.
   - **IBL Importance Sampling + MIS**: Combines 2D CDF binary-search IBL NEE with indirect BRDF bounce sky hits using **Power-Heuristic MIS** (zero double-counting).
   - Outputs all 7 OIDN 3 buffers in **one compute dispatch (`cs_6_6` + `RayQuery`)**:
     - `OutColor` (HDR linear noisy radiance)
     - `OutAlbedo` (Albedo for Spatial / Diffuse Albedo for Temporal)
     - `OutSpecAlbedo` (Fresnel F0 / Specular Albedo)
     - `OutNormal` (world-space smooth unit normal in `[-1, 1]`)
     - `OutRoughness` (perceptual roughness in `[0, 1]`)
     - `OutDepth` (linear view-space depth)
     - `OutMotion` (OIDN 3 2.5D backward motion vector `(prevPx - currPx, prevPy - currPy, prevDepth - currDepth)`)
3. **Zero-Copy GPU-Resident OIDN 3 Denoising (`Denoiser::recordGpu`)**
   - Feeds the GPU G-Buffer and lighting directly into the OIDN 3 SM 6.10 LinearAlgebra pipeline with zero CPU-GPU copies.
   - Supports live **Spatial (`K=5`) ↔ Temporal (`K=3`, up to 3× upscaling + Halton sub-pixel jitter)** switching via `--mode` or the **`M`** key.
4. **ACES Filmic Tone Mapping & Inspection (`sample/shaders/present_tonemap.hlsl`)**
   - Real-time split-screen comparison (Left: noisy path tracing / Right: denoised) and G-Buffer AOV visualizations (Albedo / Normal / Roughness+Depth / 2.5D Motion).

---

## Usage Examples

```powershell
# 1. Interactive Spatial mode (1280x720, 4 spp, split-screen comparison)
.\build\Release\oidn3_dx12_sample.exe --mode spatial --width 1280 --height 720 --spp 4 --split

# 2. Interactive Temporal 1.5x upscaling (1280x720 -> 1920x1080, 1 spp, split-screen)
.\build\Release\oidn3_dx12_sample.exe --mode temporal --width 1280 --height 720 --out-width 1920 --out-height 1080 --spp 1 --split

# 3. Load a custom equirectangular HDR EXR environment map for IBL
.\build\Release\oidn3_dx12_sample.exe --mode temporal --ibl path/to/studio.exr --ibl-intensity 1.2 --spp 2 --split

# 4. Headless benchmark + EXR export (30 frames; saves Noisy/Denoised/Albedo/Normal EXRs)
.\build\Release\oidn3_dx12_sample.exe --mode temporal --width 1280 --height 720 --out-width 1920 --out-height 1080 `
  --spp 4 --headless 30 --save-prefix sample_out
```

## Interactive Window Controls

| Key | Action |
|---|---|
| `M` | Toggle **Spatial ↔ Temporal** live |
| `L` | Cycle Temporal model (**Normal → Lite-A → Lite-B**) |
| `A` | Toggle experimental **Pyramid Albedo Demodulation** ON / OFF |
| `D` | Toggle Denoiser ON / OFF |
| `S` | Toggle Split-Screen (Left: Noisy / Right: Denoised) |
| `I` | Toggle **HDR IBL Importance Sampling** ON / OFF |
| `1`–`6` | View mode (`1`: Denoised/Split, `2`: Noisy, `3`: Albedo, `4`: Normal, `5`: Roughness/Depth, `6`: Motion) |
| `Space` | Pause / Resume looping animation |
| `+` / `-` | Increase / Decrease **SPP (`1..64`)** |
| `R` | Reset Temporal history |
| `Esc` | Exit |
