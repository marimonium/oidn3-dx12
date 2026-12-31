# OIDN 3 DirectX 12 LinearAlgebra Port (`oidn3_dx12`)

Intel Open Image Denoise 3 ([`RenderKit/oidn` `oidn3` branch](https://github.com/RenderKit/oidn/tree/oidn3)) の **Kernel-Predicting U-Net (KPU-Net)** を、**DirectX 12 Agility SDK 1.621.0 / Shader Model 6.10 `dx::linalg::Matrix`** を用いてスタンドアロン C++20 ライブラリ＋CLI ツールとして移植した実装です。

## アーキテクチャ概要

OIDN 3 の全パイプライン（前処理・量子化 KPU-Net 推論・後処理・EXR/PFM 入出力・比較検証）を実装しています。

1. **TZA v3 重みローダー (`src/tza_loader.cpp`) & GPU 行列レイアウト変換 (`src/dx12_context.cpp`)**
   - OIDN 3 公式の `.tza` v3 バイナリ（`rtvsd_col_alb_nrm_i8.tza` 空間 K=5 / `rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza` 時空間+アップスケール K=3）を読み込み。
   - LinearAlgebra バックエンドではロード時に `ID3D12Device17::GetLinearAlgebraMatrixConversionDestinationInfo` + `ID3D12GraphicsCommandList13::ConvertLinearAlgebraMatrix` を用いて、重み行列を `RowMajor` → **`ColumnMajor`** へ GPU 上で変換（3×3 は 9 タップを一括バッチ変換）。
2. **前処理**
   - **Autoexposure** (`shaders/autoexposure.hlsl`): 16×16 ビン輝度平均・log2 幾何平均・時空間平滑化。
   - **Disocclusion** (`shaders/disocclusion.hlsl`): Temporal モード用 3×3 最小深度膨張・深度勾配・Bilinear Disocclusion マスク。
   - **InputEmbed** (`shaders/embed_linalg.hlsl` / `embed_fallback.hlsl`): PU 伝達関数、AOV サニタイズ、Catmull-Rom クランプ履歴ワープ、FP16 1×1 `conv_a`→ReLU→`conv_b`→LSQ UINT8 量子化→2×2 Pixel-Unshuffle。SM 6.10 版では `dx::linalg::Matrix<ComponentType::F16, 16, 16>` をレジスタタイリング（`conv_a` 4タイル同時 / `conv_b` 2タイル同時）＋`ColMajor` 重みで実行。
3. **KPU-Net 特徴抽出器 (`UNetFE`)**
   - **`shaders/conv3x3_linalg.hlsl`**: `Matrix<U8/F8_E4M3FN, 16, 16>` × `Matrix<I8/F8_E4M3FN, 16, 16>` → `Matrix<I32/F32, 16, 16>` による 3×3 畳み込み + オプション `UpsampleAdd` + scale/bias + 量子化。Wave32 パスでは **4-Wave (`[numthreads(128,1,1)]`) 2D ハロー LDS (`6×18` = 1.7 KB) + `4×16 px × 128 OC` タイル + `ColMajor` 重み** により、VRAM 読み込み量を最大 42.5× 削減。
   - **`shaders/conv1x1_linalg.hlsl`**: 1×1 畳み込み（`expd_conv`、`proj_conv`+残差、`fe_conv`+E3M4+2×2 Pixel-Shuffle）および 2×2 MaxPool。Wave32 パスでは `OC` に応じて **4-Wave `32×256` (`OC>128`)** / **4-Wave `64×128` (`OC≤128`)** + `ColMajor` 重みを自動選択。
   - **フォールバック (`conv3x3_fallback.hlsl` / `conv1x1_fallback.hlsl`)**: SM 6.10 ドライバ未導入 GPU でもそのまま動作・比較できる同一数値仕様の SM 6.6 パスを併設（`--backend auto|linalg|fallback`）。
4. **マルチスケール後処理**
   - **InputPyramid** (`shaders/input_pyramid.hlsl`): レベル 0 サニタイズ/境界複製（Temporal は 3×3 学習済み Softmax リサンプル + 履歴ブレンド + 隠れ状態更新）とレベル 1〜4 の 2×2 平均プーリング。
   - **OutputFilter** (`shaders/output_filter.hlsl`): E3M4 デコード、L4→L0 の K×K Softmax カーネルフィルタ + 2×2 学習済みアップサンプル + Sigmoid ブレンド + FP16 量子化出力。
5. **プロファイリング (RGP/PIX マーカー + GPU タイムスタンプ) & 検証**
   - 全 41 パスに D3D12 `BeginEvent`/`EndEvent`（Radeon GPU Profiler / PIX 対応）および `D3D12_QUERY_TYPE_TIMESTAMP` を実装（`--profile`）。
   - `tinyexr` による OpenEXR 読み書き、CPU 参照実装 (`--verify-cpu`)、任意 EXR 差分評価 (`--compare ref.exr`)。

## 実測検証結果 (AMD Radeon RX 9060 XT / Agility SDK 1.621.0 / DXC 1.10.2611.19)

- **自動スコープ＆精度選択 (`--precision int8|fp8`)**:
  - 実機 GPU (AMD RDNA 4 RX 9060 XT): `MatrixScope::Wave` (`WaveSize(32)`, `16×16×16` `U8×I8→I32` / `F8_E4M3FN×F8_E4M3FN→F32` / `F16×F16→F32`)
  - WARP 1.0.23 ソフトウェアラスタライザ: `MatrixScope::ThreadGroup` (`16×16×16`)
  - SM 6.10 未対応環境: SM 6.6 フォールバック

| テストケース | バックエンド / 精度 | 初期実装 (1×1 RowMajor) | 最新最適化 (8W/4W + Load4/Store4 + LDS) | 倍率 | 品質 |
|---|---|---|---|---|---|
| **Spatial 1024×1024** (`rtvsd`) | `SM6.10 LinAlg (Wave32, INT8)` | 31.95 ms | **6.63 ms** | **4.82×** (vs DP4A **10.2×**, vs Scalar **20.7×**) | PSNR **43.19 dB** (`初期実装とビット完全一致`) |
| **Spatial 1024×1024** (`rtvsd`) | `SM6.10 LinAlg (Wave32, FP8_E4M3FN)` | 33.54 ms | **10.60 ms** | **3.16×** | PSNR **39.37 dB** |
| **Spatial 1024×1024** (`rtvsd`) | `SM6.6 Fallback (INT8 DP4A)` | 136.96 ms (Scalar) | **67.64 ms** (`dot4add_i8packed`) | **2.02×** | スカラ Fallback と **ビット完全一致** |
| **Spatial 1920×1080** (`rtvsd`) | `SM6.10 LinAlg (Wave32, INT8)` | 76.52 ms | **12.32 ms** (min 12.21 ms) | **6.21×** (vs DP4A **11.3×**) | PSNR **44.68 dB** (`初期実装とビット完全一致`) |
| **Spatial 1920×1080** (`rtvsd`) | `SM6.10 LinAlg (Wave32, FP8_E4M3FN)` | 78.21 ms | **12.46 ms** (min 12.30 ms) | **6.28×** | PSNR **39.58 dB** |
| **Spatial 1920×1080** (`rtvsd`) | `SM6.6 Fallback (INT8 DP4A)` | — | **139.44 ms** (`dot4add_i8packed`) | — | vs LinAlg **66.03 dB** |
| **Temporal 2× (`640×360→1280×720`)** | `SM6.10 LinAlg (Wave32, INT8)` | 33.17 ms | **6.90 ms** (min 6.81 ms) | **4.81×** | `初期実装とビット完全一致` |
| **Temporal 2× (`640×360→1280×720`)** | `SM6.10 LinAlg (Wave32, FP8_E4M3FN)` | 36.25 ms | **9.97 ms** | **3.64×** | vs INT8 **49.26 dB** |

> ※ ノイズ入力の PSNR は約 19.6 dB。FP8 版は INT8 向けに QAT 学習された公式 `.tza` をロード時に E4M3FN へ PTQ 変換して推論しています。
> ※ `--profile` を付けると全パスの GPU タイムスタンプ内訳を表示し、Radeon GPU Profiler / PIX 向けの `BeginEvent`/`EndEvent` マーカーも自動出力されます。

## ビルド方法

まず依存パッケージ（OIDN 3 `oidn3` ブランチ＆重み、Agility SDK 1.621.0、DXC 1.10、WARP 1.0.23）を取得してからビルドします：

```powershell
# 1. 依存パッケージを取得 (third_party/ に配置)
.\scripts\setup_deps.ps1

# 2. CMake 構成・ビルド
cmake -B build -A x64
cmake --build build --config Release
```

ビルド時に DXC 1.10 (`third_party/dxc`) で全 37 シェーダ（SM 6.10 LinAlg & SM 6.6）がコンパイルされ、DXIL は `shaders/`、PIX デバッグ用のシェーダ PDB (`-Zi -Qstrip_debug -Fd`) は `shader_pdbs/` に自動出力されます（Agility SDK 1.621.0 `D3D12Core.dll` および WARP 1.0.23 `d3d10warp.dll` も実行ファイル横に自動配置）。

## 実行例

```powershell
# 1. テスト用 HDR EXR シーンを生成
.\build\Release\oidn3_dx12_cli.exe --gen-test-scene test_scene 128 128

# 2. WARP 1.0.23 上で SM 6.10 dx::linalg::Matrix を実行し、CPU 参照実装 & 正解 EXR と比較
.\build\Release\oidn3_dx12_cli.exe --warp --backend linalg `
  --color test_scene/color.exr --albedo test_scene/albedo.exr --normal test_scene/normal.exr `
  --output test_scene/denoised_linalg.exr --compare test_scene/reference.exr --verify-cpu

# 3. 実機 GPU で実行（SM 6.10 対応ドライバなら自動的に LinAlg、未対応ドライバなら SM 6.6 フォールバック）
.\build\Release\oidn3_dx12_cli.exe --backend auto `
  --color test_scene/color.exr --albedo test_scene/albedo.exr --normal test_scene/normal.exr `
  --output test_scene/denoised_gpu.exr --compare test_scene/denoised_linalg.exr

# 4. Microsoft PIX GPU キャプチャを実行（1 推論パスを .wpix に保存、PIX GUI でそのまま ISA/タイムライン解析可）
.\build\Release\oidn3_dx12_cli.exe --backend linalg --precision int8 --pix-capture oidn3_capture.wpix `
  --color test_scene/color.exr --albedo test_scene/albedo.exr --normal test_scene/normal.exr `
  --output test_scene/denoised_gpu.exr
```
