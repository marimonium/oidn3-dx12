# OIDN 3 DirectX 12 LinearAlgebra Port (`oidn3_dx12`)

Intel Open Image Denoise 3 ([`RenderKit/oidn` `oidn3` branch](https://github.com/RenderKit/oidn/tree/oidn3)) の **Kernel-Predicting U-Net (KPU-Net)** を、**DirectX 12 Agility SDK 1.621.0 / Shader Model 6.10 `dx::linalg::Matrix`** を用いてスタンドアロン C++20 ライブラリ＋CLI ツールとして移植した実装です。

## アーキテクチャ概要

OIDN 3 の全パイプライン（前処理・量子化 KPU-Net 推論・後処理・EXR/PFM 入出力・比較検証）を実装しています。

1. **TZA v3 重みローダー (`src/tza_loader.cpp`)**
   - OIDN 3 公式の `.tza` v3 バイナリ（`rtvsd_col_alb_nrm_i8.tza` 空間 K=5 / `rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza` 時空間+アップスケール K=3）を読み込み。
   - 重みを `dx::linalg::Matrix` の `RowMajor` B 行列レイアウト（`[IC][OC_padded]`, `[9][IC][OC_padded]`）へ自動リパック。
2. **前処理**
   - **Autoexposure** (`shaders/autoexposure.hlsl`): 16×16 ビン輝度平均・log2 幾何平均・時空間平滑化。
   - **Disocclusion** (`shaders/disocclusion.hlsl`): Temporal モード用 3×3 最小深度膨張・深度勾配・Bilinear Disocclusion マスク。
   - **InputEmbed** (`shaders/embed_linalg.hlsl` / `embed_fallback.hlsl`): PU 伝達関数、AOV サニタイズ、Catmull-Rom クランプ履歴ワープ、FP16 1×1 `conv_a`→ReLU→`conv_b`→LSQ UINT8 量子化→2×2 Pixel-Unshuffle。SM 6.10 版では `dx::linalg::Matrix<ComponentType::F16, 16, 16, ..., MatrixScope::ThreadGroup>` を使用。
3. **KPU-Net 特徴抽出器 (`UNetFE`)**
   - **`shaders/conv3x3_linalg.hlsl`**: `Matrix<ComponentType::U8, 16, 16>` × `Matrix<ComponentType::I8, 16, 16>` → `Matrix<ComponentType::I32, 16, 16>`（`MatrixScope::ThreadGroup`）による 3×3 畳み込み + オプション `UpsampleAdd`（飽和 uint8 加算）+ scale/bias + round-to-nearest-even + `[0, 255]` クランプ。
   - **`shaders/conv1x1_linalg.hlsl`**: 同 `dx::linalg::Matrix` による 1×1 畳み込み（`expd_conv`、`proj_conv`+残差、`fe_conv`+E3M4 浮動小数8bit量子化+2×2 Pixel-Shuffle）および 2×2 MaxPool。
   - **フォールバック (`conv3x3_fallback.hlsl` / `conv1x1_fallback.hlsl`)**: SM 6.10 ドライバ未導入 GPU でもそのまま動作・比較できる同一数値仕様の SM 6.6 パスを併設（`--backend auto|linalg|fallback`）。
4. **マルチスケール後処理**
   - **InputPyramid** (`shaders/input_pyramid.hlsl`): レベル 0 サニタイズ/境界複製（Temporal は 3×3 学習済み Softmax リサンプル + 履歴ブレンド + 隠れ状態更新）とレベル 1〜4 の 2×2 平均プーリング。
   - **OutputFilter** (`shaders/output_filter.hlsl`): E3M4 デコード、L4→L0 の K×K Softmax カーネルフィルタ + 2×2 学習済みアップサンプル + Sigmoid ブレンド + FP16 量子化出力。
5. **EXR / PFM 入出力 & CPU リファレンス比較**
   - `tinyexr` による Half/Float OpenEXR 読み書き。
   - 厳密な CPU 参照実装 (`--verify-cpu`) および任意 EXR との差分評価 (`--compare ref.exr`: MeanAbsErr / MaxAbsErr / RMSE / PSNR)。

## 実測検証結果 (AMD Radeon RX 9060 XT / Agility SDK 1.621.0 / DXC 1.10.2611.19)

- **自動スコープ＆精度選択 (`--precision int8|fp8`)**:
  - 実機 GPU (AMD RDNA 4 RX 9060 XT): `MatrixScope::Wave` (`WaveSize(32)`, `16×16×16` `U8×I8→I32` / `F8_E4M3FN×F8_E4M3FN→F32` / `F16×F16→F32`)
  - WARP 1.0.23 ソフトウェアラスタライザ: `MatrixScope::ThreadGroup` (`16×16×16`)
  - SM 6.10 未対応環境: SM 6.6 フォールバック

| テストケース | バックエンド / 精度 | 実行時間 (5回中央値) | 品質 (vs Clean EXR) | INT8 vs FP8 差分 |
|---|---|---|---|---|
| **Spatial 1024×1024** (`rtvsd`) | `SM6.10 LinAlg (Wave32, INT8)` | **33.32 ms** | PSNR **43.19 dB** (`MeanAbsErr=0.00907`) | — |
| **Spatial 1024×1024** (`rtvsd`) | `SM6.10 LinAlg (Wave32, FP8_E4M3FN)` | **33.54 ms** | PSNR **39.35 dB** (`MeanAbsErr=0.01877`) | `MeanAbsErr=0.01361` / **42.48 dB** |
| **Spatial 1024×1024** (`rtvsd`) | `SM6.6 Fallback (INT8)` | 148.51 ms | — (LinAlg INT8 が **4.46× 高速**) | — |
| **Spatial 1920×1080** (`rtvsd`) | `SM6.10 LinAlg (Wave32, INT8)` | **74.24 ms** | PSNR **44.68 dB** (`MeanAbsErr=0.00791`) | — |
| **Spatial 1920×1080** (`rtvsd`) | `SM6.10 LinAlg (Wave32, FP8_E4M3FN)` | **80.76 ms** | PSNR **39.58 dB** (`MeanAbsErr=0.01894`) | — |
| **Temporal 2× (`640×360→1280×720`)** | `SM6.10 LinAlg (Wave32, INT8)` | **33.17 ms** | — | — |
| **Temporal 2× (`640×360→1280×720`)** | `SM6.10 LinAlg (Wave32, FP8_E4M3FN)` | **36.25 ms** | — | `MeanAbsErr=0.00593` / **49.26 dB** |

> ※ ノイズ入力の PSNR は約 19.6 dB。FP8 版は INT8 向けに QAT 学習された公式 `.tza` をロード時に E4M3FN へ PTQ 変換して推論しています。

## ビルド方法

まず依存パッケージ（OIDN 3 `oidn3` ブランチ＆重み、Agility SDK 1.621.0、DXC 1.10、WARP 1.0.23）を取得してからビルドします：

```powershell
# 1. 依存パッケージを取得 (third_party/ に配置)
.\scripts\setup_deps.ps1

# 2. CMake 構成・ビルド
cmake -B build -A x64
cmake --build build --config Release
```

ビルド時に DXC 1.10 (`third_party/dxc`) で全 14 シェーダ（SM 6.10 LinAlg & SM 6.6）がコンパイルされ、Agility SDK 1.621.0 (`D3D12Core.dll`) および WARP 1.0.23 (`d3d10warp.dll`) が実行ファイル横に自動配置されます。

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
```
