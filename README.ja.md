# OIDN 3 DirectX 12 LinearAlgebra Port (`oidn3_dx12`)

[English](README.md) | **日本語**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Intel® Open Image Denoise 3 ([`RenderKit/oidn` `oidn3` branch](https://github.com/RenderKit/oidn/tree/oidn3)) の **Kernel-Predicting U-Net (KPU-Net)** を、**DirectX 12 Agility SDK 1.621.0 / Shader Model 6.10 `dx::linalg::Matrix`** を用いてスタンドアロン C++20 ライブラリ＋CLI＋**リアルタイム DXR 1.1 `RayQuery` パストレーシングサンプル（`sample/`）** として移植した実装です。

標準 DirectX 12 (SM 6.10 LinearAlgebra) のみで構築されており、**AMD (RDNA 4) / NVIDIA / Intel の SM 6.10 対応 GPU、WARP 1.0.23 ソフトウェアアダプタ、さらに SM 6.6 DP4A フォールバック** まで単一コードベースで動作します。

> 本プロジェクトは **Gemini Neon** を使って制作しました。

![リアルタイム DXR 1.1 RayQuery パストレーシング（左：1 spp 生入力）vs OIDN 3 SM 6.10 Temporal 1.5× デノイズ 1080p 87 FPS（右）](docs/sample_preview.jpg)
*AMD Radeon RX 9060 XT 上でのリアルタイム実行画面（`1280×720 → 1920×1080` Temporal 1.5×、1 spp DXR 1.1 RayQuery ＋ Bounded VNDF Smith–GGX ＋ HDR IBL MIS ＋ ゼロコピー GPU OIDN 3：ウィンドウ表示 **87 FPS** / ヘッドレス **104 FPS**）*

---

## リアルタイム RayQuery パストレーシングサンプル (`sample/`)

[`sample/`](sample/README.ja.md)（`oidn3_dx12_sample`）では、単一の `ID3D12Device` / `ID3D12CommandQueue` / `ID3D12GraphicsCommandList` 上でリアルタイム・パストレーシングからゼロコピー GPU デノイズ、トーンマップ表示までを 1 フレーム完結で実行します。

- **1-Dispatch DXR 1.1 `RayQuery` パストレーサー (`sample/shaders/pathtrace_rayquery.hlsl`)**:
  - 1 回の Compute Dispatch で HDR ノイズ付きライティングと OIDN 3 に必要な全 G-Buffer（`Color`, `Albedo`, `SpecAlbedo`, `Normal`, `Roughness`, `Depth`, 2.5D 後方 `Motion` ベクトル）を一括出力。
  - **Bounded VNDF Sampling for the Smith–GGX BRDF**（Eto & Tokuyoshi, SIGGRAPH Asia 2023）＋ Height-Correlated Smith G2 ＋ Diffuse/Specular 1-sample MIS を実装。
  - **正距円筒図法 HDR IBL 重要度サンプリング**（`sin(θ)` ヤコビアン込みの 2D Marginal / Conditional CDF ＋ Power-Heuristic MIS）。標準プロシージャル HDR Sky/Sun/Studio IBL に加え、`--ibl <env.exr>` で任意の HDRI 環境マップを読み込み可能。
  - `--spp <N>` および実行中 `+` / `-` キーでサンプル数を自在に変更可能（1〜64 spp）。
- **ゼロコピー GPU 完結 OIDN 3 実行 (`Denoiser::recordGpu`)**:
  - CPU-GPU 間コピーを一切行わず、サンプルのコマンドリストへ OIDN 3 全パスを直接記録。
  - **Spatial (`K=5`) ↔ Temporal (`K=3`, 最大 3× 超解像＋Halton ジッター)** を起動オプションまたは **`M` キー** でリアルタイム切替可能。さらに軽量蒸留モデル（**Lite-A / Lite-B**：**`L` キー**）と実験的 Pyramid Albedo Demodulation（**`A` キー**）、スプリット比較（`S`）、IBL 切替（`I`）、AOV 可視化（`1`〜`6`）に対応。詳細は [docs/lite_distillation.ja.md](docs/lite_distillation.ja.md) を参照してください。

---

## アーキテクチャ概要

OIDN 3 の全パイプライン（前処理・量子化 KPU-Net 推論・マルチスケール後処理・EXR/PFM 入出力・PIX/RGP プロファイリング・CPU 参照比較検証）を実装しています。

1. **TZA v3 重みローダー (`src/tza_loader.cpp`) & GPU 行列レイアウト変換 (`src/kpunet_dx12.cpp`, `src/dx12_context.cpp`)**
   - OIDN 3 公式 `.tza` v3 バイナリ（`rtvsd_col_alb_nrm_i8.tza` 空間 K=5 / `rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza` 時空間+超解像 K=3）を読み込み。
   - `InputEmbed` の FP16 重みは `ConvertLinearAlgebraMatrix` で **`MatrixLayout::MulOptimal`**（Thread スコープ）または `ColumnMajor`（Wave スコープ）へ GPU 変換。INT8 畳み込み重みは **`[IC/16][tap][OC][16]` K-Sliced ColumnMajor**（`stride = 16 B`）へパッキング。
2. **前処理**
   - **Autoexposure** (`shaders/autoexposure.hlsl`) / **Disocclusion** (`shaders/disocclusion.hlsl`)
   - **InputEmbed** (`shaders/embed_linalg.hlsl` / `shaders/embed_fallback.hlsl`): PU 伝達関数、16-tap Catmull-Rom 履歴ワープ（ネイティブ `vector<float16_t, 4>` 8 B/px バッファ）、**SM 6.10 `MatrixScope::Thread + MatrixLayout::MulOptimal` (`F16×F16→F16`)** 対応（デフォルト有効、`--no-thread-mulopt-f16` で bit-exact な F32 累積 Wave32 パスへ切替可）。
3. **KPU-Net 特徴抽出器 (`UNetFE`)**
   - **`shaders/conv3x3_linalg.hlsl`**: `8×16` 大タイル、12-Wave (`OC=96`) / 16-Wave (`OC=128`)、K=32 ハローロード、主要 3 形状（`ic32_oc128` / `ic128_oc128` / `upsrc_ic128_oc128`）の **静的 `IC`/`OC` 定数化**、2-barrier `gsC` 512 スレッド `Store4` エピローグ。
   - **`shaders/conv1x1_fused_linalg.hlsl` / `shaders/conv1x1_fused_dec0_thread.hlsl`**: `expd` + `proj`(+残差) + `pool` / `fe_conv` を LDS 内で融合。**2 バッファ LDS 構成（`gsMid` + `gsC`：`16.5 KB` [`MC=256`, 7 WGs/WGP] / `10.5 KB` [`MC=192`]）** とハイブリッド残差戦略を採用。オプトイン `--thread-mulopt-i8`（`dec0` 用 Thread スコープ `U8×I8→I32`、WARP 1.0.23 で bit-exact 確認済み）も搭載。
   - **SM 6.6 DP4A フォールバック (`embed_fallback.hlsl` / `conv3x3_fallback.hlsl` / `conv1x1_fallback.hlsl` / `conv1x1_fused_fallback.hlsl`)**: Spatial/Temporal 特殊化＋K$ ユニフォーム F32 重み読み出しの `InputEmbed`、LDS タイル化 `dot4add_i8packed` 3×3 畳み込み、および 1×1+pool/fe 融合カーネルによる高速 SM 6.6 互換パス（`--backend auto|linalg|fallback`、スカラ Fallback と 100% bit-exact）。
4. **マルチスケール後処理 & バリア最適化**
   - **InputPyramid** (`shaders/input_pyramid.hlsl`): Spatial / Temporal 分離 DXIL、単一 `[16,16,1]` ディスパッチで L0〜L4 をパック FP16×4（8 B/px）出力。Temporal 版は 3×3 リサンプル用 `InColor` を LDS (`gsSrc`) へ協調ロード。
   - **OutputFilter** (`shaders/output_filter.hlsl`): `OUTPUT_K=5` / `3` 特殊化、`gsFine`/`gsCoarse` LDS、インプレース Softmax、K=3 未使用 `fw1` ロード撤廃、パック FP16×4 履歴書出。
   - **バリアバッチング & プロファイリング**: D3D12 Debug Layer 警告 0 件、PIX/RGP マーカー、GPU タイムスタンプ（`--profile`）、PIX 自動キャプチャ（`--pix-capture`）、シェーダ PDB 自動出力（`shader_pdbs/`）。

---

## 実測ベンチマーク (AMD Radeon RX 9060 XT / Agility SDK 1.621.0 / DXC 1.10.2611.19)

### 単体デノイザー CLI (`oidn3_dx12_cli`)

| テストケース | バックエンド | GPU 時間 | 品質 |
|---|---|---:|---|
| **Spatial 1024×1024** (`rtvsd`) | `SM6.10 LinAlg` | **4.39 ms** (`min`) / 5.89 ms (2.2 GHz) | PSNR **43.19 dB** |
| **Spatial 1920×1080** (`rtvsd`) | `SM6.10 LinAlg` | **8.21 ms** (`min`) / 11.23 ms (2.2 GHz) | PSNR **44.68 dB** |
| **Temporal 1.5× (`1280×720→1920×1080`)** | `SM6.10 LinAlg` | **8.88 ms** (`min`) / 12.36 ms (2.2 GHz) | `--no-thread-mulopt-f16` で bit-exact |
| **Temporal 2× (`960×540→1920×1080`)** | `SM6.10 LinAlg` | **~8.9 ms** (Boost) / 12.11 ms (2.2 GHz) | `--no-thread-mulopt-f16` で bit-exact |
| **Spatial 1024×1024** (`rtvsd`) | `SM6.6 Fallback` | **10.80 ms** (`min`) / 11.63 ms (`median`) | スカラ版と bit-exact |
| **Spatial 1920×1080** (`rtvsd`) | `SM6.6 Fallback` | **23.22 ms** (`min`) / 27.42 ms (`median`) | スカラ版と bit-exact |
| **Temporal 2× (`640×360→1280×720`)** | `SM6.6 Fallback` | **11.26 ms** (`min`) / 11.32 ms (`median`) | スカラ版と bit-exact |

<details>
<summary><strong>性能改善の履歴 (Optimization History)</strong></summary>

#### SM 6.10 LinearAlgebra
| 段階 | Spatial 1024² | Spatial 1080p | 主な最適化 |
|---|---:|---:|---|
| 初期実装 | 31.95 ms | 76.52 ms | 1×1 RowMajor ベースライン |
| 最新 | **4.39 ms** (**7.3×**) | **8.21 ms** (**9.3×**) | Wave32 K-Sliced 重み、8×16 conv3x3 + 静的 `IC`/`OC`、2 バッファ融合 1×1 LDS、Thread スコープ `MulOptimal` F16 `InputEmbed` |

#### SM 6.6 Fallback
| 段階 | Spatial 1024² | Spatial 1080p | Temporal 2× (720p 出力) | 主な最適化 |
|---|---:|---:|---:|---|
| スカラ初期版 | 136.96 ms | — | — | SM 6.6 スカラ畳み込み |
| DP4A 初期版 | 67.64 ms | 139.44 ms | 67.35 ms | `dot4add_i8packed` による INT8 畳み込み |
| LDS + 1×1 融合 (PR #1) | 19.16 ms | 41.66 ms | 23.89 ms | 3×3 LDS タイル化 & 1×1+pool/fe 融合 |
| `InputEmbed` 最適化 | **10.80 ms** (**12.7×**) | **23.22 ms** (**6.0×**) | **11.26 ms** (**6.0×**) | Spatial/Temporal 特殊化、K$ ユニフォーム F32 重み、4 KB `gsPack` `Store4` |

</details>

### リアルタイム RayQuery サンプル (`oidn3_dx12_sample`, ゼロコピー GPU, Bounded VNDF + HDR IBL MIS)

| モード | 解像度 | SPP | RayQuery PT (1 Dispatch) | OIDN 3 (Zero-Copy) | 合計 GPU 時間 | FPS |
|---|---|---:|---:|---:|---:|---:|
| **Spatial** | `1280×720 → 1280×720` | 1 | 1.28 ms | 3.70 ms | **4.98 ms** | **200.8 FPS** |
| **Spatial** | `1280×720 → 1280×720` | 4 | 4.37 ms | 3.43 ms | **7.80 ms** | **128.3 FPS** |
| **Temporal 1.5×** | `1280×720 → 1920×1080` | 1 | 1.27 ms | 8.34 ms | **9.61 ms** | **104.1 FPS** |
| **Temporal 1.5× (Lite-B `dc0=128`)** | `1280×720 → 1920×1080` | 1 | 1.23 ms | **5.42 ms** | **6.65 ms** | **150.4 FPS** |
| **Temporal 1.5× (Lite-B `dc0=64`)** | `1280×720 → 1920×1080` | 1 | 1.18 ms | **4.45 ms** | **5.63 ms** | **177.5 FPS** |
| **Temporal 1.5×** | `1280×720 → 1920×1080` | 4 | 4.38 ms | 8.06 ms | **12.44 ms** | **80.4 FPS** |
| **Spatial 1080p** | `1920×1080 → 1920×1080` | 1 | 1.94 ms | **7.50 ms** | **9.44 ms** | **105.9 FPS** |

*(サンプルシーン 64 spp 参照画像比：1 spp 生 `40.21 dB` → OIDN 3 後 **`54.16 dB`** [+13.95 dB]、4 spp 生 `46.58 dB` → **`55.61 dB`**)*

---

## ビルド方法

```powershell
# 1. 依存パッケージを取得 (OIDN 3 oidn3 ブランチ＆重み, Agility SDK 1.621.0, DXC 1.10, WARP 1.0.23)
.\scripts\setup_deps.ps1

# 2. CMake 構成・ビルド（全 44 シェーダ + ライブラリ + CLI + RayQuery サンプル）
cmake -B build -A x64
cmake --build build --config Release
```

## 実行例

```powershell
# 1. リアルタイム RayQuery パストレーシングサンプル（Temporal 1.5x 超解像, スプリット比較付き）
.\build\Release\oidn3_dx12_sample.exe --mode temporal --width 1280 --height 720 --out-width 1920 --out-height 1080 --spp 1 --split

# 2. 任意の HDRI 環境マップ (.exr) を IBL として使用（実行中 'M' で Spatial/Temporal 切替, '+/-' で SPP 変更）
.\build\Release\oidn3_dx12_sample.exe --mode spatial --ibl path/to/env.exr --spp 4 --split

# 3. 単体 CLI ツールでのデノイズ＆プロファイル計測
.\build\Release\oidn3_dx12_cli.exe --gen-test-scene test_scene_1080p 1920 1080
.\build\Release\oidn3_dx12_cli.exe --weights third_party/oidn/weights/rtvsd_col_alb_nrm_i8.tza `
  --color test_scene_1080p/color.exr --albedo test_scene_1080p/albedo.exr --normal test_scene_1080p/normal.exr `
  --output test_scene_1080p/denoised.exr --compare test_scene_1080p/reference.exr --iters 20 --profile
```

---

## ライセンス・権利表記 (License & Third-Party Notices)

- **本リポジトリのオリジナルコード**: **[MIT License](LICENSE)** のもとで公開しており、商用・非商用を問わず誰でも自由に利用・改変・再配布できます。
- **サードパーティ製コンポーネント・派生元の帰属**: Intel® Open Image Denoise 3（**Apache License 2.0**）をはじめとするサードパーティ由来のアルゴリズム仕様・モデル重み・依存ライブラリ（TinyEXR / miniz / DirectX 12 Agility SDK / DXC / WARP）のライセンスおよび著作権表記は **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)** を参照してください。
