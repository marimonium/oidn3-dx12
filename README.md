# OIDN 3 DirectX 12 LinearAlgebra Port (`oidn3_dx12`)

Intel Open Image Denoise 3 ([`RenderKit/oidn` `oidn3` branch](https://github.com/RenderKit/oidn/tree/oidn3)) の **Kernel-Predicting U-Net (KPU-Net)** を、**DirectX 12 Agility SDK 1.621.0 / Shader Model 6.10 `dx::linalg::Matrix`** を用いてスタンドアロン C++20 ライブラリ＋CLI ツールとして移植した実装です。

## アーキテクチャ概要

OIDN 3 の全パイプライン（前処理・量子化 KPU-Net 推論・後処理・EXR/PFM 入出力・比較検証）を実装しています。

1. **TZA v3 重みローダー (`src/tza_loader.cpp`) & GPU/K-Slice 行列レイアウト変換 (`src/kpunet_dx12.cpp`, `src/dx12_context.cpp`)**
   - OIDN 3 公式の `.tza` v3 バイナリ（`rtvsd_col_alb_nrm_i8.tza` 空間 K=5 / `rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza` 時空間+アップスケール K=3）を読み込み。
   - LinearAlgebra バックエンドでは、FP16 `InputEmbed` 重みを `ConvertLinearAlgebraMatrix` で `ColumnMajor` 変換し、INT8 畳み込み重みは **`[IC/16][tap][OC][16]` K-Sliced ColumnMajor**（`stride = 16B`）へパッキングすることで、16×16 WMMA の B 行列ロードを 16 キャッシュライン分散から **連続 2 キャッシュライン（L0 キャッシュ常駐）** へ集約。
2. **前処理**
   - **Autoexposure** (`shaders/autoexposure.hlsl`): 16×16 ビン輝度平均・log2 幾何平均・時空間平滑化。
   - **Disocclusion** (`shaders/disocclusion.hlsl`): Temporal モード用 3×3 最小深度膨張・深度勾配・Bilinear Disocclusion マスク。
   - **InputEmbed** (`shaders/embed_linalg.hlsl` / `embed_fallback.hlsl`): PU 伝達関数、AOV サニタイズ、Catmull-Rom クランプ履歴ワープ、FP16 1×1 `conv_a`→ReLU→`conv_b`→LSQ UINT8 量子化→2×2 Pixel-Unshuffle。SM 6.10 版では `dx::linalg::Matrix<ComponentType::F16, 16, 16>` をレジスタタイリング（`conv_a` 4タイル同時 / `conv_b` 2タイル同時）＋`ColMajor` 重みで実行。
3. **KPU-Net 特徴抽出器 (`UNetFE`)**
   - **`shaders/conv3x3_linalg.hlsl`**: `Matrix<U8, 16, 16>` × `Matrix<I8, 16, 16>` → `Matrix<I32, 16, 16>` による 3×3 畳み込み + オプション `UpsampleAdd` + scale/bias + 量子化。Wave32 パスでは **`8×16 px` 大タイル（`10×18` ハロー 1.41× 重複）・12-Wave (`OC=96`) / 16-Wave (`OC=128`)（4 行/Wave・32 VGPR）・K=32 (360 スレッド) ハローロード・スライディングウィンドウ `matA` 再利用・K-Sliced 重み (`stride=16B`)・`gsHalo` 再利用 128-bit `Store4`** により高効率実行。
   - **`shaders/conv1x1_fused_linalg.hlsl` / `shaders/conv1x1_linalg.hlsl`**: 1×1 畳み込み（`expd_conv`、`proj_conv`+残差、`fe_conv`+E3M4+2×2 Pixel-Shuffle）および 2×2 MaxPool。Wave32 パスでは `expd_conv` + `proj_conv` (+ 残差) + `maxpool2x2` / `fe_conv` を LDS 経由で 1 シェーダに融合し、中間テンソルの VRAM 往復を排除。
   - **フォールバック (`conv3x3_fallback.hlsl` / `conv1x1_fallback.hlsl`)**: SM 6.10 ドライバ未導入 GPU でもそのまま動作・比較できる同一数値仕様の SM 6.6 パスを併設（`--backend auto|linalg|fallback`）。
4. **マルチスケール後処理**
   - **InputPyramid** (`shaders/input_pyramid.hlsl`): **`[numthreads(16, 16, 1)]` 単一ディスパッチ**で L0〜L4 の全 5 レベルを 5 KB ピンポン LDS リダクションにより一括生成（4 ディスパッチ・4 バリア・約 44.5 MB の中間 VRAM 読込を削減、Temporal は `Load4` で特徴ロードを 17→2 回へ集約）。
   - **OutputFilter** (`shaders/output_filter.hlsl`): `OUTPUT_K=5` (Spatial) / `OUTPUT_K=3` (Temporal) にコンパイル時特殊化し、`16×16` スレッドグループ＋`20×20`/`18×18` `gsFine` LDS＋`10×10` `gsCoarse` LDS＋128-bit `Load4`＋完全展開インプレース Softmax でスクラッチスピルを排除。
5. **プロファイリング (RGP/PIX マーカー + GPU タイムスタンプ) & 検証**
   - 全 41 パスに D3D12 `BeginEvent`/`EndEvent`（Radeon GPU Profiler / PIX 対応）および `D3D12_QUERY_TYPE_TIMESTAMP` を実装（`--profile`）。
   - `tinyexr` による OpenEXR 読み書き、CPU 参照実装 (`--verify-cpu`)、任意 EXR 差分評価 (`--compare ref.exr`)。

## 実測検証結果 (AMD Radeon RX 9060 XT / Agility SDK 1.621.0 / DXC 1.10.2611.19)

- **自動スコープ選択**:
  - 実機 GPU (AMD RDNA 4 RX 9060 XT): `MatrixScope::Wave` (`WaveSize(32)`, `16×16×16` `U8×I8→I32` / `F16×F16→F32`)
  - WARP 1.0.23 ソフトウェアラスタライザ: `MatrixScope::ThreadGroup` (`16×16×16`)
  - SM 6.10 未対応環境: SM 6.6 DP4A フォールバック

| テストケース | バックエンド | 初期実装 (1×1 RowMajor) | 最新最適化 (策①1×1融合 + 策②8×16 3×3 + 策③前後処理) | 倍率 | 品質 |
|---|---|---|---|---|---|
| **Spatial 1024×1024** (`rtvsd`) | `SM6.10 LinAlg (Wave32, INT8)` | 31.95 ms | **4.81 ms** (min **4.79 ms**) | **6.64×** (vs DP4A **14.1×**, vs Scalar **28.5×**) | PSNR **43.19 dB** (`初期実装とビット完全一致`) |
| **Spatial 1024×1024** (`rtvsd`) | `SM6.6 Fallback (INT8 DP4A)` | 136.96 ms (Scalar) | **67.64 ms** (`dot4add_i8packed`) | **2.02×** | スカラ Fallback と **ビット完全一致** |
| **Spatial 1920×1080** (`rtvsd`) | `SM6.10 LinAlg (Wave32, INT8)` | 76.52 ms | **12.63 ms** (2.2 GHz) / **~9.2 ms** (3.1 GHz 換算) | **~8.3×** (vs DP4A **~15.2×**) | PSNR **44.68 dB** (`初期実装とビット完全一致`) |
| **Spatial 1920×1080** (`rtvsd`) | `SM6.6 Fallback (INT8 DP4A)` | — | **139.44 ms** (`dot4add_i8packed`) | — | vs LinAlg **66.03 dB** |
| **Temporal 2× (`640×360→1280×720`)** | `SM6.10 LinAlg (Wave32, INT8)` | 33.17 ms | **5.08 ms** (min **5.06 ms**) | **6.53×** | `初期実装とビット完全一致` |

> ※ ノイズ入力の PSNR は約 19.6 dB。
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

ビルド時に DXC 1.10 (`third_party/dxc`) で全 29 シェーダ（SM 6.10 LinAlg & SM 6.6）がコンパイルされ、DXIL は `shaders/`、PIX デバッグ用のシェーダ PDB (`-Zi -Qstrip_debug -Fd`) は `shader_pdbs/` に自動出力されます（Agility SDK 1.621.0 `D3D12Core.dll` および WARP 1.0.23 `d3d10warp.dll` も実行ファイル横に自動配置）。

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
.\build\Release\oidn3_dx12_cli.exe --backend linalg --pix-capture oidn3_capture.wpix `
  --color test_scene/color.exr --albedo test_scene/albedo.exr --normal test_scene/normal.exr `
  --output test_scene/denoised_gpu.exr
```
