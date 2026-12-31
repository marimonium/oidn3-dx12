# OIDN 3 DirectX 12 LinearAlgebra Port (`oidn3_dx12`)

Intel® Open Image Denoise 3 ([`RenderKit/oidn` `oidn3` branch](https://github.com/RenderKit/oidn/tree/oidn3)) の **Kernel-Predicting U-Net (KPU-Net)** を、**DirectX 12 Agility SDK 1.621.0 / Shader Model 6.10 `dx::linalg::Matrix`** を用いてスタンドアロン C++20 ライブラリ＋CLI ツールとして移植した実装です。

標準 DirectX 12 (SM 6.10 LinearAlgebra) のみで構築されており、**AMD (RDNA 4) / NVIDIA / Intel の SM 6.10 対応 GPU、WARP 1.0.23 ソフトウェアアダプタ、さらに SM 6.6 DP4A フォールバック** まで単一コードベースで動作します。

## アーキテクチャ概要

OIDN 3 の全パイプライン（前処理・量子化 KPU-Net 推論・マルチスケール後処理・EXR/PFM 入出力・PIX/RGP プロファイリング・CPU 参照比較検証）を実装しています。

1. **TZA v3 重みローダー (`src/tza_loader.cpp`) & GPU 行列レイアウト変換 (`src/kpunet_dx12.cpp`, `src/dx12_context.cpp`)**
   - OIDN 3 公式 `.tza` v3 バイナリ（`rtvsd_col_alb_nrm_i8.tza` 空間 K=5 / `rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza` 時空間+超解像 K=3）を直接読み込み。
   - `InputEmbed` の FP16 重みは `ConvertLinearAlgebraMatrix` で **`MatrixLayout::MulOptimal`**（Cooperative Vector / Thread スコープ用）または `ColumnMajor`（Wave スコープ用）へ GPU 変換。
   - INT8 畳み込み重みは **`[IC/16][tap][OC][16]` K-Sliced ColumnMajor**（`stride = 16B`）へパッキングし、16×16 WMMA の B 行列ロードを連続 2 キャッシュライン（L0 常駐）へ集約。
2. **前処理**
   - **Autoexposure** (`shaders/autoexposure.hlsl`): 16×16 ビン輝度平均・log2 幾何平均・時空間平滑化。
   - **Disocclusion** (`shaders/disocclusion.hlsl`): Temporal モード用 3×3 最小深度膨張・深度勾配・Bilinear Disocclusion マスク。
   - **InputEmbed** (`shaders/embed_linalg.hlsl` / `shaders/embed_fallback.hlsl`):
     - PU 伝達関数、AOV サニタイズ、16-tap Catmull-Rom 履歴ワープ（ネイティブ `vector<float16_t, 4>` 8 B/px 履歴／ワープバッファ）、FP16 1×1 `conv_a`→ReLU→`conv_b`→LSQ UINT8 量子化→2×2 Pixel-Unshuffle。
     - **SM 6.10 `MatrixScope::Thread + MatrixLayout::MulOptimal` (`F16×F16→F16`)** に対応（デフォルト有効、`--no-thread-mulopt-f16` で bit-exact な F32 累積 Wave32 パスへ切替可能）。4 Wave `[128]`・1 thread = 1 pixel・全 32 レーン稼働・アクティベーション LDS 0 B。
3. **KPU-Net 特徴抽出器 (`UNetFE`)**
   - **`shaders/conv3x3_linalg.hlsl`**:
     - `Matrix<U8, 16, 16>` × `Matrix<I8, 16, 16>` → `Matrix<I32, 16, 16>` による 3×3 畳み込み + オプション `UpsampleAdd` + scale/bias + 量子化。
     - Wave32 パスでは **`8×16 px` 大タイル（`10×18` ハロー 1.41× 重複）・12-Wave (`OC=96`) / 16-Wave (`OC=128`)・K=32 (360 スレッド) ハローロード・スライディングウィンドウ `matA` 再利用** に加え、主要 3 形状（`ic32_oc128` / `ic128_oc128` / `upsrc_ic128_oc128`）を **コンパイル時 `IC`/`OC` 静的定数化** し、`OC=128` エピローグを **2-barrier `gsC` ステージング＋全 512 スレッド `Store4`** で高効率実行。
   - **`shaders/conv1x1_fused_linalg.hlsl` / `shaders/conv1x1_fused_dec0_thread.hlsl` / `shaders/conv1x1_linalg.hlsl`**:
     - Wave32 パスでは `expd_conv` + `proj_conv` (+ 残差) + `maxpool2x2` / `fe_conv` (+ E3M4 + 2×2 Pixel-Shuffle) を LDS 経由で 1 シェーダへ融合し、中間テンソルの VRAM 往復を排除。
     - **2 バッファ LDS 構成（`gsMid` + `gsC` のみ）** により全融合シェーダの LDS を **`16.5 KB` (`MC=256`, 7 WGs/WGP)** / **`10.5 KB` (`MC=192`)** まで削減し、Encoder は VGPR 残差キャッシュ（Stage 2 の `InSrc` 再読込ゼロ）、Decoder は L2 ホット `InSrc` 読込のハイブリッド戦略を採用。
     - さらに **`--thread-mulopt-i8`（オプトイン）** により `dec0.fused_expd_fe` 向け `MatrixScope::Thread + MulOptimal (U8×I8→I32)` パス（`conv1x1_fused_dec0_thread.hlsl`）を起動時切替可能（WARP 1.0.23 で bit-exact 検証済み。現行 AMD ドライバの PSO 生成不具合回避のためデフォルト無効）。
   - **フォールバック (`shaders/conv3x3_fallback.hlsl` / `shaders/conv1x1_fallback.hlsl`)**:
     - SM 6.10 未対応 GPU 向けにハードウェア DP4A (`dot4add_i8packed`) を用いた SM 6.6 パスを併設（`--backend auto|linalg|fallback`）。
4. **マルチスケール後処理 & バリア最適化**
   - **InputPyramid** (`shaders/input_pyramid.hlsl`): Spatial / Temporal 専用 DXIL（`pyramid_build_spatial.dxil` / `pyramid_build_temporal.dxil`）に分離し、**`[numthreads(16, 16, 1)]` 単一ディスパッチ**で L0〜L4 の全 5 レベルをパック FP16×4（`uint2`, 8 B/px）で一括生成。Temporal 版は 3×3 リサンプル用の `InColor` を LDS (`gsSrc`) へ協調ロードしてグローバル読込を約 9 分の 1 に削減。
   - **OutputFilter** (`shaders/output_filter.hlsl`): `OUTPUT_K=5` (Spatial) / `OUTPUT_K=3` (Temporal) に特殊化、`16×16` WG＋`gsFine`/`gsCoarse` LDS＋インプレース Softmax＋K=3 時の未使用 `fw1` ロード撤廃＋パック FP16×4 履歴書出。
   - **バリアバッチング (`Dx12Context::queueTransition` / `flushBarriers`)**: 冗長な UAV バリアを撤去し、リソース遷移を一括発行（D3D12 Debug Layer 警告 0 件）。
5. **プロファイリング & 検証**
   - 全パスに D3D12 `BeginEvent`/`EndEvent`（PIX / RGP 対応）および `D3D12_QUERY_TYPE_TIMESTAMP`（`--profile`）を実装。
   - プログラムからの PIX GPU キャプチャ（`--pix-capture out.wpix`）、ビルド時のシェーダ PDB 自動出力（`shader_pdbs/`）、OpenEXR/PFM 入出力、CPU 参照実装比較（`--verify-cpu`）、任意画像比較（`--compare`）。

## 実測ベンチマーク (AMD Radeon RX 9060 XT / Agility SDK 1.621.0 / DXC 1.10.2611.19)

- **自動バックエンド / スコープ選択**:
  - 実機 GPU (AMD RDNA 4 RX 9060 XT): `MatrixScope::Wave` (`WaveSize(32)`, `16×16×16` `U8×I8→I32`) ＋ `InputEmbed` `MatrixScope::Thread + MulOptimal` (`F16×F16→F16`)
  - WARP 1.0.23 ソフトウェアアダプタ: `MatrixScope::ThreadGroup` (`16×16×16`) / `--thread-mulopt-i8` 検証対応
  - SM 6.10 未対応環境: SM 6.6 DP4A フォールバック

| テストケース | バックエンド | 初期実装 (1×1 RowMajor) | 最新最適化 | 倍率 | 品質 |
|---|---|---:|---:|---|---|
| **Spatial 1024×1024** (`rtvsd`) | `SM6.10 LinAlg (Wave32 + Thread F16)` | 31.95 ms | **4.41 ms** (Boost `min 4.39 ms` / 2.2 GHz `5.89 ms`) | **7.2×** (vs DP4A **15.3×**, vs Scalar **31.1×**) | PSNR **43.19 dB** (`--no-thread-mulopt-f16` で bit-exact) |
| **Spatial 1920×1080** (`rtvsd`) | `SM6.10 LinAlg (Wave32 + Thread F16)` | 76.52 ms | **8.21 ms** (Boost `min`) / **11.23 ms** (2.2 GHz `median`) | **9.3×** (vs DP4A **17.0×**) | PSNR **44.68 dB** (`--no-thread-mulopt-f16` で bit-exact) |
| **Temporal 1.5× (`1280×720→1920×1080`)** | `SM6.10 LinAlg (Wave32 + Thread F16)` | — | **8.88 ms** (Boost `min`) / **12.36 ms** (2.2 GHz `median`) | — | `--no-thread-mulopt-f16` で bit-exact |
| **Temporal 2× (`960×540→1920×1080`)** | `SM6.10 LinAlg (Wave32 + Thread F16)` | — | **12.11 ms** (2.2 GHz `min`, Boost ~8.9 ms) | — | `--no-thread-mulopt-f16` で bit-exact |
| **Temporal 2× (`640×360→1280×720`)** | `SM6.10 LinAlg (Wave32 + Thread F16)` | 33.17 ms | **4.86 ms** (`--debug` 単発) / **5.91 ms** (`min`, `--debug`) | **~6.8×** | `--no-thread-mulopt-f16` で bit-exact |
| **Spatial 1024×1024** (`rtvsd`) | `SM6.6 Fallback (INT8 DP4A)` | 136.96 ms (Scalar) | **67.64 ms** (`dot4add_i8packed`) | **2.02×** | スカラ Fallback と bit-exact |
| **Spatial 1920×1080** (`rtvsd`) | `SM6.6 Fallback (INT8 DP4A)` | — | **139.44 ms** (`dot4add_i8packed`) | — | vs LinAlg **66.03 dB** |

> ※ ノイズ入力の PSNR は約 19.6 dB。デフォルトの `Thread + MulOptimal (F16×F16→F16)` `input_embed` は F32 累積版に対して PSNR `64.18 dB`（`MeanAbsErr = 0.00094`）。完全 bit-exact が必要な場合は `--no-thread-mulopt-f16` を指定してください。

## ビルド方法

まず依存パッケージ（OIDN 3 `oidn3` ブランチ＆重み、Agility SDK 1.621.0、DXC 1.10、WARP 1.0.23）を取得してからビルドします：

```powershell
# 1. 依存パッケージを取得 (third_party/ に配置)
.\scripts\setup_deps.ps1

# 2. CMake 構成・ビルド
cmake -B build -A x64
cmake --build build --config Release
```

ビルド時に DXC 1.10 (`third_party/dxc`) で全 36 シェーダ（SM 6.10 LinAlg & SM 6.6）がコンパイルされ、DXIL は `shaders/`、PIX デバッグ用のシェーダ PDB (`-Zi -Qstrip_debug -Fd`) は `shader_pdbs/` に自動出力されます（Agility SDK 1.621.0 `D3D12Core.dll` および WARP 1.0.23 `d3d10warp.dll` も実行ファイル横に自動配置）。

## 実行例 & 主な CLI オプション

```powershell
# 1. テスト用 HDR EXR シーンを生成
.\build\Release\oidn3_dx12_cli.exe --gen-test-scene test_scene_1080p 1920 1080

# 2. 実機 GPU で Spatial デノイズ＋プロファイル計測
.\build\Release\oidn3_dx12_cli.exe --weights third_party/oidn/weights/rtvsd_col_alb_nrm_i8.tza `
  --color test_scene_1080p/color.exr --albedo test_scene_1080p/albedo.exr --normal test_scene_1080p/normal.exr `
  --output test_scene_1080p/denoised.exr --compare test_scene_1080p/reference.exr --iters 20 --profile

# 3. Temporal 1.5x / 2x 超解像＋デノイズ
.\build\Release\oidn3_dx12_cli.exe --mode temporal --weights third_party/oidn/weights/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza `
  --color in/color.exr --albedo in/albedo.exr --spec-albedo in/spec_albedo.exr --normal in/normal.exr `
  --roughness in/roughness.exr --depth in/depth.exr --motion in/motion.exr `
  --out-width 1920 --out-height 1080 --output out/denoised_1080p.exr --iters 20 --profile

# 4. WARP 1.0.23 上で SM 6.10 LinearAlgebra + CPU 参照比較（--thread-mulopt-i8 検証も可）
.\build\Release\oidn3_dx12_cli.exe --warp --backend linalg --no-thread-mulopt-f16 `
  --color test_scene/color.exr --albedo test_scene/albedo.exr --normal test_scene/normal.exr `
  --output test_scene/denoised_warp.exr --verify-cpu --debug

# 5. Microsoft PIX GPU キャプチャ（1 推論パスを .wpix に保存）
.\build\Release\oidn3_dx12_cli.exe --pix-capture oidn3_capture.wpix `
  --color test_scene_1080p/color.exr --albedo test_scene_1080p/albedo.exr --normal test_scene_1080p/normal.exr `
  --output test_scene_1080p/denoised.exr
```

| オプション | 説明 |
|---|---|
| `--mode spatial\|temporal` | フィルタモード選択（デフォルト: `spatial`） |
| `--out-width <N>` / `--out-height <N>` | Temporal モードの出力解像度（最大 3× 超解像） |
| `--backend auto\|linalg\|fallback` | バックエンド選択（SM 6.10 LinAlg / SM 6.6 DP4A） |
| `--no-thread-mulopt-f16` | `input_embed` の Thread スコープ `MulOptimal` F16 を無効化（bit-exact F32 累積 Wave パス） |
| `--thread-mulopt-i8` | `dec0` 向け Thread スコープ `MulOptimal` `U8×I8→I32` を有効化（オプトイン） |
| `--no-fuse` | 1×1 + Pool / FeConv 融合を無効化（A/B 比較用） |
| `--iters <N>` / `--profile` | ウォームアップ後 N 回計測 / パス別 GPU タイムスタンプ出力 |
| `--pix-capture [out.wpix]` | PIX GPU キャプチャを実行 |
| `--warp` / `--debug` | WARP 1.0.23 ソフトウェアアダプタ使用 / D3D12 Debug Layer 有効化 |
| `--verify-cpu` / `--compare <ref>` | CPU 参照実装との比較 / 指定 EXR・PFM との差分・PSNR 計測 |

## ライセンス・権利表記 (License & Third-Party Notices)

- **本リポジトリのオリジナルコード**: **[MIT License](LICENSE)** のもとで公開しており、商用・非商用を問わず誰でも自由に利用・改変・再配布できます。
- **サードパーティ製コンポーネント・派生元の帰属**: Intel® Open Image Denoise 3（**Apache License 2.0**）をはじめとするサードパーティ由来のアルゴリズム仕様・モデル重み・依存ライブラリ（TinyEXR / miniz / DirectX 12 Agility SDK / DXC / WARP）のライセンスおよび著作権表記は **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)** を参照してください。
