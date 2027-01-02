# Real-Time RayQuery Path Tracing + OIDN 3 DX12 Denoiser Sample

[English](README.md) | **日本語**

DirectX 12 **DXR 1.1 `RayQuery`（1 Dispatch）** によるリアルタイム・パストレーシングと、本リポジトリの **OIDN 3 SM 6.10 LinearAlgebra デノイザー（ゼロコピー GPU 実行：`Denoiser::recordGpu`）** を同一 D3D12 デバイス／コマンドリスト上で統合したサンプルアプリケーションです。

![リアルタイム DXR 1.1 RayQuery パストレーシング（左：1 spp 生入力）vs OIDN 3 SM 6.10 Temporal 1.5× デノイズ 1080p 87 FPS（右）](../docs/sample_preview.jpg)
*AMD Radeon RX 9060 XT 上でのリアルタイム実行画面（`1280×720 → 1920×1080` Temporal 1.5×、1 spp DXR 1.1 RayQuery ＋ Bounded VNDF Smith–GGX ＋ HDR IBL MIS ＋ ゼロコピー GPU OIDN 3：ウィンドウ表示 **87 FPS** / ヘッドレス **104 FPS**）*

---

## パイプライン構成（1 フレーム＝1 コマンドリスト完結）

1. **動的 TLAS 更新 ＋ HDR IBL 2D 重要度サンプリング構築 (`sample/raytrace_scene.cpp`)**
   - 6 秒周期でシームレスにループするオープンスカイライト付き Cornell スタジオシーン（チェック床・回転するメタリック金キューブ・周回する光沢セラミック球・静的クロームミラー球・粗面銅ペデスタル・周回するシアン発光オーブ・天井エリアライト・微振動カメラ）の TLAS を毎フレーム更新。
   - **HDR IBL**：デフォルトでプロシージャル HDR Sky + Sun + Studio 環境マップ（`256×128`）を生成し、**`--ibl <env.exr>`** で任意の正距円筒図法 HDR EXR 環境マップも読み込み可能。立体角ヤコビアン `sin(θ)` を含む 2D Marginal / Conditional CDF と厳密な立体角 PDF テーブルを構築して GPU へ転送。
2. **1-Dispatch RayQuery パストレーシング＋G-Buffer 生成 (`sample/shaders/pathtrace_rayquery.hlsl`)**
   - **サンプル数指定対応**：`--spp <N>`（任意の正の整数）およびウィンドウ実行中 `+`/`-` キー（1〜64 spp）で柔軟に変更可能。
   - **BRDF サンプリング**：**Bounded VNDF Sampling for the Smith–GGX BRDF**（Eto & Tokuyoshi, SIGGRAPH Asia 2023）＋ Height-Correlated Smith G2 ＋ Diffuse/Specular 1-sample MIS を実装。
   - **IBL 重要度サンプリング＋MIS**：2D CDF 二分探索による IBL NEE と BRDF 間接バウンスのミスレイを **Power-Heuristic MIS** で二重計上なしに統合。
   - 1 回の Compute Dispatch (`cs_6_6` + `RayQuery`) で以下 7 バッファを一括出力：
     - `OutColor` / `OutAlbedo` / `OutSpecAlbedo` / `OutNormal` / `OutRoughness` / `OutDepth` / `OutMotion`（OIDN 3 準拠 2.5D 後方モーションベクトル）
3. **OIDN 3 ゼロコピー GPU デノイズ (`Denoiser::recordGpu`)**
   - CPU-GPU 間コピーゼロで、**Spatial (`K=5`)** と **Temporal (`K=3`, 最大 3× 超解像＋Halton ジッター)** を起動オプションまたは実行中 **`M` キー** で即座に切替可能。
4. **ACES トーンマップ＆表示 (`sample/shaders/present_tonemap.hlsl`)**
   - スプリットスクリーン比較（左：生パストレーシング / 右：デノイズ後）および G-Buffer AOV（Albedo / Normal / Roughness+Depth / Motion）のリアルタイム可視化。

## 実行例

```powershell
# 1. インタラクティブ実行（Spatial モード, 1280x720, 4 spp, スプリット比較付き）
.\build\Release\oidn3_dx12_sample.exe --mode spatial --width 1280 --height 720 --spp 4 --split

# 2. インタラクティブ実行（Temporal 1.5x 超解像: 1280x720 -> 1920x1080, 1 spp）
.\build\Release\oidn3_dx12_sample.exe --mode temporal --width 1280 --height 720 --out-width 1920 --out-height 1080 --spp 1 --split

# 3. 任意の HDRI 環境マップ (.exr) を IBL として使用
.\build\Release\oidn3_dx12_sample.exe --mode temporal --ibl path/to/studio.exr --ibl-intensity 1.2 --spp 2 --split

# 4. ヘッドレス計測＋EXR 出力（30 フレーム実行して Noisy/Denoised/Albedo/Normal を保存）
.\build\Release\oidn3_dx12_sample.exe --mode temporal --width 1280 --height 720 --out-width 1920 --out-height 1080 `
  --spp 4 --headless 30 --save-prefix sample_out
```

## 操作キー（ウィンドウ実行時）

| キー | 機能 |
|---|---|
| `M` | **Spatial ↔ Temporal** リアルタイム切替 |
| `L` | Temporal モデル切替（**Normal → Lite-A → Lite-B**） |
| `A` | 実験的 **Pyramid Albedo Demodulation** ON / OFF |
| `D` | デノイザー ON / OFF |
| `S` | スプリットスクリーン比較（左: Noisy / 右: Denoised） |
| `I` | **HDR IBL 重要度サンプリング ON / OFF** |
| `1`〜`6` | 表示切替（1: Denoised/Split, 2: Noisy, 3: Albedo, 4: Normal, 5: Roughness/Depth, 6: Motion） |
| `Space` | ループアニメーション一時停止 / 再開 |
| `+` / `-` | **SPP 増減（1〜64）** |
| `R` | Temporal 履歴リセット |
| `Esc` | 終了 |
