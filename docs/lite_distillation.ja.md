# Temporal Lite モデル蒸留 & Albedo Demodulation 変更ドキュメント

[English](lite_distillation.md) | **日本語**

本ドキュメントでは、OIDN 3 DirectX 12 移植版（`oidn3_dx12`）に対して追加した **Temporal Lite モデル群（Lite-A / Lite-B）のシェーダ・ランタイム対応**、**データセット不要の AVX2 Weight-to-Weight 再帰蒸留ツール（`tools/distill_lite_tza.cpp`）**、および **実験的 Pyramid Albedo Demodulation（`--demodulate` / `A` キー）** の設計・実装・検証結果をまとめています。

---

## 1. 変更サマリ（対象ファイル）

| コンポーネント | 変更ファイル | 主な内容 |
|---|---|---|
| **公開 API** | `include/oidn3_dx12.h` | `DeviceConfig::enableDemodulate`、`Denoiser::setDemodulate(bool)` を追加 |
| **DX12 ランタイム** | `src/kpunet_dx12.cpp` | `.tza` から `embedMidC` / `embedOutC` / 各層チャネルを自動判定、Lite-A/B 専用 PSO 切替、`bufDemodAlbedoA/B` 履歴バッファ追加 |
| **InputEmbed シェーダ** | `shaders/embed_linalg.hlsl`, `shaders/embed_fallback.hlsl` | `EMBED_MID_C`（64 / 32）・`EMBED_OUT_C`（32 / 16）のコンパイル時特殊化（Thread+MulOptimal / Wave32 / SM 6.6 Fallback 全経路） |
| **3×3 畳み込み** | `shaders/conv3x3_linalg.hlsl` | `CONV3X3_OC_TILE=64`（8-Wave `[256]`）・`48`（6-Wave `[192]`）特殊化、`IC=48`（32 の非倍数）向けハローロード境界ガード追加 |
| **1×1 融合カーネル** | `shaders/conv1x1_fused_linalg.hlsl`, `shaders/conv1x1_fused_fallback.hlsl` | `FUSE_MC=128`（`IC=OC=64`：Enc/Dec0/Dec）および `FUSE_MC=96`（`IC=OC=48`：Enc, 6-Wave `[192]`）融合カーネル追加 |
| **Albedo Demodulation** | `shaders/input_pyramid.hlsl`, `shaders/output_filter.hlsl` | InputPyramid カラー経路の有効アルベド除算＋時間再投影アルベド蓄積（FP16×4）、OutputFilter L0 での再乗算 |
| **蒸留ツール** | `tools/distill_lite_tza.cpp` | AVX2＋マルチスレッド 21-step 再帰ロールアウト合成蒸留ツール（`--preset lite-a|lite-b`, `--dc0`, `--d0m`, `--distill-all`, `--k-exact`, `--slice-mcb`） |
| **ビルド定義** | `CMakeLists.txt` | Lite-A/B 用 DXIL シェーダ群と `distill_lite_tza` ターゲットを追加 |
| **DXR サンプル** | `sample/main.cpp` | `--lite`, `--lite-b`, `--lite-weights`, `--lite-b-weights`, `--demodulate` とリアルタイム **`L`（Normal→Lite-A→Lite-B）** / **`A`（Demod ON/OFF）** 切替を追加 |

---

## 2. Temporal Lite モデル構成

OIDN 3 Temporal（`rtvtdu`）は計算量の約 76% が L0（`enc0` / `dec0`）に集中しています。U-Net の加算スキップ制約（`dc1=mc`, `dc2=ec0`, `dc3=ec1`, `ec4b=ec2`）と WMMA 16×16 / DP4A 整列（全チャネル 16 の倍数）を保ちつつ、以下の縮小構成を実装・検証しました。

| 構成 | `mca / mcb (mc)` | `ec0` | `ec1 / ec2 / ec3 / ec4a` | `dc0 (d0m)` | 特徴 |
|---|---|---|---|---|---|
| **Full Temporal** | `64 / 32 (128)` | 96 | `96 / 128 / 128 / 192` | `128 (256)` | 公式モデル（基準） |
| **Lite-A** | `64 / 16 (64)` | 64 | `96 / 128 / 128 / 192` | `64 (128)` | L0 のみ縮小 |
| **Lite-B (`dc0=64`)** | `32 / 16 (64)` | 48 | `64 / 96 / 128 / 192` | `64 (128)` | 最速構成（LinAlg **4.45 ms**） |
| **Lite-B (`dc0=128`, 推奨)** | `32 / 16 (64)` | 48 | `64 / 96 / 128 / 192` | `128 (256)` | 軽量 Enc/Mid ＋ フル容量融合 `dec0`（2×2 ボイリング・残像を同時解消、**5.42 ms**） |

- 後段の `InputPyramid` / `OutputFilter` が読む特徴チャネル数（L0: 30ch, L1–L3: 14ch, L4: 9ch）は不変のため、後段フィルタの構造は維持されます。

---

## 3. AVX2 Weight-to-Weight 合成ロールアウト蒸留 (`tools/distill_lite_tza.cpp`)

外部データセットや DXR サンプル画像を学習に使わず（DXR サンプルは評価専用）、公式教師 `.tza` のみから学生 `.tza` を **約 8〜10 秒**（32 スレッド + AVX2 `_mm256_maddubs_epi16` / FMA）で生成します。

### 主なアルゴリズムと改善点
1. **21-step Teacher E3M4 再帰ロールアウト**
   - 96 枚の 64×64 合成時空間パッチ（エッジ・チェッカー・1spp モンテカルロノイズ・ファイアフライ・移動するソフトシャドウ・静的低粗度金属上の移動スペキュラハイライト・深度連続コーナー・Disocclusion）を生成し、教師モデル自身の E3M4（`÷32`）出力＋3×3 リサンプル重み（`fe[20..28]`）で 21 ステップの時間発展を実行。
   - `targetAge ∈ {0, 1, 3, 7, 20}` で凍結させることで、初回フレームから定常収束状態まで単一バッチでカバー。
   - `disocclusion`（ch 13）の極性を `disocclusion.hlsl` と厳密一致（`1.0 = 履歴有効`, `0.0 = Disocclusion / 初回`）させ、Temporal 動作域で正確に蒸留。
2. **`embed.conv_b` Hybrid Exact-Sparse + Residual RRR 蒸留**
   - 下流消費層（`enc0.spat`, `dec0.spat`, `dec1.expd/fe`）から $32 \times 32$ の Consumer Gram 計量行列 $M_{\text{cons}}$ を構築。
   - 上位 **12ch** は教師のスパース ReLU ゼロゲートチャネル（Disocclusion / 移動ハイライト検知）を保持しつつ、残り 20ch の残差エネルギー（45%）を **4ch の RRR 射影**へ圧縮（`dec_add0` での 255 飽和を避ける共有スケール `[2..150]` 射影付き）。
3. **実量子化 U8 連鎖蒸留と重み付きリッジ回帰**
   - 1 層ずつ学生の実際の INT8 量子化後 U8 活性を次層へ流しながら、AVX2 FMA Gram 行列＋Cholesky $LDL^T$ でリッジ回帰を解く。
   - **3×3 内部画素限定 Gram**：64×64 小パッチの 1px ゼロパディング境界を除外し、境界バイアスを除去。
   - **中心化分散適応 Ridge**：非ゼロ平均チャネルの過正則化を防止。
   - **Softmax シフト不変中心化 & 飽和ソフトクランプ**：`fe_conv`（L0〜L4）の極端なロジットによる誤差偏りを防止。
   - **エッジ＆Disocclusion 画素重み**：`fe_conv` で G-Buffer エッジ（Albedo/Normal/Depth 境界）を **3.5×**、Disocclusion 画素（`disocc < 0.5`）を **5.0×** 重み付け（Disocclusion 時の履歴残存率 `w_eff = 0.0286`：97.1% リジェクトを達成）。
   - **Gram 重み付き最適 INT8 クリッピング**：各出力チャネルの量子化スケールを Gram 対角重み付き誤差最小化で探索＋平均バイアス補正。
4. **最終段 `dec0` フル容量化 (`dc0=128, d0m=256`) の知見**
   - `dec0.fe_conv` は 2×2 PixelShuffle 用の 120ch を同時予測するため、入力 128ch では Disocclusion 領域で 4 サブピクセル間のズレ（2×2 網目ボイリング）が発生しやすいことが判明。
   - エンコーダ・中段を Lite-B（`32/16, 48/64/96`）のまま、最終段 `dec0` のみ既存の融合カーネル `psoConv1x1FusedDec0_256`（`128→256→120`）を使うことで、`dec0.fe_conv relRMSE` が **`34.5% → 27.7%`** へ改善し、ボイリング・残像・コーナーリークを一括解消。

---

## 4. 実験的 Pyramid Albedo Demodulation (`--demodulate` / `A` キー)

高コントラストなテクスチャ境界（床のチェッカーボードや壁・床コーナー）でのカラー滲みを抑えるため、U-Net の重み分布を一切壊さない **カラー経路限定ハイブリッド Demodulation** を実装しました。

- **U-Net 入力（`InputEmbed` 26ch）と履歴出力（`bufHistOutput`）は変調済みのまま不変**。
- **`shaders/input_pyramid.hlsl`**：有効アルベド `effAlbedo = max(InAlbedo + InSpecAlbedo, 0.05)` を学習済み 3×3 `fe[20..28]` 重みでリサンプルし、前フレームの `InHistAlbedoPrev` を `InDilatedMDS` で再投影して `histWeight` で時間蓄積（`OutHistAlbedo` FP16×4）。ピラミッド縮小（L0→L4）前に `outVal.xyz /= effAlbedo` で除算。
- **`shaders/output_filter.hlsl`**：最細レベル（`isFinest != 0 && demodulate != 0`）で `outVal.xyz *= effAlbedo` を再乗算してから `OutHistory` / `OutImage` へ出力。
- **追加 GPU コスト**：`1080p` で約 **`+0.15〜0.35 ms`**、D3D12 Debug Layer 警告 0 件。

---

## 5. 実測ベンチマーク & 品質評価 (AMD Radeon RX 9060 XT)

### 速度比較（DXR 1.1 RayQuery サンプル、`1280×720 → 1920×1080`, 1 spp, ヘッドレス）

| モデル | バックエンド | Demod | OIDN 3 時間 | 合計 GPU (PT+OIDN) | FPS |
|---|---|---|---:|---:|---:|
| **Full Temporal** | `SM6.10 LinAlg` | OFF | 8.26 ms | 9.49 ms | 105.3 |
| **Lite-A** (`dc0=64`) | `SM6.10 LinAlg` | OFF / ON | 4.92 / 5.16 ms | 6.14 / 6.37 ms | 162.9 / 157.1 |
| **Lite-B** (`dc0=64`) | `SM6.10 LinAlg` | OFF / ON | **4.45 / 4.73 ms** | **5.63 / 5.92 ms** | **177.5 / 169.0** |
| **Lite-B** (`dc0=128`, 推奨) | `SM6.10 LinAlg` | OFF / ON | **5.42 / 5.77 ms** | **6.65 / 6.98 ms** | **150.4 / 143.2** |
| **Lite-B** (`dc0=64`) | `SM6.6 Fallback` | OFF | 10.02 ms | 11.22 ms | 89.2 |
| **Lite-B** (`dc0=128`, 推奨) | `SM6.6 Fallback` | OFF | 13.47 ms | 14.71 ms | 68.0 |

### 画質比較（DXR サンプル 1 spp vs Full Teacher、Frame 30 / Frame 120, Demod ON）

| モデル | `dec0.fe` relRMSE | F30 Full MAD | F30 球体ハイライト | F30 白壁影 | F120 Full MAD | F120 赤壁-床 | F120 緑壁-床 | F120 金キューブ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lite-A (全層蒸留) | 32.1% | 0.01989 | 19.49 dB | 32.68 dB | 0.02006 | 35.07 dB | 31.25 dB | 23.53 dB |
| Lite-B (`dc0=64`, RRR) | 33.4% | 0.01880 | 18.09 dB | 34.65 dB | 0.01919 | 37.06 dB | 36.43 dB | 23.00 dB |
| **Lite-B (`dc0=128`, 推奨)** | **27.7%** | **0.01434** | **19.13 dB** | **38.04 dB** | **0.01486** | **41.29 dB** | **39.55 dB** | **24.93 dB** |

---

## 6. 使い方

```powershell
# 1. Lite-B 推奨モデル（dc0=128, d0m=256）を公式教師 .tza から蒸留生成（約 9 秒）
.\build\distill_lite_tza.exe --preset lite-b --dc0 128 --d0m 256

# 2. DXR サンプルで Lite-B + Albedo Demodulation を起動（実行中 L キーでモデル切替, A キーで Demod 切替）
.\build\oidn3_dx12_sample.exe --mode temporal --lite-b --demodulate --width 1280 --height 720 --out-width 1920 --out-height 1080 --spp 1 --split
```
