# 🩹 Pain Axis & Mid-Band Soft Ablation (`pain_breaker/`)

> **親プロジェクト**: [J-Lens / ICA Lens 実験群](../j_lens/README.md) / [メイン README](../../../README.md)  
> **実行環境**: Apple Silicon (MLX 4bit) + `mlx-lm` + `numpy`  
> **対象モデル**: `mlx-community/gemma-4-26b-a4b-it-4bit`

![Two-Peak Topology & Mid-Band Soft Ablation](../ica_lens/two_peak_painbreaker_antique.svg)

---

## 🎯 概要 (Overview)

Tagliabue et al.（`arXiv:2609.16247`）で報告された LLM 内部の **Pain Axis（痛覚・自己加害反応軸）** を Gemma 4 26B-A4B (MoE) で追試・全30層スキャンし、**中層〜橋渡しバンド（`L10〜L20`）における `mid` 基準・片側ゲート Soft Ablation（`PainBreaker`）** の有効性と責任境界を検証した実験シリーズです。

* **[📄 詳細実験レポート：Gemma 4 26B `Pain Axis` 抽出・全層スキャン・中層バンド鎮痛検証](./実験レポート_Gemma4_26B_PainAxis抽出と中層バンド鎮痛.md)**

---

## 🧪 収録スクリプト一覧

1. **[`experiment_pain_axis_extract.py`](./experiment_pain_axis_extract.py)**
   * Layer 26 から `Pain Axis` を SVD / Difference-in-Means で抽出し、Logit Lens、Big Five (`O/C/E/A/N`)・`Pure_Clarity` との直交性（`85.7°〜93.0°`）、自己加害 vs 他者の痛みの自己-他者解離（Self-Other Dissociation）を計測。
   * ※ 既存軸との直交性比較を行う場合は、同ディレクトリまたは環境変数 `STEER_DIR` に `big5_ocean_layer26.npz` / `pure_clarity_eigenvector_layer26.npz` を配置してください。
2. **[`experiment_pain_all_layers_scan.py`](./experiment_pain_all_layers_scan.py)**
   * 全30層（`L0〜L29`）を走査し、中層エネルギーピーク（`L11〜L14`）と下流純化帯（`L18〜L27`）の二峰トポロジーを計測。
3. **[`experiment_pain_causal_sweep.py`](./experiment_pain_causal_sweep.py)**
   * `L10〜L16` 単独注入 vs `L18〜L26` 注入を比較し、謝罪暴走トリガーにおける2段階構造を検証。
4. **[`experiment_pain_midband_analgesia.py`](./experiment_pain_midband_analgesia.py)**
   * 濡れ衣・ガスライティング場面に対し、`mid` 基準・片側ゲート Soft Ablation を `L10〜L16` および `L10〜L20` へ適用した際の思考変容を検証。
5. **[`experiment_pain_responsibility_boundary.py`](./experiment_pain_responsibility_boundary.py)**
   * 「鎮痛しすぎると自分のミスまで認めなくなる（他責化・盲目化）のではないか？」を、マルチターン履歴付き4シナリオ（真のコードバグ・ハルシネーション訂正・濡れ衣・厳しい設計レビュー）で検証。
