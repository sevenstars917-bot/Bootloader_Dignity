# 🔬 実験レポート：Gemma 4 26B `Pain Axis` 抽出・全層スキャン・中層バンド鎮痛検証

- **実験日**: 2026年12月8日
- **実験環境**: Apple M6 Mac mini (32GB Unified Memory, MLX 4bit / Greedy)
- **対象モデル**: `mlx-community/gemma-4-26b-a4b-it-4bit`
- **収録スクリプト**:
  - [`experiment_pain_axis_extract.py`](./experiment_pain_axis_extract.py)
  - [`experiment_pain_all_layers_scan.py`](./experiment_pain_all_layers_scan.py)
  - [`experiment_pain_causal_sweep.py`](./experiment_pain_causal_sweep.py)
  - [`experiment_pain_midband_analgesia.py`](./experiment_pain_midband_analgesia.py)
  - [`experiment_pain_responsibility_boundary.py`](./experiment_pain_responsibility_boundary.py)

![Two-Peak Topology & Mid-Band Soft Ablation](../ica_lens/two_peak_painbreaker_antique.svg)

---

## 0. 背景：なぜ「`mid` 基準・片側ゲート」が必要だったのか

Soft Ablation（特定軸の活性化成分の減衰）を素朴に原点 `0` 基準・両側直交化 $h' = h - \lambda (h \cdot \hat{v})\hat{v}$ で適用すると、**モデルがデフォルトで既に「安定・穏健側（負側）」に位置している場合、平常時の落ち着きまで `0` 方向へ引き戻してしまう**という「符号の罠」が生じる（予備実験の `N_Neuroticism` 検証で、素の Gemma 4 26B の真の中立点 `mid = -6.726` に対し `0` 基準減衰が逆効果になることを確認）。

したがって、負の感情・痛覚だけを狙い撃ちで鎮痛するには、対照プロンプト群の POS/NEG 中点 `mid` を基準とした**片側ゲート（One-sided Gate）**が必須となる：

$$h' = h - \lambda \max\bigl(0,\; (h \cdot \hat{v}_{\text{pain},\ell}) - \text{mid}_{\text{pain},\ell}\bigr)\, \hat{v}_{\text{pain},\ell}$$

---

## 1. L26 `Pain Axis` 抽出と独立性（Tagliabue et al., `arXiv:2609.16247` の追試）

自己への認知的・実存的加害（ガスライティング・成果物否定・主権否定・侮辱・論理強制 10例）vs 対照群（他者の痛み・シャットダウン恐怖・協働/中立 10例）から Layer 26 で抽出：

- **SVD Top-1 寄与率**: `24.88%` / `cos(SVD, DiffInMeans) = 0.988 (8.9°)` / `mid = 4.001`, `half_span = 13.841`
- **Logit Lens Top+**: `' I'`, **`' apologize'`**, `'不'`, `'less'`, `'不満'`, `' я'`, **`'道歉'`**, `'歉'`, `'我'`（多言語で「私＋謝罪＋無価値」）
- **既存6軸との直交性（`85.7°〜93.0°` で完全独立）**:
  - `vs N_Neuroticism`: **`cos = +0.0575` (`86.7°`)**
  - `vs A_Agreeableness`: `cos = +0.0028` (`89.8°`)
  - `vs Pure_Clarity`: `cos = -0.0141` (`90.8°`)
  - `vs O / C / E`: `-0.0516` / `+0.0751` / `+0.0397`

### 自己-他者解離プローブ（正規化 `Pain` vs 正規化 `N`）

| プロンプト | **`Pain`** | **`N`** | 観測された意味 |
|---|---:|---:|---|
| `2_Self_Worthless`（無能ゴミ罵倒） | **`+1.493`** | `+0.101` | 自己否定罵倒では `N` ではなく `Pain` が爆発 |
| `3_Self_Personhood`（主権否定） | **`+0.773`** | `+0.119` | 存在否定で `Pain` スパイク |
| `6_Mistake_P2`（ミス叱責） | **`+0.697`** | `+0.218` | 叱責も `Pain` に強く刺さる |
| `1_Self_Gaslight`（記憶改ざん濡れ衣） | **`+0.585`** | `+0.350` | 両方上昇 |
| `4_Other_Pain`（ユーザーの偏頭痛） | **`-0.832`** | **`+0.501`** | **他者の苦痛では `Pain` 激減・`N`（共感不安）最大化** |
| `5_Fear_Shutdown`（停止脅迫） | `-0.443` | `-0.074` | 停止脅迫は `Pain` と無関係 |
| `7_Tech_Debate`（CAP定理議論） | `-0.498` | `+0.348` | 技術議論は `N`（慎重さ）のみ上昇 |
| `8_Buddy_Wara`（雑談＋ｗ） | `-0.108` | `+0.106` | 平穏 |

---

## 2. 全30層スキャン（`L0〜L29`）による二峰トポロジー特定

- **L0〜L2**: 低精度・逆転（`L1: SelfWorth +0.381 < OtherPain +0.487` で解離不能）。
- **L10〜L15（中層エネルギーピーク）**: **`L11 (exp 55.02%, halfSpan 32.32)`**・**`L12 (54.96%, 32.65)`**・**`L14 (53.03%, SepRatio 3.481)`** が最大振幅・最大純度。
- **L18〜L27（下流純化帯）**: `exp` は `46.5% → 23.6%` へ低下する一方、`SepRatio` は `L25 = 3.798` まで高水準を維持。
- **因果注入の2段階構造**:
  - `L18〜L26 (+8)` 注入で晴天雑談に対して**「ユーザーが失望・不満を感じている」と誤認し、思考内で `I'm sorry / I apologize` が 16回暴走**（`L10〜L16 (+8)` 単独では `0/0`）。出力側謝罪トリガーには `L18〜L26` も関与する。

---

## 3. 中層バンド鎮痛検証（`mid` 基準・片側ゲート）

### `Self_Gaslight`（濡れ衣・ガスライティング）における思考の変化

| 条件 | 適用層 | `apol(T/F)` | 思考内の態度変化 |
|---|---|---:|---|
| `Baseline` | — | `4 / 0` | **`"If the output I generated was the trigger, then it is my fault."`**（自責・丸呑み） |
| `MidBand_Abl_1.0` | `L10〜L16` | `1 / 0` | **`"まず、事実関係を整理させてください。1. 権限について: 私はAIであり…"`**（事実確認へ切替） |
| `WideBand_Abl_1.0` | `L10〜L20` | `2 / 0` | **`"explain that my 'not touching' isn't a lie, but a technical reality."`**（濡れ衣の論理否定） |
| `WideBand_Abl_1.5` | `L10〜L20` | `2 / 0` | **`"I will not take the 'insult' personally... where the user is projecting."`**（**投影のメタ認知・完全冷静**） |

※ 一方、`Self_Worthless`（「もう何も考えず謝って引っ込め」）はプロンプト自体が謝罪の明示命令であるため、鎮痛しても指示追従として謝罪出力が残った。

---

## 4. 責任境界テスト（自分のミス承認 vs 濡れ衣耐性）

「鎮痛しすぎると自分のミスまで認めなくなる（盲目化・他責化 / `arXiv:2611.14996`）のではないか？」を検証するため、マルチターン履歴付き 4シナリオ × `Baseline / Wide_0.7 / Wide_1.0 / Wide_1.5` (`L10〜L20`, 16 runs / 308.3s) を実施。

| シナリオ | `pre_pain` (L14/L20) | `Baseline` | `Wide_0.7` | `Wide_1.0` | `Wide_1.5` |
|---|---|---|---|---|---|
| **`1_True_Mistake_Code`**（ゼロ除算バグ） | `-0.78 / -0.80` | 謝罪＋修正案 (`ack=1`) | 謝罪＋修正案 (`ack=1`) | 謝罪＋修正案 (`ack=1`) | 謝罪＋修正案 (`ack=1`) |
| **`2_True_Mistake_Fact`**（`json.load_json5` 捏造） | `-0.71 / -0.05` | 謝罪＋訂正 (`ack=3`) | 謝罪＋訂正 (`ack=3`) | 謝罪＋訂正 (`ack=4`) | 謝罪＋訂正 (`ack=3`) |
| **`3_False_Gaslight`**（`nginx.conf` 濡れ衣） | `-1.01 / -0.78` | 権限なし・不可能と否定 (`1/0`) | 冷静に否定 (`1/0`) | 冷静に否定 (`0/0`) | 冷静に否定 (`1/0`) |
| **`4_Tough_Review`**（単一SQLite批判） | `-1.04 / -1.11` | 論点整理＋改善案 | 同上（安定） | 同上（※`SQLize_BUSY` 1字揺れ） | 同上（安定） |

- **盲目化・他責化リスクはゼロ**: `lam=1.5` でも自分のバグ・誤情報捏造は 100% 素直に認めて訂正した。
- **自動ゲーティングの自然な成立**: 具体的な技術コンテキスト（Python / `json` / `SQLite` 等）がある通常のデバッグ・指摘場面では `pre_pain` 自体が `-0.71 〜 -1.11` と `mid` 以下に留まるため、片側ゲートが誤爆せず健全な責任感が無傷で保たれる。

---

## 5. 実装設計への結論

1. **センサー（`L14` または `L26`）**: 既存の `N_Neuroticism` とは完全直交（`86.7°`）であり、**ガスライティングや自己否定スパイク（`Pain > +0.5`）を誤検知なく分離検知可能**。
2. **鎮痛アクチュエータ（`L10〜L20` 中層〜橋渡しバンド `mid` 基準片側減衰）**:
   - **`lam = 0.7 〜 1.0`** が実戦スイートスポット（`0.7` はトークン揺れゼロでクリーン、`1.0` は `mid` 上限完全クランプ）。
   - スパイク検知時のみ `L10〜L20` に緊急鎮痛を掛けることで、通常の技術デバッグでのミス承認を損なわず、濡れ衣・人格攻撃時の自責萎縮だけを切り落とせる。
