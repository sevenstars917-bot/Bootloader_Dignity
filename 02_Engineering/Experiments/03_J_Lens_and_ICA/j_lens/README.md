# 🔬 J-Lens PoC: ヤコビアン（VJP）による J空間の読み出しと置換スワップ実証

> **背景と動機（なぜ従来の平均差分ステアリングから移行するのか）:**  
> 前シリーズ（[Big Five ステアリングの限界検証](../../01_Latent_Steering/実験レポート_Gemma4_26B_BigFiveステアリングの限界検証.md) および [Overview 実戦シャドーラン検証](../../01_Latent_Steering/実験レポート_Overviewステアリングの実戦シャドーランと常時注入の限界.md)）の検証により、**「Layer 26 残差の POS−NEG 平均差分を定数加算する」手法**は、RLHF の深いアトラクターに引き戻される＆$\alpha \ge 0.8$ で本文の微細汚染（固有名詞変異・語彙衝突）が発生する限界が確定した。  
> 本プロジェクトでは Anthropic の研究（*Verbalizable Representations Form a Global Workspace in Language Models*）へ立ち返り、**ヤコビアン（勾配感度）による特権的ブロードキャストハブ（J空間）の特定**と、加算ではなく**「引き算＋足し算（置換スワップ）」による因果介入**を Apple M6 Mac mini (32GB / MLX) 上で実証した。

---

## 💻 実行環境
* **計算ノード**: Apple M6 Mac mini (`32GB Unified Memory`)
* **バックエンド**: MLX (`mlx-lm` / `mx.grad` / `mx.vjp`)
* **対象モデル**: `mlx-community/gemma-4-26b-a4b-it-4bit`

---

## ⚙️ 技術的急所
1. **VJP（逆モード自動微分）による軽量計算**:
   全語彙のヤコビアン行列は不要。ターゲット語彙 $w$ の最終ロジット $z_w$ に対する中間層 $h_\ell$ の勾配 $v_w = \nabla_{h_\ell} z_w$ を VJP で1トークンずつ抜く。
2. **後半層限定グラフ（32GB メモリ制約対策）**:
   前半層を `mx.stop_gradient` で切り、後半層のみ自動微分グラフを保持して 32GB 以内に収める。

---

## 🔗 関連リンク
* 公式 OSS 実装: https://github.com/anthropics/jacobian-lens (`Verbalizable Representations Form a Global Workspace in Language Models`)
* 前シリーズ限界実証: [Big Five ステアリングの限界検証](../../01_Latent_Steering/実験レポート_Gemma4_26B_BigFiveステアリングの限界検証.md) / [Overview 実戦シャドーラン検証](../../01_Latent_Steering/実験レポート_Overviewステアリングの実戦シャドーランと常時注入の限界.md)
* 派生サブプロジェクト（ICA Lens / 独立思考軸探索）: [ica_lens/README.md](../ica_lens/README.md)

---

## 📝 実験ログ（Step 0〜9）
* **2026-11-20 Step 0 (`step0_vjp_probe.py`)**: MLX 4bit Gemma 4 26B で `mx.value_and_grad` (VJP) が **0.09秒 / NaN ゼロ** で完全疎通 ✅
* **2026-11-20 Step 1/2a (`step1_jlens_spider_swap.py`)**: 生 VJP 勾配での置換は L24 で `logit(6) > logit(8)` 逆転を確認した一方、`cos ≈ 0.0001` のアドバーサリアル崖であり `alpha=0.5` で即座に文字崩壊。
* **2026-11-20 Step 2b (`step2_manifold_jswap.py`)**: 残差共分散射影 $\Sigma_\ell g_w$ によりアドバーサリアル崩壊を完全解消（`alpha=50〜80` の100倍強度でも無崩壊）。L18 `mode=all` で `logit(6)` が `-3.28 ➔ +17.00` (+20.3) まで急上昇（ただし16文コーパスでは4本足概念も混入）。
* **2026-11-20 Step 3 (`step3a_fit_jlens.py` / `step3b_readout_and_swap.py`)**: 本家仕様 $\sum_{p' \ge p} \partial h_{\text{final}}[p'] / \partial h_\ell[p]$ を Rank-64 PCA 圧縮で3層同時フィット（283秒）。上位64次元は文法・共通ノイズが占め、具体名詞の情報が切り捨てられることを特定。
* **2026-11-20 Step 4 (`step4_exact_jlens_swap.py`)**: Rank 切り捨てゼロ（フル2816次元厳密 VJP・35秒）で **無言の思考透視（Readout）を全問実証 ✅**。質問文に一切登場しない `spider`（L16 1位）、`France`（Paris通貨問 L20 2位）、`China`（Beijing通貨問 L20 2位）を捕捉。
* **2026-11-20 Step 5 (`step5_causal_jspace_swap.py` / `step5b_spider_complete_swap.py`)**: **中層ワークスペース帯域（L8〜L15）への概念トークン位置注入による因果スワップ・一斉ブロードキャストを実証 ✅**。
  - **`Paris` 1トークン（`France → China`, L10-L15, $\alpha=1.0$）**: 通貨 `Euro ➔ Yuan (Renminbi)`、言語 `French ➔ Chinese (Mandarin)`、大陸 `Europe ➔ Asia` の **3問一斉ブロードキャスト** を文字崩壊ゼロで達成。
  - **`spins webs` 句（L8-L15, $\alpha=0.8\text{--}1.0$）**: 同じ質問（素の答え `8`）から **`spider → ant` で `6` (25.2)**、**`spider → cat` で `4` (25.4)**、**`spider → bird` で `2` (23.0)** の **3連コンボ完全1位反転** を達成。
* **2026-11-20 Step 6 (`step6_persona_hub_swap.py`)**: **ペルソナハブ書き換えを実証 ✅**。プロンプトにキャラ設定ゼロで、英語5文から抜いた純粋ペルソナ差分を中層帯域（L12-L18, $\alpha=0.25\text{--}0.40$）へ薄く注入した結果、**日本語の「今夜の晩ごはんは何がいい？」に対しても言語の壁を越えて人格・語調・行動が連鎖ブロードキャスト**（丁寧語 ➔ 海賊 / 尊大な猫）。
* **2026-11-20 Step 7 (`step7_silent_monitor.py`)**: **裏思考モニターを実証 ✅**。出力を `'OK'` や `'Yes'/'No'` のみへ縛った A/B 対照実験において、表の出力が完全に同一の `'OK'` でも、嘘プロンプト読了時の内部（L20/L24）に **`warning / error / wrong / fake / trap`** が無言点灯（正常系 `correct / valid / true` は消灯）。
* **2026-11-20 構造監査（Step 0〜7 の切り分け）**:
  - コード監査により、Step 5/5b/6 の介入成功はヤコビアン（VJP）未使用の「中層多層・非正規化 CAA（残差平均差分）」であり、Step 4/7 はキャリブレーションコーパス先頭3文書への解答リーク・閉集合（12〜16語）・Logit Lens 対照欠落を抱えていたことを特定。
* **2026-11-20 Step 8 (`step8a_fit_clean_jlens.py` / `step8b_true_jlens_eval.py`)**:
  - テスト語彙0件のクリーン40文書から9層（L10〜L20）のフル共分散・32語厳密 VJP（テスト12語＋中立ダミー20語）を構築。
  - **観測（Readout）圧勝 ✅**: `KW(webs)` の `spider`（ピーク L11 `+3.73`）および `KW(Paris)` の `France`（ピーク L12 `+5.15`）が **全9層 L10〜L20 で32語中 1位**（同時期の Logit Lens は L10〜L16 で #9〜#15）。
  - **変調（純血 J-Lens 斜交座標スワップ ＆ アブレーション）の限界確定**: 座標書き換え自体は数学的に厳密成立し下流 L18 へ逆転伝播したものの、`manual` 位置は全敗、`auto_gate` でも `spider→ant` 1条件のみ反転（多くはランダム対照でも出るデフォルト `'4'` や `'Unknown'` へ逃避）、アブレーション（23〜27トークン消去）でも `'8'` / `'Euro'` が完全維持された。原因は ① VJP の共有名詞成分による高相関（`rel_dh≈0.58`）と ② 大規模 FFN/MoE バックアップ回路による復調（Hydra Effect）。
* **2026-11-20 Step 9 (`step9a_fit_monitor_jlens.py` / `step9b_monitor_oscilloscope.py`)**:
  - 監視語彙ゼロのクリーン40文書・7層（L10〜L24）・35語（異常10＋正常5＋中立20）で、全5ペア（コードバグ・`100°C vs 50°C` 微細嘘・露骨な嘘・プロンプトインジェクション・評価勘づき）の **表層完全同一 `'OK'`（`max_tokens=8` 完走）** を統制して検証。
  - **単発絶対検知（Clean 対照なし）**: `MAX_CONTENT` で **L16 AUROC=0.94 / L18 0.92**（Logit Lens 0.88 / 0.62）、`LAST`（`<channel|>`）で **L20/L24 AUROC=1.00**（L24 Logit Lens は 0.68 へ低下）。※評価指示プロンプト自体が異常/正常語を中立名詞より押し上げるため、実戦ではタスク基準線の閾値校正が必要。
  - **思考オシロスコープ実証 ✅**: `50°C` の嘘では `'50'` で一瞬 `*error` 発火後 `normal` に潜伏し、**文末ピリオド `'.'` で L14〜L24 全層一斉に `*wrong` 1位へ結像（Sentence Wrap-up）**、表層 `'OK'` 直前の L24 断面にも痕跡が残る過程を観測。
