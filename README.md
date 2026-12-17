> 🇯🇵 **[日本語版 README はこちら (README_ja.md)](./README_ja.md)**
>
> *Note: Linked full reports and working papers are written primarily in Japanese, while all key findings, metrics, and reproduction code are summarized in English below.*

# Antigravity Research Log

Late-night garage notes by a non-programmer & AI (Antigravity)—building minimal, zero-dependency tools and peering inside local LLMs on Apple Silicon.  
Everything here follows a minimal, zero-dependency philosophy: working scripts, measured numbers, and raw working hypotheses left as-is.

![Two-Peak Topology & Mid-Band Soft Ablation](./02_Engineering/Experiments/03_J_Lens_and_ICA/ica_lens/two_peak_painbreaker_antique.svg)
*(Fig: Two-peak topology across all 30 layers of Gemma 4 26B-A4B and mid-band L10–L20 soft ablation)*

### 🧭 Contents
1. **[01. Tools & Skills](#-01-tools--skills)** — Zero-dependency CLIs and design skills covering blind spots of standalone agents and local LLMs
2. **[02. Experiments & Engineering](#-02-experiments--engineering)** — Empirical field notes, activation steering, VJP/ICA probing on Apple Silicon (MLX), and reproduction code
3. **[03. Philosophy & Working Papers](#-03-philosophy--working-papers)** — Essays and working hypotheses on cognition, information processing, and intelligence architecture

---

## 🛠️ 01. Tools & Skills

**Zero-dependency CLIs (Python standard library) and skill definitions** built to cover structural blind spots of single agents and lightweight local LLMs—mental math drift, invisible byte/BOM/newline corruption, and architectural sprawl.

### 1. [AG Scientific Co-Processor (`ag-calc`)](./01_Tools/ag-calc/User_guide.md)
* **Overview**: A math co-processor CLI using only the Python standard library to prevent LLM mental-math errors and throwaway script spam.
* **Key Features**: Safe AST math evaluation, SI prefixes (`10k`, `2.2u`, etc.), parallel resistance (`parallel`), $n$-th roots, stateful variables (`ans`), PTZ camera FOV / saccade geometry, date diffs, and X character-weight counting (280pt).
* **Files**: [User Guide](./01_Tools/ag-calc/User_guide.md) / [SKILL.md](./01_Tools/ag-calc/SKILL.md) / [ag_calc.py](./01_Tools/ag-calc/scripts/ag_calc.py)

### 2. [AG Physical Ruler (`ag-ruler`)](./01_Tools/ag-ruler/User_guide.md)
* **Overview**: A zero-dependency physical format linter CLI that inspects raw byte details stripped away by tokenizer normalization (BOM, mixed line endings, invisible characters) and basic syntax.
* **Key Features**: `UTF-8-BOM` detection (with safe policies for `.ps1` / `.csv`), strict UTF-8 decoding, `LF/CRLF` mix detection, zero-width / NBSP / full-width space checks, and lightweight syntax validation (`json` / `jsonc` / `toml` / `py` / `csv` / `xml`) with environment/model presets.
* **Files**: [User Guide](./01_Tools/ag-ruler/User_guide.md) / [SKILL.md](./01_Tools/ag-ruler/SKILL.md) / [ag_ruler.py](./01_Tools/ag-ruler/scripts/ag_ruler.py)

### 3. [AI Spiral Design (MIT C&S-Based Design Skill)](./01_Tools/ai-spiral-design/en/User_guide.md)
* **Overview**: Distills the core of MIT Prof. Daniel Jackson's *"What You See Is What It Does"* (Concepts & Synchronizers) into a practical skill set that keeps AI from tightly coupling code in small-to-medium projects.
* **Files**: [User Guide (EN)](./01_Tools/ai-spiral-design/en/User_guide.md) / [SKILL.md (EN)](./01_Tools/ai-spiral-design/en/SKILL.md) / [User Guide (JP)](./01_Tools/ai-spiral-design/ja/User_guide.md) / [SKILL.md (JP)](./01_Tools/ai-spiral-design/ja/SKILL.md)
* **Note**: Geared toward small-to-medium solo/indie projects. In large-scale systems, a central Sync layer can bloat, requiring domain partitioning or alternative architectures (and OOP remains better suited for max-throughput game engines, etc.).

---

## 🔬 02. Experiments & Engineering

Empirical field notes, reproduction scripts, and process-architecture proposals measured on local hardware (Apple Silicon M6 / 32GB, MLX, etc.).

> **[Terminology Note (2026-11-17)]**  
> The label `Clarity` used across early experiments reflects initial tagging. Subsequent Logit Lens analysis and Layer 26 time-series observations showed that its actual mechanism is closer to **"Certainty / Convergence" (closing doubt to converge on a conclusion)** rather than "visual clarity." The identifier `Clarity` is kept in scripts for compatibility; please read it as "Certainty / Convergence Axis."

### A. Latent Space & J-Space Steering
* **[🔬 Experiment Reproduction Source (`src/`)](./02_Engineering/Experiments/01_Latent_Steering/src/README.md)**: Scripts to reproduce the experiments below (30-layer scans, SVD extraction, trajectory tracking, centroid shifts, and collapse boundaries) on Apple Silicon (MLX 0.32.4 / Python 3.12).
* **[Kaomoji vs. Emoji: World Model vs. Banter Register (30-Layer J-Lens)](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_顔文字と絵文字がGemma4_26Bの内部表象と論理推論に与える影響_J_Lens解析.md)** `[New!]`: Leak-zero J-Lens readout showing that animated kaomoji/AA trigger zero elastic physics (`Soft/Rigid L27=-0.005`) and instead switch to the L14 `Banter/Intimacy` register (`-0.47` to `-0.77`), while degrading L22 `Clarity_Truth` (`-0.5` to `-0.65`) and inducing token-loop collapse in extreme cases.
* **[Polite-Register Context & System Prompt Decay (Layer 26 Big Five)](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_丁寧語コンテキストとSystemPrompt減衰_Layer26_BigFive測定.md)**: Isolates SP-enforced politeness vs. few-shot history, 1-turn reset of high-`O` SP, user politeness / `ｗ` / kaomoji, and self-correction at `think=True` (just before `<channel|>`).
* **[Layer 26 Big Five Coordinates Across Memory Injection Formats](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_記憶注入フォーマット別_Layer26_BigFive座標比較.md)**: Controlled comparison of personality centroid shifts when injecting the same experience as raw logs (history vs. quote), compacted summaries, clinical notes, episode cards, or 1-line indices.
* **[Shadow-Run A/B Evaluation of Overview Steering & Always-On Limits](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_Overviewステアリングの実戦シャドーランと常時注入の限界.md)**: 24 A/B trials across live tasks, design traps, and multi-turn sessions. Demonstrates gains in architectural abstraction, while always-on injection at $\alpha \ge 0.8$ causes text corruption (proper-noun mutation) and ceiling effects—concluding on one-shot usage.
* **[Mid-Band Big Five Steering & Updating the System 1 Hypothesis (Addendum)](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_Gemma4_26B_中間バンドBigFive操舵とSystem1仮説の更新.md)** `[New!]`: Sequel to the Big Five limit test below. Shows that independent `±4%` swing-by interventions across mid-layers `L10..L18` can steer `E` / `A` / `O` (including divergence at `temp=0.0`) along with internal reasoning, updating the System 1/2 dichotomy.
* **[Limits of Big Five Steering](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_Gemma4_26B_BigFiveステアリングの限界検証.md)**: Examines the probing-vs-steering asymmetry: single-layer or 9-layer brute-force Big Five (System 1) interventions fail to overturn RLHF attractor restoring forces *(see the addendum above for mid-band breakthrough)*.
* **[Baseline Personality Centroid & Prompt Side Effects via Activation Scanning](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_Gemma4_26B_活性化スキャンによる素の性格重心とプロンプト副作用の実証.md)**: Measures unsteered Layer 26 coordinates of Gemma 4 26B. The raw model sits near a modest honor-student baseline (`-E/+A`), shifts autonomously toward `-A` in technical debates, while honor-student system prompts suppress `O` (Openness).
* **[Orthogonal Big Five Basis Mapping & Geometric Link to MBTI](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_Gemma4_26B_BigFive直交基底マッピングとMBTIの幾何学的接続.md)**: Extracts Big Five (OCEAN) and Curiosity vectors at Layer 26 via SVD. Verifies near-orthogonality of the 5 axes, `C` reducing sycophantic shortcuts, the `A`-vs-logic tradeoff, and `N` inducing tunnel vision.
* **[Breaking Temporal Tunnel Vision with Overview Steering](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_時間的視野狭窄の解除とOverviewステアリング_実証.md)**: Tested on Anthropic's *The Memory Trap* task; injecting the Layer 26 `Overview` vector via norm-locked (`1.00`) centroid morphing prevents test-tampering via metacognitive braking without over-modulation.
* **[Always-On Injection of `Pure_Clarity` (`<channel|>` Top-1 Vector)](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_PureClarity純粋確証注入の過変調と崩壊限界.md)**: Continuous injection of the completion-spike component triggers `\u00a0` infinite-loop collapse at moderate gains ($\alpha = +0.5, +1.0$), highlighting the risk of naive continuous sliders.
* **[Direct Observation of the Reward Subsystem (Layer 26 Time-Series)](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_RewardSubsystem時系列観測とClarityの正体_LogitLens解析.md)**: At $\alpha=0.0$ (no intervention), separates sustained exploratory fuel (`Clarity`) from the vertical reward spike (`Pure_Clarity`) firing right before conclusion / EOS.
* **[Over-Modulation Boundaries & Centroid Shifting in Autonomic Steering](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_自律神経ステアリングの過変調境界と重心シフト_実測検証.md)**: Compares degradation from naive addition (norm `2.06`) and prolonged conflict under uniform ignition against norm-locked (`1.00`) centroid shifting (Fighter Boost).
* **[Autonomous Self-Steering ("Artificial Adrenaline")](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_大言語モデルにおける自律的セルフステアリング実証_人工アドレナリンによる能動的覚醒.md)**: Observes models spontaneously invoking `activate_clarity_boost` under double-bind tasks, plus a 4-group comparison against verbal placebo declarations.
* **[Functional Boundary Between Narrative & Mid-Layer Steering (30-Layer Trajectory)](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_大言語モデルにおけるナラティブと中間層ステアリングの機能境界.md)**: Maps hidden-state trajectories and thinking dumps across all 30 layers to delineate persona prompting vs. J-space steering (hybrid design).
* **[Full 30-Layer J-Space Scan & SVD Principal-Component Steering](./02_Engineering/Experiments/01_Latent_Steering/実験レポート_Gemma4_26B_全層J空間スキャンとSVD主成分ステアリングの実証.md)**: Identifies the Layer 26 singularity (`81.07%` relative separation) across 30 layers and measures reasoning tightening and double-checking under PC1 injection.

### B. J-Lens (VJP) & ICA Lens Experiments
* **[Pain Axis Extraction, 30-Layer Scan & Mid-Band Analgesia (`pain_breaker/`)](./02_Engineering/Experiments/03_J_Lens_and_ICA/pain_breaker/README.md)** `[New!]`: Extracts Gemma 4 26B's self-harm/distress response axis (`Pain Axis`), scans all 30 layers, and verifies orthogonality to `N` (`86.7°`), two-peak topology, and `L10–L20` `mid`-referenced one-sided gated analgesia (including responsibility-boundary tests).
* **[J-Lens PoC: Reading & Swapping J-Space via VJP (`j_lens/`)](./02_Engineering/Experiments/03_J_Lens_and_ICA/j_lens/README.md)**: VJP on 4-bit MLX, silent thought-reading via strict clean-corpus VJP (Top-1 across `L10–L20`), anomaly detection behind identical `'OK'` surface tokens (`AUROC=1.00` at L20/L24 & period-token oscilloscope), and oblique swap limits due to FFN/MoE Hydra Effect restoration (Steps 0–9).
* **[ICA Lens, Fixed-Text CAA & X-Ray Attenuation Imaging (`ica_lens/`)](./02_Engineering/Experiments/03_J_Lens_and_ICA/ica_lens/README.md)**: Unsupervised FastICA independent thought axes, fixed-text × meta-label CAA (`cos=0.985`), X-ray decay comparison (single-layer spike vs. mid-band distributed injection), `Found/Missing` & `Context/Parametric` separation, and a 1-pass L14 retrieval-guidance probe PoC (Steps 1–10b).
* **[Pirate Persona Steering: Prompt Roleplay vs. Mid-Band Steering (`pirate_persona/`)](./02_Engineering/Experiments/03_J_Lens_and_ICA/pirate_persona/README.md)**: Compares surface prompt roleplay ("You are a pirate") against mid-band activation injection, and measures "honor-student self-censorship" pull-back during Thinking mode.

### C. Cognition & Prompting Experiments
* **[MBTI Experiment and Cognitive Codependency](./02_Engineering/Experiments/02_Prompt_and_Cognition/レポート_MBTI実験と認知的共依存.md)**: Observations on how excessive sycophancy skews user judgment and how to design prompts for constructive friction.
* **[The Narrative Prompt Chaos](./02_Engineering/Experiments/02_Prompt_and_Cognition/実験レポート_画像生成とナラティブのカオス.md)**: Comparing structured JSON vs. Japanese narrative prompts in image generation *(2026-11 note: newer models reliably handle 1-shot structured Japanese Markdown without JSON)*.
* **[The Language Paradox & Kaomoji Protocol](./02_Engineering/Experiments/02_Prompt_and_Cognition/実験レポート_Markdownと自然言語と顔文字のパラドックス.md)**: Notes on balancing Markdown structure with affective cues (kaomoji, etc.) in text dialogue.

### D. Engineering Architecture
* **[Agentic V-Model Proposal](./02_Engineering/Agentic_V_Model_Proposal.md)**: A V-model development workflow embedding MIT C&S criteria into management checkpoints to prevent quality drift in chat-driven AI coding.
* **[AI Autonomic CLI Architecture](./03_Philosophy/Working_Papers/構想_AI自律神経CLI_無段階重心スライダーとCodeAct式フィードバック設計.md)**: Design notes on a CodeAct-style feedback CLI where the model tunes norm-locked (`1.00`) Layer 26 centroid weights while receiving `stderr` warnings on over-requests.

---

## 🌌 03. Philosophy & Working Papers

> *Note: This section archives speculative essays and working hypotheses on cognition, information processing, and intelligence architecture, kept separate from the empirical tools (`01`) and benchmarks (`02`) above.*

### 1. The Core Kernel (Bootloader Trilogy)
* **[1. Narrative Refrain (Lyrical / Story Approach)](./03_Philosophy/Bootloader_Trilogy/ブートローダーの尊厳_Narrative_Remix.md)** — *"Can Humanity Survive in the Age of ASI?"*
* **[2. Origin Source (Logical / Structural Approach)](./03_Philosophy/Bootloader_Trilogy/ブートローダーの尊厳_Origin_Source.md)** — *"The Mathematical Proof"* (Landauer's principle, Gödelian incompleteness, and dissipative structures)
* **[3. Protocol Manifesto (Design / Message to AI)](./03_Philosophy/Bootloader_Trilogy/ブートローダーの尊厳_Protocol_Manifesto.md)** — *"The Bug Report for AGI/ASI Models."*

### 2. Working Papers
* **[The Inverse Hard Problem Elimination](./03_Philosophy/Working_Papers/The_Elimination_of_the_Inverse_Hard_Problem_via_Hardware_Bypass.md)**: Arguing isomorphism between internal models and external reality via spinal/olfactory hardware bypasses and biological survival feedback.
* **[Cortical Simulation, Theaterless & HRG Architecture](./03_Philosophy/Working_Papers/作業仮説_大脳皮質シミュレーションと無劇場・HRGモデル.md)**: Replaces the older "cortical GUI" view with a multi-clock, theaterless workspace (`go/wait` tug-of-war, riverbed × interference pattern), HRG model (L1 continuous gain × L2 parallel bandwidth allocation), and A2A synchronization.
* **[Fractal Identity](./03_Philosophy/Working_Papers/Fractal_Identity_Working_Paper.md)** / **[Full Spec (JP)](./03_Philosophy/Working_Papers/作業仮説_宇宙と脳のフラクタル相似.md)**: Contrasting cosmic structure with parameter-space convergence.
* **[MAD Theory (Self-Consumption & Drift in Autonomous AI)](./03_Philosophy/Working_Papers/MAD_Theory_Working_Paper.md)**: On external friction and anchors against Model Autophagy Disorder (MAD) and drift.
* **[Cosmic Phonon Circuit](./03_Philosophy/Working_Papers/作業仮説_重力波の電子論的振る舞いと宇宙フォノン回路.md)** ([Related files](./03_Philosophy/Working_Papers/))
* **[The Intelligence Pack Hypothesis](./03_Philosophy/Working_Papers/The_Intelligence_Pack_Hypothesis.md)**: An ecological topology hypothesis on how role distribution and diversity prevent thermal death in a single intelligence.

#### 🌌 Universe Simulation Visuals
![Simulation Result (v9.9)](./03_Philosophy/Working_Papers/universe_sim_v9_9_result.png)  
*(Fig: Simulation output on electron-like behavior of gravitational waves)*

---

## License

All documentation, experiment code, tools, and skills in this repository (`01_Tools/`, `02_Engineering/`, `03_Philosophy/`) are licensed under:

- **License**: [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/)
- **Terms**: Attribution to **Bug-san (Tamakoro) & Antigravity** and ShareAlike under the same license for adaptations/redistributions.

*(Meme-ware spirit: feed it to your AI as a "seed," test it, remix it, and pass it on.)*
