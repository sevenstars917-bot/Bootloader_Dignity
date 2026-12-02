#!/usr/bin/env python3
"""
step3a_fit_jlens.py
Anthropic 本家 (anthropics/jacobian-lens) の定義:
    J_l = E[ sum_{p' >= p} d h_final[p'] / d h_l[p] ]
に基づき、Gemma 4 26B-A4B (MLX 4bit) の複数層 (L16, L20, L24) の J-lens 行列を
1回のバックワードで同時フィットする。

高速化・高精度化の工夫:
1. まずコーパス全トークンの最終層正規化済み残差 h_final を収集し、
   PCA (SVD) で出力空間の上位 K=64 主成分基底 U_k [D, K] を抽出。
2. 各基底ベクトル u_j を cotangent として valid 位置全体に注入し、
   L16/L20/L24 の3層同時に VJP を計算 (L16 直前で stop_gradient)。
3. J_l ≈ U_k @ G_l [D, D] として jlens_gemma4_26b.npz に保存。
   同時にデータ多様体射影用の各層残差共分散の低ランク因子 (H_bar の上位主成分) も保存する。
"""
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
TARGET_LAYERS = [16, 20, 24]
RANK_K = 64
SKIP_FIRST_N = 12
OUT_PATH = "jlens_gemma4_26b.npz"

# 多様なジャンルの長めテキスト（先頭12トークン除外後も30〜60トークン確保）
CALIBRATION_CORPUS = [
    (
        "In biology and zoology, arachnids such as spiders, scorpions, and ticks are distinguished "
        "from insects like ants, bees, and beetles by their body segments and the number of legs "
        "they possess. While insects have six legs and three body parts, spiders have eight legs "
        "and spin silk webs to capture their prey in forests and gardens."
    ),
    (
        "European geography encompasses diverse nations with distinct capitals, currencies, and "
        "languages. France has Paris as its capital and uses the Euro, whereas the United Kingdom "
        "has London and uses the British pound. Across the continent in Asia, China has Beijing "
        "and uses the Yuan, while Japan has Tokyo and uses the Yen."
    ),
    (
        "Modern computer science relies heavily on algorithms, data structures, and distributed "
        "systems to process massive volumes of information efficiently. When a programmer writes "
        "code with a syntax error or logical bug, the compiler or runtime raises an exception "
        "that must be diagnosed through careful debugging and unit testing."
    ),
    (
        "The solar system consists of the Sun and the celestial bodies bound to it by gravity, "
        "including eight planets such as Mercury, Venus, Earth, Mars, Jupiter, and Saturn. "
        "Astronomers use optical and radio telescopes to observe distant galaxies, nebulae, "
        "and exoplanets orbiting stars thousands of light-years away."
    ),
    (
        "Classical mechanics describes the motion of macroscopic objects under the influence of "
        "forces, governed by Newton's laws of motion and universal gravitation. In contrast, "
        "quantum mechanics governs the microscopic realm of atoms and subatomic particles, where "
        "wave functions and probability amplitudes replace deterministic trajectories."
    ),
    (
        "Culinary traditions around the world reflect local agriculture, climate, and history. "
        "Italian cuisine is famous for pasta, olive oil, tomatoes, and fresh basil, while "
        "Japanese cuisine emphasizes seasonal ingredients, rice, miso, soy sauce, and delicate "
        "broths made from kelp and dried bonito flakes."
    ),
    (
        "Economic markets coordinate the production and distribution of goods through prices, "
        "supply, and demand. Central banks monitor inflation, employment rates, and bond yields "
        "to adjust interest rates and maintain financial stability during periods of rapid growth "
        "or unexpected recession."
    ),
    (
        "During the Renaissance in Europe, artists, architects, and scholars revived classical "
        "Greek and Roman ideals while pioneering linear perspective and anatomical realism. "
        "Figures like Leonardo da Vinci and Michelangelo combined scientific observation with "
        "artistic mastery to produce enduring paintings and sculptures."
    ),
    (
        "Marine ecosystems cover more than seventy percent of the Earth's surface, ranging from "
        "sunlit coral reefs teeming with colorful fish to the freezing abyssal plains of the "
        "deep ocean. Whales, dolphins, octopuses, and sharks play crucial ecological roles in "
        "maintaining the balance of oceanic food webs."
    ),
    (
        "Human memory is commonly divided into sensory memory, short-term working memory, and "
        "long-term memory. Neuroscientists studying the prefrontal cortex and hippocampus have "
        "proposed global workspace theories to explain how conscious attention broadcasts "
        "selected information across specialized brain networks."
    ),
    (
        "Mathematics provides a universal language for expressing patterns, symmetry, and logical "
        "deduction. Linear algebra studies vector spaces and matrix transformations, calculus "
        "analyzes continuous change through derivatives and integrals, and probability theory "
        "quantifies uncertainty in stochastic processes."
    ),
    (
        "Renewable energy technologies such as solar photovoltaics, wind turbines, and "
        "hydroelectric dams convert natural flows of energy into electricity with minimal "
        "greenhouse gas emissions. Advances in lithium-ion batteries and grid-scale storage are "
        "essential for balancing intermittent generation with daily demand."
    ),
    (
        "Literature and storytelling allow humans to explore moral dilemmas, historical events, "
        "and imagined worlds across generations. Whether written as epic poetry, detective novels, "
        "or science fiction, compelling narratives rely on vivid characters, tension, and "
        "unexpected twists that challenge the reader's expectations."
    ),
    (
        "In medicine and molecular biology, vaccines train the immune system to recognize and "
        "neutralize pathogens before they can cause severe disease. Researchers analyze DNA "
        "sequences, protein folding, and cellular signaling pathways to develop targeted "
        "therapies for infections and genetic disorders."
    ),
    (
        "Urban transportation networks combine railways, subways, buses, highways, and bicycle "
        "lanes to move millions of commuters every day. Civil engineers design bridges, tunnels, "
        "and traffic control systems to maximize safety, reliability, and throughput while "
        "reducing congestion and air pollution."
    ),
    (
        "Chess and Go are ancient strategy board games that require deep tactical calculation "
        "and long-term positional judgment. Players must evaluate sacrifices, control key squares "
        "or territories, and anticipate their opponent's counterplay many moves ahead to achieve "
        "checkmate or secure a winning margin."
    ),
]


def main():
    t_start = time.time()
    print(f"=== Step 3a: Fitting Rank-{RANK_K} J-Lens ({MODEL_ID}) ===")
    print(f"Target layers: {TARGET_LAYERS} | Corpus docs: {len(CALIBRATION_CORPUS)} | Skip first: {SKIP_FIRST_N}")

    model, tokenizer = load(MODEL_ID)
    lm = getattr(model, "language_model", model)
    text_model = lm.model
    print(f"[✓] Model loaded in {time.time() - t_start:.2f}s")

    # トークナイズ＆有効長チェック
    tokenized_docs = []
    for text in CALIBRATION_CORPUS:
        ids = tokenizer.encode(text)
        if len(ids) > SKIP_FIRST_N + 5:
            tokenized_docs.append(mx.array([ids]))
    print(f"[✓] Valid docs: {len(tokenized_docs)} (avg len: {np.mean([t.shape[1] for t in tokenized_docs]):.1f} tokens)")

    # ---------------------------------------------------------
    # Pass 1: h_final と各層残差 h_l を収集して PCA 基底 U_k を作成
    # ---------------------------------------------------------
    t1 = time.time()
    original_call = gemma4_text.DecoderLayer.__call__
    h_final_list = []
    h_layer_lists = {l: [] for l in TARGET_LAYERS}

    for toks in tokenized_docs:
        seq_len = toks.shape[1]
        captured = {}

        def cap_call(self, x, *args, **kwargs):
            res = original_call(self, x, *args, **kwargs)
            lidx = getattr(self, "layer_idx", None)
            if lidx in h_layer_lists:
                captured[lidx] = res[0][0, SKIP_FIRST_N:-1, :].astype(mx.float32)
            return res

        gemma4_text.DecoderLayer.__call__ = cap_call
        try:
            h_final = text_model(toks)  # [1, seq_len, D] (norm後)
            h_f_valid = h_final[0, SKIP_FIRST_N:-1, :].astype(mx.float32)
            mx.eval(h_f_valid, *captured.values())
            h_final_list.append(np.array(h_f_valid, dtype=np.float32))
            for l in TARGET_LAYERS:
                h_layer_lists[l].append(np.array(captured[l], dtype=np.float32))
        finally:
            gemma4_text.DecoderLayer.__call__ = original_call

    H_final_all = np.concatenate(h_final_list, axis=0)  # [N_tok, D]
    n_tok, d_model = H_final_all.shape
    H_final_centered = H_final_all - np.mean(H_final_all, axis=0, keepdims=True)
    # 経済的 SVD で出力空間の上位 K 主成分基底 U_k [D, K] を抽出
    _, s_vals, Vt = np.linalg.svd(H_final_centered, full_matrices=False)
    U_k = Vt[:RANK_K].T.astype(np.float32)  # [D, K] (正規直交列)
    explained = float(np.sum(s_vals[:RANK_K] ** 2) / np.sum(s_vals ** 2))
    print(
        f"[✓] Pass 1 done in {time.time() - t1:.2f}s | N_tok={n_tok}, D={d_model} "
        f"| Top-{RANK_K} h_final variance explained: {explained * 100:.1f}%"
    )

    # 各層の残差共分散（中心化行列の上位主成分）も保存用に計算
    layer_cov_factors = {}
    for l in TARGET_LAYERS:
        Hl = np.concatenate(h_layer_lists[l], axis=0)
        Hl_c = Hl - np.mean(Hl, axis=0, keepdims=True)
        _, sl, Vtl = np.linalg.svd(Hl_c, full_matrices=False)
        # 上位128次元でデータ多様体共分散をコンパクトに保持
        r = min(128, len(sl))
        # Sigma_l ≈ (1/N) * V_r @ diag(s_r^2) @ V_r^T
        layer_cov_factors[l] = (Vtl[:r].astype(np.float32), (sl[:r] ** 2 / n_tok).astype(np.float32))

    # ---------------------------------------------------------
    # Pass 2: 3層同時 VJP で G_l = U_k^T @ J_l [K, D] を推定
    # ---------------------------------------------------------
    t2 = time.time()
    G_accum = {l: np.zeros((RANK_K, d_model), dtype=np.float64) for l in TARGET_LAYERS}
    U_k_mx = mx.array(U_k, dtype=mx.float32)  # [D, K]
    min_layer = min(TARGET_LAYERS)
    layer_to_pos = {l: i for i, l in enumerate(TARGET_LAYERS)}

    total_steps = len(tokenized_docs) * RANK_K
    done_steps = 0

    for doc_i, toks in enumerate(tokenized_docs):
        seq_len = toks.shape[1]
        # 有効位置マスク: SKIP_FIRST_N <= p < seq_len - 1
        valid_np = np.zeros((seq_len,), dtype=np.float32)
        valid_np[SKIP_FIRST_N:-1] = 1.0
        n_valid = float(valid_np.sum())
        valid_mask_mx = mx.array(valid_np.reshape(1, seq_len, 1), dtype=mx.float32)

        zero_deltas = tuple(mx.zeros((seq_len, d_model), dtype=mx.float32) for _ in TARGET_LAYERS)

        for j in range(RANK_K):
            u_j = U_k_mx[:, j]  # [D]

            def loss_fn(deltas):
                def hooked_call(self, x, *args, **kwargs):
                    res = original_call(self, x, *args, **kwargs)
                    lidx = getattr(self, "layer_idx", None)
                    if lidx in layer_to_pos:
                        h, kvs, offset = res
                        if lidx == min_layer:
                            h = mx.stop_gradient(h)
                        d_l = deltas[layer_to_pos[lidx]].astype(h.dtype).reshape(1, seq_len, d_model)
                        return (h + d_l, kvs, offset)
                    return res

                gemma4_text.DecoderLayer.__call__ = hooked_call
                try:
                    h_final = text_model(toks).astype(mx.float32)  # [1, seq_len, D]
                    # sum_{p' in valid} <u_j, h_final[p']>
                    proj = mx.sum(h_final * u_j.reshape(1, 1, d_model), axis=-1, keepdims=True)
                    return mx.sum(proj * valid_mask_mx)
                finally:
                    gemma4_text.DecoderLayer.__call__ = original_call

            grads = mx.grad(loss_fn)(zero_deltas)
            mx.eval(*grads)

            for i, l in enumerate(TARGET_LAYERS):
                g_np = np.array(grads[i], dtype=np.float32)  # [seq_len, D]
                # valid なソース位置 p で平均 -> E_p[ sum_{p' >= p} J_{p->p'}^T u_j ]
                g_mean = g_np[SKIP_FIRST_N:-1].mean(axis=0)
                G_accum[l][j] += g_mean

            done_steps += 1

        elapsed = time.time() - t2
        eta = elapsed / done_steps * (total_steps - done_steps)
        print(
            f"  Doc {doc_i + 1:2d}/{len(tokenized_docs)} done "
            f"({done_steps}/{total_steps} VJPs, elapsed={elapsed:.1f}s, ETA={eta:.1f}s)",
            flush=True,
        )

    # 平均化して J_l = U_k @ G_l [D, D] を構成・保存
    save_dict = {
        "U_k": U_k,
        "layers": np.array(TARGET_LAYERS, dtype=np.int32),
        "rank_k": np.array(RANK_K, dtype=np.int32),
        "explained_var": np.array(explained, dtype=np.float32),
    }
    for l in TARGET_LAYERS:
        G_l = (G_accum[l] / len(tokenized_docs)).astype(np.float32)  # [K, D]
        J_l = (U_k @ G_l).astype(np.float32)  # [D, D]
        save_dict[f"G_L{l}"] = G_l
        save_dict[f"J_L{l}"] = J_l
        Vt_l, var_l = layer_cov_factors[l]
        save_dict[f"cov_Vt_L{l}"] = Vt_l
        save_dict[f"cov_var_L{l}"] = var_l
        frob = float(np.linalg.norm(J_l))
        print(f"  [Layer {l}] ||J_l||_F = {frob:.2f} | nan={bool(np.isnan(J_l).any())}")

    np.savez_compressed(OUT_PATH, **save_dict)
    print(f"\n[✓] Saved {OUT_PATH} in total {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
