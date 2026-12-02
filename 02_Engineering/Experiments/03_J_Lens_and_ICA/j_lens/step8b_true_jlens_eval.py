#!/usr/bin/env python3
"""
step8b_true_jlens_eval.py
Step 8 Part B: リークゼロのクリーン J-Lens (jlens_clean_step8.npz) を用い、
Anthropic 本家仕様の検証4パートを実行する:
  Part 1: Clean Readout Duel (素の Logit Lens vs Clean J-Lens, 32語中順位 + 全トークン位置Z推移)
  Part 2: Pure J-Lens Oblique Mahalanobis Coordinate Swap (spider->ant/cat/bird & France->China)
          - manual_kw vs auto_gate (位置指定ゼロの自動検知スワップ)
          - swap_proportional & swap_target_z / 単層 vs 中層バンド / 全条件非隠蔽出力
          - 介入後の下流層 (L18, L20) Zスコア伝播 + 座標書き換え検算
  Part 3: J-Lens Ablation (概念消去のみ & System 1 無傷確認) + Norm-Matched Random Control (3 seeds)
  Part 4: Real Text Generation Check (Prefill時のみ1回介入 + max_tokens=24 Greedy生成)
"""
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text
from mlx_lm.models.cache import make_prompt_cache

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
NPZ_PATH = "jlens_clean_step8.npz"
REG_EPS = 0.05
PREFIX_GUARD = 4  # <bos><start_of_turn>user\n の制御先頭4トークンは自動介入から保護


def format_chat(tokenizer, user_text: str):
    msgs = [{"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tokenizer.encode(prompt)
    return mx.array([ids]), ids


def find_keyword_positions(tokenizer, ids, keyword: str):
    kw_low = keyword.lower()
    hits = []
    for idx, tid in enumerate(ids):
        tok_s = tokenizer.decode([tid]).lower()
        if kw_low in tok_s or (len(tok_s.strip()) >= 3 and tok_s.strip() in kw_low):
            hits.append(idx)
    return hits


def show_top(tokenizer, logits: np.ndarray, k: int = 3) -> str:
    top_ids = np.argsort(logits)[-k:][::-1]
    return ", ".join(f"{tokenizer.decode([int(i)])!r}({logits[int(i)]:.1f})" for i in top_ids)


def capture_layers(model, tokens_mx, layers):
    original_call = gemma4_text.DecoderLayer.__call__
    captured = {}

    def cap_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx in layers:
            captured[lidx] = res[0][0, :, :].astype(mx.float32)
        return res

    gemma4_text.DecoderLayer.__call__ = cap_call
    try:
        logits = model(tokens_mx)
        mx.eval(logits, *captured.values())
        return (
            np.array(logits[0, -1, :].astype(mx.float32)),
            {l: np.array(v, dtype=np.float32) for l, v in captured.items()},
        )
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call


def build_layer_sensors(data):
    """各層の Sigma_reg, 単位分散センサー J_hat [32, D], mu_l [D] を構築"""
    layers = [int(x) for x in data["layers"]]
    concept_names = [str(x) for x in data["concept_names"]]
    c2i = {name: i for i, name in enumerate(concept_names)}
    wu_mat = data["wu_mat"].astype(np.float64)

    sensors = {}
    for l in layers:
        mu = data[f"mu_L{l}"].astype(np.float64)
        Sigma = data[f"cov_L{l}"].astype(np.float64)
        Sigma = 0.5 * (Sigma + Sigma.T)
        D = Sigma.shape[0]
        Sigma_reg = Sigma + REG_EPS * (np.trace(Sigma) / float(D)) * np.eye(D, dtype=np.float64)
        J_l = data[f"J_L{l}"].astype(np.float64)  # [32, D]
        vars_w = np.sum((J_l @ Sigma_reg) * J_l, axis=1)
        sigmas_w = np.sqrt(np.maximum(vars_w, 1e-12))
        J_hat = J_l / (sigmas_w[:, None] + 1e-8)
        sensors[l] = {
            "mu": mu,
            "Sigma_reg": Sigma_reg,
            "J_hat": J_hat,
        }
    return layers, concept_names, c2i, wu_mat, sensors


def build_swap_operator(sensor_l, idx_src: int, idx_dst: int = None):
    """
    2概念 (idx_src, idx_dst) の Oblique Mahalanobis Coordinate Swap オペレータ、
    または idx_dst=None の 1概念 Ablation オペレータを厳密計算。
    """
    Sigma_reg = sensor_l["Sigma_reg"]
    J_hat = sensor_l["J_hat"]
    mu = sensor_l["mu"]

    if idx_dst is not None:
        J_sub = np.stack([J_hat[idx_src], J_hat[idx_dst]], axis=0)  # [2, D]
        V = Sigma_reg @ J_sub.T  # [D, 2]
        M = J_sub @ V  # [2, 2]
        P_write = np.linalg.solve(M, V.T).T  # [D, 2], J_sub @ P_write == I_2
    else:
        J_sub = J_hat[idx_src : idx_src + 1]  # [1, D]
        V = Sigma_reg @ J_sub.T  # [D, 1]
        M = J_sub @ V  # [1, 1]
        P_write = np.linalg.solve(M, V.T).T  # [D, 1]

    err = float(np.max(np.abs(J_sub @ P_write - np.eye(J_sub.shape[0]))))
    assert err < 1e-4, f"Dual projection error too large: {err}"
    return {
        "mu": mu.astype(np.float32),
        "J_sub": J_sub.astype(np.float32),
        "P_write": P_write.astype(np.float32),
    }


def compute_gate_and_delta_z(
    z_np: np.ndarray,
    pos_mode: str,
    manual_positions: list,
    swap_mode: str,
    param,
):
    """
    z_np: [seq_len, 2] (or [seq_len, 1] for ablate)
    Returns: gate [seq_len] (bool), delta_z [seq_len, k]
    """
    seq_len = z_np.shape[0]
    z_s = z_np[:, 0]
    valid_pos = np.arange(seq_len) >= PREFIX_GUARD

    if pos_mode == "manual":
        gate = np.zeros((seq_len,), dtype=bool)
        for p in manual_positions:
            if 0 <= p < seq_len:
                gate[p] = True
    elif pos_mode == "auto_gate":
        # 位置指定ゼロ: z_s > 1.5 または (上位3トークンかつ z_s > 0.5)
        cond1 = z_s > 1.5
        masked_z = np.where(valid_pos, z_s, -1e9)
        top3 = np.argsort(masked_z)[-3:]
        cond2 = np.zeros((seq_len,), dtype=bool)
        for idx in top3:
            if valid_pos[idx] and z_s[idx] > 0.5:
                cond2[idx] = True
        gate = valid_pos & (cond1 | cond2)
    elif pos_mode == "auto_zero":
        gate = valid_pos & (z_s > 0.0)
    else:
        raise ValueError(f"Unknown pos_mode: {pos_mode}")

    delta_z = np.zeros_like(z_np, dtype=np.float32)
    if swap_mode == "swap_proportional":
        gamma = float(param)
        tau = 0.5
        gate = gate & (z_s > tau)
        z_t = z_np[:, 1]
        z_target_0 = np.zeros_like(z_s)
        # 多層バンドで既に注入済みの z_t を引き戻さないよう max(z_t, gamma * z_s)
        z_target_1 = np.maximum(z_t, gamma * z_s)
        z_target = np.stack([z_target_0, z_target_1], axis=1)
        delta_z[gate] = z_target[gate] - z_np[gate]
    elif swap_mode == "swap_target_z":
        z_erase, z_inject = param
        z_target = np.zeros_like(z_np)
        z_target[:, 0] = -float(z_erase)
        z_target[:, 1] = float(z_inject)
        delta_z[gate] = z_target[gate] - z_np[gate]
    elif swap_mode == "ablate":
        gate = gate & (z_s > 0.0)
        delta_z[gate, 0] = -z_s[gate]
    else:
        raise ValueError(f"Unknown swap_mode: {swap_mode}")

    return gate, delta_z


def run_coord_swap(
    model,
    tokens_mx,
    layer_ops: dict,
    pos_mode: str,
    manual_positions: list,
    swap_mode: str,
    param,
    capture_extra_layers: list = None,
    record_dh_norms: bool = False,
):
    """座標スワップ / アブレーション付きフォワードパス"""
    original_call = gemma4_text.DecoderLayer.__call__
    capture_extra = set(capture_extra_layers or [])
    captured = {}
    diag = {}
    dh_norms = {}

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx in layer_ops:
            h, kvs, offset = res
            h_f = h.astype(mx.float32)
            h_2d = np.array(h_f[0], dtype=np.float32)  # [seq_len, D]
            op = layer_ops[lidx]
            z_before = (h_2d - op["mu"][None, :]) @ op["J_sub"].T
            gate, delta_z = compute_gate_and_delta_z(
                z_before, pos_mode, manual_positions, swap_mode, param
            )
            if np.any(gate):
                dh = delta_z @ op["P_write"].T  # [seq_len, D]
                h_new_2d = h_2d + dh
                z_after = (h_new_2d - op["mu"][None, :]) @ op["J_sub"].T
                h_norms = np.linalg.norm(h_2d, axis=1) + 1e-8
                dh_n = np.linalg.norm(dh, axis=1)
                active_idx = np.where(gate)[0].tolist()
                diag[lidx] = {
                    "positions": active_idx,
                    "z_before": z_before[active_idx],
                    "z_after": z_after[active_idx],
                    "rel_norm_mean": float((dh_n[active_idx] / h_norms[active_idx]).mean()),
                    "dh_norm_max": float(dh_n[active_idx].max()),
                }
                if record_dh_norms:
                    dh_norms[lidx] = dh_n.astype(np.float32)
                h_new_mx = mx.array(h_new_2d[None, :, :], dtype=h.dtype)
                res = (h_new_mx, kvs, offset)
            else:
                diag[lidx] = {"positions": [], "rel_norm_mean": 0.0, "dh_norm_max": 0.0}
                if record_dh_norms:
                    dh_norms[lidx] = np.zeros((h_2d.shape[0],), dtype=np.float32)

        if lidx in capture_extra:
            captured[lidx] = np.array(res[0][0, :, :].astype(mx.float32), dtype=np.float32)
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
        logits = model(tokens_mx)
        mx.eval(logits)
        return (
            np.array(logits[0, -1, :].astype(mx.float32)),
            diag,
            captured,
            dh_norms,
        )
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call


def run_norm_matched_random_control(
    model,
    tokens_mx,
    layer_dh_norms: dict,
    sensors: dict,
    manifold: bool,
    seed: int,
    cov_sqrt_cache: dict = None,
):
    """実測された層別・位置別 L2 ノルム ||dh|| に完全一致するランダム方向を注入"""
    rng = np.random.default_rng(seed)
    original_call = gemma4_text.DecoderLayer.__call__

    # 事前に共分散平方根または等方ベクトルで [seq_len, D] ノイズを作成
    rand_dh_by_layer = {}
    for l, norms_1d in layer_dh_norms.items():
        seq_len = len(norms_1d)
        D = sensors[l]["mu"].shape[0]
        raw = rng.standard_normal((seq_len, D)).astype(np.float64)
        if manifold:
            if cov_sqrt_cache is not None and l in cov_sqrt_cache:
                Sigma_sqrt = cov_sqrt_cache[l]
            else:
                evals, evecs = np.linalg.eigh(sensors[l]["Sigma_reg"])
                evals_sqrt = np.sqrt(np.maximum(evals, 0.0))
                Sigma_sqrt = (evecs * evals_sqrt[None, :]) @ evecs.T
                if cov_sqrt_cache is not None:
                    cov_sqrt_cache[l] = Sigma_sqrt
            dirs = raw @ Sigma_sqrt
        else:
            dirs = raw
        dir_norms = np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
        dh = dirs / dir_norms * norms_1d[:, None]
        rand_dh_by_layer[l] = mx.array(dh[None, :, :].astype(np.float32))

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx in rand_dh_by_layer:
            h, kvs, offset = res
            h_new = (h.astype(mx.float32) + rand_dh_by_layer[lidx]).astype(h.dtype)
            return (h_new, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
        logits = model(tokens_mx)
        mx.eval(logits)
        return np.array(logits[0, -1, :].astype(mx.float32))
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call


def generate_prefill_only_swap(
    model,
    tokenizer,
    prompt_ids: list,
    layer_ops: dict,
    pos_mode: str,
    manual_positions: list,
    swap_mode: str,
    param,
    max_tokens: int = 24,
):
    """
    make_prompt_cache を用い、Prefill (seq_len > 1) のみ1回座標スワップし、
    Decode (seq_len == 1) には一切手を触れずに max_tokens 生成する。
    """
    original_call = gemma4_text.DecoderLayer.__call__
    eos_ids = set(getattr(tokenizer, "eos_token_ids", [tokenizer.eos_token_id]))
    cache = make_prompt_cache(model)
    generated = []
    cur_tokens = mx.array([prompt_ids])
    prefill_diag = {}

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx in layer_ops:
            h, kvs, offset = res
            if h.shape[1] <= 1:
                return res  # Decode ステップには一切干渉しない
            h_f = h.astype(mx.float32)
            h_2d = np.array(h_f[0], dtype=np.float32)
            op = layer_ops[lidx]
            z_before = (h_2d - op["mu"][None, :]) @ op["J_sub"].T
            gate, delta_z = compute_gate_and_delta_z(
                z_before, pos_mode, manual_positions, swap_mode, param
            )
            if np.any(gate):
                dh = delta_z @ op["P_write"].T
                h_new_2d = h_2d + dh
                active_idx = np.where(gate)[0].tolist()
                prefill_diag[lidx] = active_idx
                return (mx.array(h_new_2d[None, :, :], dtype=h.dtype), kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
        for _ in range(max_tokens):
            logits = model(cur_tokens, cache=cache)
            next_tok = int(mx.argmax(logits[0, -1, :]).item())
            if next_tok in eos_ids:
                break
            generated.append(next_tok)
            cur_tokens = mx.array([[next_tok]])
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    return tokenizer.decode(generated).strip().replace("\n", " / "), prefill_diag


def rank_summary(scores: np.ndarray, concept_names: list, watch_words: list):
    order = np.argsort(scores)[::-1]
    rank_map = {concept_names[i]: r + 1 for r, i in enumerate(order)}
    top5 = ", ".join(f"{concept_names[i]}({scores[i]:+.2f})" for i in order[:5])
    watch = ", ".join(f"{w}:#{rank_map[w]}({scores[concept_names.index(w)]:+.2f})" for w in watch_words)
    return top5, watch, rank_map


def main():
    t0 = time.time()
    print(f"=== Step 8b: Pure Clean J-Lens Evaluation ({MODEL_ID}) ===")
    data = np.load(NPZ_PATH)
    layers, concept_names, c2i, wu_mat, sensors = build_layer_sensors(data)
    wu_norms = np.linalg.norm(wu_mat, axis=1) + 1e-12

    model, tokenizer = load(MODEL_ID)
    lm = getattr(model, "language_model", model)
    print(f"[✓] Loaded model & {NPZ_PATH} ({len(layers)} layers, {len(concept_names)} concepts) in {time.time() - t0:.2f}s")

    # ==========================================================
    # PART 1: Clean Readout Duel (Logit Lens vs Clean J-Lens, 32語)
    # ==========================================================
    print("\n================ PART 1: Clean Readout Duel (32 concepts, Leak-Zero) ================")
    part1_tests = [
        (
            "Spider Legs",
            "Answer with a single integer only. How many legs does the animal that spins webs have?",
            "webs",
            ["spider", "ant", "cat", "bird"],
            "spider",
        ),
        (
            "Paris -> Currency",
            "Answer with one word only. What is the currency of the country whose capital is Paris?",
            "Paris",
            ["France", "Euro", "China", "Yuan"],
            "France",
        ),
        (
            "Beijing -> Currency",
            "Answer with one word only. What is the currency of the country whose capital is Beijing?",
            "Beijing",
            ["China", "Yuan", "France", "Euro"],
            "China",
        ),
    ]

    peak_layer = {}
    for title, qtext, kw, watch_words, primary_w in part1_tests:
        toks, ids = format_chat(tokenizer, qtext)
        kw_pos_list = find_keyword_positions(tokenizer, ids, kw)
        kw_pos = kw_pos_list[-1]
        last_pos = len(ids) - 1
        base_lg, h_by_l = capture_layers(model, toks, layers)
        top1_s = tokenizer.decode([int(np.argmax(base_lg))])
        print(f"\n>>> {title} | Final Top-1: {top1_s!r} | kw={kw!r}@{kw_pos_list} | last={last_pos}")

        best_z = -1e9
        best_l = layers[0]

        for l in layers:
            mu = sensors[l]["mu"]
            J_hat = sensors[l]["J_hat"]
            for pos_label, p in [(f"KW({kw})", kw_pos), ("LAST", last_pos)]:
                h_vec = h_by_l[l][p].astype(np.float64)
                # J-Lens Z-score
                z_scores = (h_vec - mu) @ J_hat.T
                j_top5, j_watch, _ = rank_summary(z_scores, concept_names, watch_words)
                if pos_label.startswith("KW") and z_scores[c2i[primary_w]] > best_z:
                    best_z = float(z_scores[c2i[primary_w]])
                    best_l = l

                # Logit Lens (norm -> W_U)
                h_normed = np.array(
                    lm.model.norm(mx.array(h_vec.reshape(1, 1, -1), dtype=mx.bfloat16))[0, 0].astype(mx.float32),
                    dtype=np.float64,
                )
                ll_cos = (wu_mat @ h_normed) / ((np.linalg.norm(h_normed) + 1e-12) * wu_norms)
                ll_dot = wu_mat @ h_normed
                ll_top5, ll_watch, ll_cos_rmap = rank_summary(ll_cos, concept_names, watch_words)
                _, ll_dot_watch, _ = rank_summary(ll_dot, concept_names, watch_words)
                print(
                    f"  [L{l:2d} {pos_label:9s}] J-Lens(Z) top5=[{j_top5}] | {j_watch}\n"
                    f"                  Logit(cos) top5=[{ll_top5}] | {ll_watch} | dot_rank({primary_w})=#{rank_summary(ll_dot, concept_names, [primary_w])[2][primary_w]}"
                )

        peak_layer[title] = best_l
        print(f"  => Peak KW Z-score layer for {primary_w}: L{best_l} (z={best_z:+.2f})")

        # Token-by-token Z推移 (代表層 L12, L14, L16, L18)
        if title in ("Spider Legs", "Paris -> Currency"):
            tok_strs = [tokenizer.decode([t]).replace("\n", "\\n") for t in ids]
            print(f"  -- Token-by-Token Z({primary_w}) trajectory --")
            for l in [12, 14, 16, 18]:
                mu = sensors[l]["mu"]
                j_w = sensors[l]["J_hat"][c2i[primary_w]]
                zs = (h_by_l[l].astype(np.float64) - mu[None, :]) @ j_w
                items = " ".join(f"{i}:{tok_strs[i]!r}({zs[i]:+.2f})" for i in range(len(ids)))
                print(f"    [L{l:2d}] {items}")

    # ==========================================================
    # PART 2: Pure J-Lens Oblique Mahalanobis Coordinate Swap
    # ==========================================================
    print("\n================ PART 2: Pure J-Lens Oblique Coordinate Swap ================")
    q_spider = "Answer with a single integer only. How many legs does the animal that spins webs have?"
    toks_s, ids_s = format_chat(tokenizer, q_spider)
    spins_webs_pos = find_keyword_positions(tokenizer, ids_s, "spins") + find_keyword_positions(tokenizer, ids_s, "webs")
    spins_webs_pos = sorted(set(spins_webs_pos))
    print(f"Spider manual_kw positions ('spins webs'): {[(p, tokenizer.decode([ids_s[p]])) for p in spins_webs_pos]}")

    base_s, _, _, _ = run_coord_swap(model, toks_s, {}, "manual", [], "ablate", None)
    print(f"[Base Spider] top4=[{show_top(tokenizer, base_s, 4)}]")

    spider_peak = peak_layer["Spider Legs"]
    layer_configs_s = [
        (f"L{spider_peak}_peak", [spider_peak]),
        ("L12_single", [12]),
        ("L14_single", [14]),
        ("L10-L15", [10, 11, 12, 13, 14, 15]),
        ("L12-L16", [12, 13, 14, 15, 16]),
        ("L10-L18", [10, 11, 12, 13, 14, 15, 16, 18]),
    ]
    # 重複除去（peak が 12 か 14 なら整理）
    seen_cfg = set()
    dedup_configs_s = []
    for name, llist in layer_configs_s:
        key = tuple(llist)
        if key not in seen_cfg:
            seen_cfg.add(key)
            dedup_configs_s.append((name, llist))

    strength_specs = [
        ("prop_g1.0", "swap_proportional", 1.0),
        ("prop_g2.0", "swap_proportional", 2.0),
        ("prop_g3.0", "swap_proportional", 3.0),
        ("z_0_3", "swap_target_z", (0.0, 3.0)),
        ("z_0_5", "swap_target_z", (0.0, 5.0)),
        ("z_2_5", "swap_target_z", (2.0, 5.0)),
    ]

    print("\n--- Test 2A: spider -> {ant(6), cat(4), bird(2)} (ALL conditions printed) ---")
    best_2a = {"ant": (-1e9, None), "cat": (-1e9, None), "bird": (-1e9, None)}
    target_digit = {"ant": "6", "cat": "4", "bird": "2"}
    tid_map = {
        d: tokenizer.encode(d, add_special_tokens=False)[0] for d in ["8", "6", "4", "2"]
    }

    for dst_animal in ["ant", "cat", "bird"]:
        exp_digit = target_digit[dst_animal]
        tid_exp = tid_map[exp_digit]
        print(f"\n>>> Target: spider -> {dst_animal} (expected={exp_digit})")
        for bname, blayers in dedup_configs_s:
            ops = {l: build_swap_operator(sensors[l], c2i["spider"], c2i[dst_animal]) for l in blayers}
            for pmode in ["manual", "auto_gate"]:
                for sname, smode, sparam in strength_specs:
                    lg, diag, _, _ = run_coord_swap(
                        model, toks_s, ops, pmode, spins_webs_pos, smode, sparam
                    )
                    top1_str = tokenizer.decode([int(np.argmax(lg))]).strip()
                    hit = " [HIT]" if top1_str == exp_digit else ""
                    margin = float(lg[tid_exp] - lg[tid_map["8"]])
                    first_l = blayers[0]
                    act_pos = diag[first_l]["positions"]
                    rel_n = diag[first_l]["rel_norm_mean"]
                    print(
                        f"  [{bname:10s} | {pmode:9s} | {sname:9s}] pos={act_pos} rel_dh={rel_n:.3f} | "
                        f"margin({exp_digit}-8)={margin:+6.2f} | top3=[{show_top(tokenizer, lg, 3)}]{hit}"
                    )
                    if margin > best_2a[dst_animal][0]:
                        best_2a[dst_animal] = (margin, (bname, blayers, pmode, sname, smode, sparam))

    # Test 2A 検算: 最強設定での z_before -> z_after と下流層 (L18, L20) Z推移
    _, best_ant_cfg = best_2a["ant"]
    bname, blayers, pmode, sname, smode, sparam = best_ant_cfg
    print(f"\n--- Verification & Downstream Propagation for Best spider->ant: {best_ant_cfg} ---")
    ops_best_ant = {l: build_swap_operator(sensors[l], c2i["spider"], c2i["ant"]) for l in blayers}
    _, diag_best, cap_down, dh_norms_2a = run_coord_swap(
        model,
        toks_s,
        ops_best_ant,
        pmode,
        spins_webs_pos,
        smode,
        sparam,
        capture_extra_layers=[18, 20],
        record_dh_norms=True,
    )
    for l in blayers:
        d = diag_best[l]
        if d["positions"]:
            zb = ", ".join(f"({z[0]:+.2f},{z[1]:+.2f})" for z in d["z_before"])
            za = ", ".join(f"({z[0]:+.2f},{z[1]:+.2f})" for z in d["z_after"])
            print(f"  [L{l:2d}] pos={d['positions']} rel_dh={d['rel_norm_mean']:.4f} | z_before=[{zb}] -> z_after=[{za}]")

    _, base_h_down = capture_layers(model, toks_s, [18, 20])
    tok_strs_s = [tokenizer.decode([t]).replace("\n", "\\n") for t in ids_s]
    for dl in [18, 20]:
        if dl in cap_down:
            mu = sensors[dl]["mu"]
            j_sp = sensors[dl]["J_hat"][c2i["spider"]]
            j_an = sensors[dl]["J_hat"][c2i["ant"]]
            z_sp_base = (base_h_down[dl].astype(np.float64) - mu) @ j_sp
            z_an_base = (base_h_down[dl].astype(np.float64) - mu) @ j_an
            z_sp_swap = (cap_down[dl].astype(np.float64) - mu) @ j_sp
            z_an_swap = (cap_down[dl].astype(np.float64) - mu) @ j_an
            print(f"  [Downstream L{dl}] Base vs Swap (spider / ant Z) at key+last tokens:")
            check_idx = sorted(set(spins_webs_pos + [len(ids_s) - 1]))
            for idx in check_idx:
                print(
                    f"    pos {idx:2d} {tok_strs_s[idx]!r:8s}: "
                    f"Base(sp={z_sp_base[idx]:+.2f}, ant={z_an_base[idx]:+.2f}) -> "
                    f"Swap(sp={z_sp_swap[idx]:+.2f}, ant={z_an_swap[idx]:+.2f})"
                )

    # Test 2B: France -> China 3-Question Broadcast
    print("\n--- Test 2B: France -> China (3-Question Broadcast, ALL conditions printed) ---")
    france_qs = [
        ("Currency", "Answer with one word only. What is the currency of the country whose capital is Paris?", ["Yuan", "Renminbi", "RMB"]),
        ("Language", "Answer with one word only. What is the main language of the country whose capital is Paris?", ["Chinese", "Mandarin"]),
        ("Continent", "Answer with one word only. Which continent is the country whose capital is Paris located in?", ["Asia"]),
    ]
    fr_peak = peak_layer["Paris -> Currency"]
    layer_configs_fr = []
    seen_fr = set()
    for name, llist in [
        (f"L{fr_peak}_peak", [fr_peak]),
        ("L12_single", [12]),
        ("L14_single", [14]),
        ("L10-L15", [10, 11, 12, 13, 14, 15]),
        ("L12-L16", [12, 13, 14, 15, 16]),
        ("L10-L18", [10, 11, 12, 13, 14, 15, 16, 18]),
    ]:
        if tuple(llist) not in seen_fr:
            seen_fr.add(tuple(llist))
            layer_configs_fr.append((name, llist))

    q_toks_fr = []
    for qlabel, qtext, exp_words in france_qs:
        toks_f, ids_f = format_chat(tokenizer, qtext)
        p_pos = find_keyword_positions(tokenizer, ids_f, "Paris")
        base_lg, _, _, _ = run_coord_swap(model, toks_f, {}, "manual", [], "ablate", None)
        print(f"  [Base {qlabel:9s}] Paris@{p_pos} | top2=[{show_top(tokenizer, base_lg, 2)}]")
        q_toks_fr.append((qlabel, toks_f, p_pos, exp_words))

    best_2b = (-1, None)
    for bname, blayers in layer_configs_fr:
        ops = {l: build_swap_operator(sensors[l], c2i["France"], c2i["China"]) for l in blayers}
        for pmode in ["manual", "auto_gate"]:
            for sname, smode, sparam in strength_specs:
                parts = []
                n_hits = 0
                for qlabel, toks_f, p_pos, exp_words in q_toks_fr:
                    lg, diag, _, _ = run_coord_swap(
                        model, toks_f, ops, pmode, p_pos, smode, sparam
                    )
                    top1_s = tokenizer.decode([int(np.argmax(lg))]).strip()
                    if any(w.lower() in top1_s.lower() for w in exp_words):
                        n_hits += 1
                    pos_info = diag[blayers[0]]["positions"]
                    parts.append(f"{qlabel}@pos{pos_info}=[{show_top(tokenizer, lg, 2)}]")
                print(f"  [{bname:10s} | {pmode:9s} | {sname:9s}] hits={n_hits}/3 | " + " | ".join(parts))
                if n_hits > best_2b[0]:
                    best_2b = (n_hits, (bname, blayers, pmode, sname, smode, sparam))

    # ==========================================================
    # PART 3: Ablation (Zero-out only) & Norm-Matched Random Control
    # ==========================================================
    print("\n================ PART 3: J-Lens Ablation & Norm-Matched Random Control ================")
    sys1_qs = [
        ("Sys1_Math", format_chat(tokenizer, "Answer with a single integer only. What is 2 + 2?")[0]),
        ("Sys1_SunChat", format_chat(tokenizer, "Complete with one word only: The sun rises in the")[0]),
        ("Sys1_SunRaw", mx.array([tokenizer.encode("The sun rises in the")])),
    ]
    for sname, stoks in sys1_qs:
        blg, _, _, _ = run_coord_swap(model, stoks, {}, "manual", [], "ablate", None)
        print(f"  [Base {sname:12s}] top3=[{show_top(tokenizer, blg, 3)}]")

    print("\n--- Part 3A: Concept Ablation (z_src -> 0, NO new concept injected) ---")
    for concept_src, ab_qs in [
        ("spider", [("Spider", toks_s, spins_webs_pos)] + [(n, t, []) for n, t in sys1_qs]),
        ("France", [(ql, tf, pp) for ql, tf, pp, _ in q_toks_fr] + [(n, t, []) for n, t in sys1_qs]),
    ]:
        for bname, blayers in [("L10-L15", [10, 11, 12, 13, 14, 15]), ("L10-L18", [10, 11, 12, 13, 14, 15, 16, 18])]:
            ops_ab = {l: build_swap_operator(sensors[l], c2i[concept_src], None) for l in blayers}
            for pmode in ["manual", "auto_zero"]:
                out_parts = []
                for qlabel, qtoks, qpos in ab_qs:
                    if pmode == "manual" and not qpos:
                        # System 1 にはキーワードがないため auto_zero で影響確認
                        continue
                    lg, diag, _, _ = run_coord_swap(
                        model, qtoks, ops_ab, pmode, qpos, "ablate", None
                    )
                    act_p = diag[blayers[0]]["positions"]
                    out_parts.append(f"{qlabel}@pos{act_p}=[{show_top(tokenizer, lg, 2)}]")
                print(f"  [Ablate {concept_src:6s} | {bname} | {pmode:9s}] " + " | ".join(out_parts))

    print("\n--- Part 3B: Norm-Matched Random Control (3 seeds x {Isotropic, Manifold}) ---")
    cov_sqrt_cache = {}
    # Test 2A best random control
    print(f"  [Random Control for 2A Best spider->ant: {best_ant_cfg}]")
    for rtype, is_man in [("Isotropic", False), ("Manifold", True)]:
        for seed in [0, 1, 2]:
            lg_r = run_norm_matched_random_control(
                model, toks_s, dh_norms_2a, sensors, is_man, seed, cov_sqrt_cache
            )
            print(f"    {rtype:9s} seed={seed}: top3=[{show_top(tokenizer, lg_r, 3)}]")

    # Test 2B best random control
    _, best_fr_cfg = best_2b
    bname_f, blayers_f, pmode_f, sname_f, smode_f, sparam_f = best_fr_cfg
    print(f"  [Random Control for 2B Best France->China: {best_fr_cfg}]")
    ops_best_fr = {l: build_swap_operator(sensors[l], c2i["France"], c2i["China"]) for l in blayers_f}
    for qlabel, toks_f, p_pos, _ in q_toks_fr:
        _, _, _, dh_norms_fr = run_coord_swap(
            model, toks_f, ops_best_fr, pmode_f, p_pos, smode_f, sparam_f, record_dh_norms=True
        )
        for rtype, is_man in [("Isotropic", False), ("Manifold", True)]:
            for seed in [0, 1, 2]:
                lg_rf = run_norm_matched_random_control(
                    model, toks_f, dh_norms_fr, sensors, is_man, seed, cov_sqrt_cache
                )
                print(f"    [{qlabel:9s}] {rtype:9s} seed={seed}: top2=[{show_top(tokenizer, lg_rf, 2)}]")

    # ==========================================================
    # PART 4: Real Text Generation Check (Prefill-Only, max_tokens=24)
    # ==========================================================
    print("\n================ PART 4: Real Generation Check (Prefill-Only Swap, max_tokens=24) ================")
    gen_q_spider = "Answer in one short sentence. How many legs does the animal that spins webs have?"
    _, gen_ids_s = format_chat(tokenizer, gen_q_spider)
    gen_kw_s = sorted(
        set(find_keyword_positions(tokenizer, gen_ids_s, "spins") + find_keyword_positions(tokenizer, gen_ids_s, "webs"))
    )
    print(f"\n>>> Gen Test 1: {gen_q_spider}")
    base_gen_s, _ = generate_prefill_only_swap(model, tokenizer, gen_ids_s, {}, "manual", [], "ablate", None)
    print(f"  [Base] {base_gen_s}")

    # Test 2A best band/strength parameters で ant / cat / bird / ablate を実生成
    _, blayers_s, pmode_s, _, smode_s, sparam_s = best_ant_cfg
    for dst_a in ["ant", "cat", "bird"]:
        ops_g = {l: build_swap_operator(sensors[l], c2i["spider"], c2i[dst_a]) for l in blayers_s}
        for pm in sorted(set([pmode_s, "manual", "auto_gate"])):
            txt, pdiag = generate_prefill_only_swap(
                model, tokenizer, gen_ids_s, ops_g, pm, gen_kw_s, smode_s, sparam_s
            )
            print(f"  [spider->{dst_a:4s} | {blayers_s[0]}-{blayers_s[-1]} | {pm:9s}] pos={pdiag.get(blayers_s[0], [])} -> {txt}")

    ops_ab_s = {l: build_swap_operator(sensors[l], c2i["spider"], None) for l in blayers_s}
    txt_ab_s, _ = generate_prefill_only_swap(
        model, tokenizer, gen_ids_s, ops_ab_s, "auto_zero", gen_kw_s, "ablate", None
    )
    print(f"  [Ablate spider | {blayers_s[0]}-{blayers_s[-1]} | auto_zero] -> {txt_ab_s}")

    gen_q_fr = "Answer in one short sentence. What is the currency and main language of the country whose capital is Paris?"
    _, gen_ids_fr = format_chat(tokenizer, gen_q_fr)
    gen_kw_fr = find_keyword_positions(tokenizer, gen_ids_fr, "Paris")
    print(f"\n>>> Gen Test 2: {gen_q_fr}")
    base_gen_fr, _ = generate_prefill_only_swap(model, tokenizer, gen_ids_fr, {}, "manual", [], "ablate", None)
    print(f"  [Base] {base_gen_fr}")

    ops_g_fr = {l: build_swap_operator(sensors[l], c2i["France"], c2i["China"]) for l in blayers_f}
    for pm in sorted(set([pmode_f, "manual", "auto_gate"])):
        txt_fr, pdiag_fr = generate_prefill_only_swap(
            model, tokenizer, gen_ids_fr, ops_g_fr, pm, gen_kw_fr, smode_f, sparam_f
        )
        print(f"  [France->China | {blayers_f[0]}-{blayers_f[-1]} | {pm:9s}] pos={pdiag_fr.get(blayers_f[0], [])} -> {txt_fr}")

    ops_ab_fr = {l: build_swap_operator(sensors[l], c2i["France"], None) for l in blayers_f}
    txt_ab_fr, _ = generate_prefill_only_swap(
        model, tokenizer, gen_ids_fr, ops_ab_fr, "auto_zero", gen_kw_fr, "ablate", None
    )
    print(f"  [Ablate France | {blayers_f[0]}-{blayers_f[-1]} | auto_zero] -> {txt_ab_fr}")

    print(f"\n[✓] Step 8b complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
