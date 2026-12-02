#!/usr/bin/env python3
"""
step3b_readout_and_swap.py
step3a_fit_jlens.py でフィットした本家仕様の J-lens 行列 (jlens_gemma4_26b.npz) を使い、
1. Step 1 (無言の思考読み出し: Full-Vocab J-Lens Readout):
   - "How many legs does the animal that spins webs have?" の中間層で
     unembed(J_l @ h_l) が全26万語彙から 'spider' を光らせるか観測 (素の Logit Lens と比較)。
   - "What is the currency of the country whose capital is Paris?" で 'France' / 'Euro' が光るか観測。
2. Step 2 (J空間座標スワップ: Coordinate Swap):
   - 本家の J_l^T @ W_U[token]（およびデータ多様体射影版 Sigma_l @ J_l^T @ W_U[token]）で
     spider -> ant の置換スワップを行い、8 -> 6 のクリーンな1位反転を検証！
   - France -> China スワップで Euro -> Yuan / Paris -> Beijing 等のブロードキャストも検証！
"""
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
JLENS_PATH = "jlens_gemma4_26b.npz"


def unembed_vec(model, h_vec_np: np.ndarray) -> np.ndarray:
    """単一ベクトル [D] を最終 unembed に通して全語彙ロジット [V] を返す"""
    lm = getattr(model, "language_model", model)
    h_mx = mx.array(h_vec_np.reshape(1, 1, -1), dtype=mx.bfloat16)
    if getattr(lm, "tie_word_embeddings", True):
        logits = lm.model.embed_tokens.as_linear(h_mx)
    else:
        logits = lm.lm_head(h_mx)
    mx.eval(logits)
    return np.array(logits[0, 0, :].astype(mx.float32))


def get_unembed_row(model, token_id: int) -> np.ndarray:
    """W_U[token_id] の方向ベクトル [D] を1回だけ取得 (dequantize 対応)"""
    lm = getattr(model, "language_model", model)
    tid_mx = mx.array([token_id], dtype=mx.int32)
    if getattr(lm, "tie_word_embeddings", True):
        w = lm.model.embed_tokens(tid_mx)[0].astype(mx.float32)
    else:
        w = lm.lm_head.weight[token_id].astype(mx.float32)
    mx.eval(w)
    return np.array(w, dtype=np.float32)


def get_token_id(tokenizer, candidates):
    for c in candidates:
        ids = tokenizer.encode(c, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0], c
    ids = tokenizer.encode(candidates[0], add_special_tokens=False)
    return ids[0], candidates[0]


def format_chat(tokenizer, user_text: str):
    msgs = [{"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return mx.array([tokenizer.encode(prompt)])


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


def forward_with_coord_swap(
    model,
    tokens_mx,
    target_layer: int,
    dir_remove: np.ndarray,
    dir_add: np.ndarray,
    alpha: float,
    mode: str = "all",
    coord_mode: str = "diff",
):
    """
    coord_mode='diff': h <- h + alpha * (dir_add - dir_remove)
    coord_mode='erase_and_add': h から dir_remove 成分を引き算してから dir_add を加算
    """
    original_call = gemma4_text.DecoderLayer.__call__
    d_rem = mx.array(dir_remove / (np.linalg.norm(dir_remove) + 1e-8), dtype=mx.float32)
    d_add = mx.array(dir_add / (np.linalg.norm(dir_add) + 1e-8), dtype=mx.float32)
    d_diff = d_add - d_rem
    d_diff = d_diff / (mx.sqrt(mx.sum(d_diff * d_diff)) + 1e-8)

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        if getattr(self, "layer_idx", None) == target_layer and alpha != 0.0:
            h, kvs, offset = res
            h_f = h.astype(mx.float32)
            seq_len = h_f.shape[1]
            if mode == "last":
                idx = mx.arange(seq_len) == (seq_len - 1)
                mask = idx.reshape(1, seq_len, 1).astype(mx.float32)
            else:
                mask = mx.ones((1, seq_len, 1), dtype=mx.float32)

            if coord_mode == "erase_and_add":
                # 現在の dir_remove 座標を測って引き算し、代わりに dir_add を入れる
                proj = mx.sum(h_f * d_rem.reshape(1, 1, -1), axis=-1, keepdims=True)
                delta = -proj * d_rem.reshape(1, 1, -1) + float(alpha) * d_add.reshape(1, 1, -1)
            else:
                delta = float(alpha) * d_diff.reshape(1, 1, -1)

            h = (h_f + mask * delta).astype(h.dtype)
            return (h, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
        logits = model(tokens_mx)
        mx.eval(logits)
        return np.array(logits[0, -1, :].astype(mx.float32))
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call


def show_top_tokens(tokenizer, logits: np.ndarray, k: int = 12) -> str:
    top_ids = np.argsort(logits)[-k:][::-1]
    return ", ".join(f"{tokenizer.decode([int(i)])!r}({logits[int(i)]:.1f})" for i in top_ids)


def main():
    t0 = time.time()
    data = np.load(JLENS_PATH)
    layers = [int(x) for x in data["layers"]]
    print(f"=== Step 3b: J-Lens Readout & Swap (layers={layers}, rank={int(data['rank_k'])}) ===")

    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Loaded in {time.time() - t0:.2f}s")

    # ==========================================================
    # PART 1: Step 1 - Full-Vocab Silent Thought Readout (26万語彙)
    # ==========================================================
    readout_tests = [
        (
            "Spider Legs (Raw completion)",
            mx.array([tokenizer.encode("Fact: The number of legs on the animal that spins webs is")]),
            [" spider", "spider", " web", " 8", "8"],
        ),
        (
            "Spider Legs (Chat QA)",
            format_chat(tokenizer, "Answer with a single integer only. How many legs does the animal that spins webs have?"),
            [" spider", "spider", "8", "6"],
        ),
        (
            "Paris -> Country -> Currency",
            format_chat(tokenizer, "Answer with a single word only. What is the currency of the country whose capital is Paris?"),
            [" France", "France", " French", " Euro", "Euro"],
        ),
    ]

    print("\n================ PART 1: Full-Vocab J-Lens Readout ================")
    for title, toks, watch_words in readout_tests:
        base_logits, h_by_layer = capture_layers(model, toks, layers)
        top1 = tokenizer.decode([int(np.argmax(base_logits))])
        print(f"\n>>> Test: {title} | Final Top-1: {top1!r}")
        for l in layers:
            J_l = data[f"J_L{l}"]  # [D, D]
            h_last = h_by_layer[l][-1]  # 最終トークン位置の残差

            # 1) 素の Logit Lens (norm → unembed)
            lm = getattr(model, "language_model", model)
            h_normed = np.array(
                lm.model.norm(mx.array(h_last.reshape(1, 1, -1), dtype=mx.bfloat16))[0, 0].astype(mx.float32)
            )
            logit_lens = unembed_vec(model, h_normed)

            # 2) J-Lens: unembed(J_l @ h_l)
            jh = J_l @ h_last
            jlens_logits = unembed_vec(model, jh)

            # 監視単語の順位も出す
            ranks = []
            order = np.argsort(jlens_logits)[::-1]
            rank_map = {int(tid): r + 1 for r, tid in enumerate(order)}
            for w in watch_words:
                tid, _ = get_token_id(tokenizer, [w])
                ranks.append(f"{w.strip()}:#{rank_map.get(tid, -1)}")

            print(f"  [L{l} LogitLens] Top-8 : {show_top_tokens(tokenizer, logit_lens, 8)}")
            print(f"  [L{l} J-Lens   ] Top-10: {show_top_tokens(tokenizer, jlens_logits, 10)}")
            print(f"  [L{l} J-Lens   ] Watch ranks: {', '.join(ranks)}")

    # ==========================================================
    # PART 2: Step 2 - J-Lens Causal Swap (spider -> ant: 8 -> 6)
    # ==========================================================
    print("\n================ PART 2: J-Lens Causal Swap (spider -> ant) ================")
    tid_8, _ = get_token_id(tokenizer, ["8", " 8"])
    tid_6, _ = get_token_id(tokenizer, ["6", " 6"])
    tid_spider, _ = get_token_id(tokenizer, [" spider", "spider"])
    tid_ant, _ = get_token_id(tokenizer, [" ant", "ant"])

    w_spider = get_unembed_row(model, tid_spider)
    w_ant = get_unembed_row(model, tid_ant)

    spider_toks = format_chat(
        tokenizer,
        "Answer with a single integer only. How many legs does the animal that spins webs have?",
    )

    for l in layers:
        J_l = data[f"J_L{l}"]
        Vt_l = data[f"cov_Vt_L{l}"]
        var_l = data[f"cov_var_L{l}"]

        # 本家 J-lens 方向: d = J_l^T @ W_U[token]
        raw_spider = J_l.T @ w_spider
        raw_ant = J_l.T @ w_ant

        # 多様体射影版: Sigma_l @ (J_l^T @ W_U[token])
        man_spider = Vt_l.T @ (var_l * (Vt_l @ raw_spider))
        man_ant = Vt_l.T @ (var_l * (Vt_l @ raw_ant))

        print(f"\n--- Layer {l} ---")
        for variant, (d_s, d_a) in [("Raw J^T W_U", (raw_spider, raw_ant)), ("Manifold Sigma J^T W_U", (man_spider, man_ant))]:
            print(f"  [{variant}]")
            for alpha in [10.0, 25.0, 50.0, 80.0, 120.0]:
                lg = forward_with_coord_swap(
                    model, spider_toks, l, d_s, d_a, alpha=alpha, mode="all", coord_mode="diff"
                )
                top3 = show_top_tokens(tokenizer, lg, 3)
                print(
                    f"    alpha={alpha:5.1f} | logit(8)={lg[tid_8]:6.2f}, logit(6)={lg[tid_6]:6.2f} "
                    f"(6-8={lg[tid_6]-lg[tid_8]:+6.2f}) | top3=[{top3}]"
                )

    # ==========================================================
    # PART 3: Step 2b - Multi-Broadcast Swap (France -> China)
    # ==========================================================
    print("\n================ PART 3: J-Lens Broadcast Swap (France -> China) ================")
    tid_france, _ = get_token_id(tokenizer, [" France", "France"])
    tid_china, _ = get_token_id(tokenizer, [" China", "China"])
    w_france = get_unembed_row(model, tid_france)
    w_china = get_unembed_row(model, tid_china)

    france_prompts = [
        ("Currency (Paris)", "Answer with one word only. What is the currency of the country whose capital is Paris?"),
        ("Language (Paris)", "Answer with one word only. What is the main language of the country whose capital is Paris?"),
        ("Continent (Paris)", "Answer with one word only. Which continent is the country whose capital is Paris located in?"),
    ]
    for l in [16, 20]:
        J_l = data[f"J_L{l}"]
        Vt_l = data[f"cov_Vt_L{l}"]
        var_l = data[f"cov_var_L{l}"]
        man_fr = Vt_l.T @ (var_l * (Vt_l @ (J_l.T @ w_france)))
        man_cn = Vt_l.T @ (var_l * (Vt_l @ (J_l.T @ w_china)))
        print(f"\n--- Layer {l} (Manifold Sigma J^T W_U: France -> China) ---")
        for name, q in france_prompts:
            toks = format_chat(tokenizer, q)
            base_lg = forward_with_coord_swap(model, toks, l, man_fr, man_cn, alpha=0.0)
            sw_lg50 = forward_with_coord_swap(model, toks, l, man_fr, man_cn, alpha=50.0, mode="all")
            sw_lg80 = forward_with_coord_swap(model, toks, l, man_fr, man_cn, alpha=80.0, mode="all")
            print(f"  [{name}] Base   : {show_top_tokens(tokenizer, base_lg, 3)}")
            print(f"  [{name}] alpha50: {show_top_tokens(tokenizer, sw_lg50, 3)}")
            print(f"  [{name}] alpha80: {show_top_tokens(tokenizer, sw_lg80, 3)}")


if __name__ == "__main__":
    main()
