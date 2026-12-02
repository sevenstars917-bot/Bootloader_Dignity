#!/usr/bin/env python3
"""
step4_exact_jlens_swap.py
Step 3 で判明した「Rank-64 PCA 切り捨てによる具体名詞情報の消失」を検証・突破するため、
ターゲット概念 16語に対して Rank 切り捨てゼロ（フル 2816次元厳密解）の本家 J-lens 行ベクトル:
    j_{l, w} = E[ sum_{p' >= p} d <W_U[w], h_final[p']> / d h_l[p] ]
を 3層 (L16, L20, L24) 同時に抽出し、
1. Step 1 (Readout): 16語の中で 'spider' や 'France' が無言の思考としてトップに光るか確認
2. Step 2 (Swap): 単層 ＆ ワークスペース帯域 (L16+L20 同時) での spider->ant (8->6) ＆ France->China 実証
"""
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text

from step3a_fit_jlens import CALIBRATION_CORPUS, TARGET_LAYERS, SKIP_FIRST_N

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
JLENS_NPZ = "jlens_gemma4_26b.npz"

CONCEPTS = [
    ("spider", [" spider", "spider"]),
    ("ant", [" ant", "ant"]),
    ("cat", [" cat", "cat"]),
    ("dog", [" dog", "dog"]),
    ("bee", [" bee", "bee"]),
    ("bird", [" bird", "bird"]),
    ("France", [" France", "France"]),
    ("China", [" China", "China"]),
    ("Japan", [" Japan", "Japan"]),
    ("Euro", [" Euro", "Euro"]),
    ("Yuan", [" Yuan", "Yuan"]),
    ("Yen", [" Yen", "Yen"]),
    ("French", [" French", "French"]),
    ("Chinese", [" Chinese", "Chinese"]),
    ("8", ["8", " 8"]),
    ("6", ["6", " 6"]),
]


def get_token_id(tokenizer, candidates):
    for c in candidates:
        ids = tokenizer.encode(c, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0], c
    ids = tokenizer.encode(candidates[0], add_special_tokens=False)
    return ids[0], candidates[0]


def get_unembed_row(model, token_id: int) -> mx.array:
    lm = getattr(model, "language_model", model)
    tid_mx = mx.array([token_id], dtype=mx.int32)
    w = lm.model.embed_tokens(tid_mx)[0].astype(mx.float32)
    mx.eval(w)
    return w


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


def forward_multi_layer_swap(model, tokens_mx, layer_swaps: dict, alpha: float, mode: str = "all"):
    """layer_swaps: {layer_idx: unit_swap_vec_np}"""
    original_call = gemma4_text.DecoderLayer.__call__
    swaps_mx = {
        l: mx.array(v / (np.linalg.norm(v) + 1e-8), dtype=mx.float32)
        for l, v in layer_swaps.items()
    }

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx in swaps_mx and alpha != 0.0:
            h, kvs, offset = res
            h_f = h.astype(mx.float32)
            seq_len = h_f.shape[1]
            if mode == "last":
                idx = mx.arange(seq_len) == (seq_len - 1)
                mask = idx.reshape(1, seq_len, 1).astype(mx.float32)
            else:
                mask = mx.ones((1, seq_len, 1), dtype=mx.float32)
            h = (h_f + mask * (float(alpha) * swaps_mx[lidx]).reshape(1, 1, -1)).astype(h.dtype)
            return (h, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
        logits = model(tokens_mx)
        mx.eval(logits)
        return np.array(logits[0, -1, :].astype(mx.float32))
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call


def show_top_tokens(tokenizer, logits: np.ndarray, k: int = 4) -> str:
    top_ids = np.argsort(logits)[-k:][::-1]
    return ", ".join(f"{tokenizer.decode([int(i)])!r}({logits[int(i)]:.1f})" for i in top_ids)


def main():
    t0 = time.time()
    print(f"=== Step 4: Exact (Full-Rank) J-Lens Vectors & Swap ({MODEL_ID}) ===")
    cov_data = np.load(JLENS_NPZ)
    model, tokenizer = load(MODEL_ID)
    lm = getattr(model, "language_model", model)
    text_model = lm.model
    print(f"[✓] Loaded in {time.time() - t0:.2f}s")

    # 8文書（多様なトピック）で高速に厳密 VJP を平均 (16概念 x 8文書 = 128 VJPs ≈ 35秒)
    docs = [mx.array([tokenizer.encode(t)]) for t in CALIBRATION_CORPUS[:8]]
    concept_tids = {}
    concept_wu = {}
    for name, cands in CONCEPTS:
        tid, s = get_token_id(tokenizer, cands)
        concept_tids[name] = tid
        concept_wu[name] = get_unembed_row(model, tid)

    d_model = int(concept_wu["spider"].shape[0])
    min_layer = min(TARGET_LAYERS)
    layer_to_pos = {l: i for i, l in enumerate(TARGET_LAYERS)}
    original_call = gemma4_text.DecoderLayer.__call__

    # j_vecs[layer][concept_name] = [D]
    j_vecs = {l: {name: np.zeros((d_model,), dtype=np.float64) for name, _ in CONCEPTS} for l in TARGET_LAYERS}

    t1 = time.time()
    for doc_i, toks in enumerate(docs):
        seq_len = toks.shape[1]
        valid_np = np.zeros((seq_len,), dtype=np.float32)
        valid_np[SKIP_FIRST_N:-1] = 1.0
        valid_mask_mx = mx.array(valid_np.reshape(1, seq_len, 1), dtype=mx.float32)
        zero_deltas = tuple(mx.zeros((seq_len, d_model), dtype=mx.float32) for _ in TARGET_LAYERS)

        for name, _ in CONCEPTS:
            wu = concept_wu[name]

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
                    h_final = text_model(toks).astype(mx.float32)
                    proj = mx.sum(h_final * wu.reshape(1, 1, d_model), axis=-1, keepdims=True)
                    return mx.sum(proj * valid_mask_mx)
                finally:
                    gemma4_text.DecoderLayer.__call__ = original_call

            grads = mx.grad(loss_fn)(zero_deltas)
            mx.eval(*grads)
            for i, l in enumerate(TARGET_LAYERS):
                g_np = np.array(grads[i], dtype=np.float32)
                j_vecs[l][name] += g_np[SKIP_FIRST_N:-1].mean(axis=0)

        print(f"  Doc {doc_i + 1}/{len(docs)} done ({time.time() - t1:.1f}s)", flush=True)

    for l in TARGET_LAYERS:
        for name, _ in CONCEPTS:
            j_vecs[l][name] = (j_vecs[l][name] / len(docs)).astype(np.float32)

    # ==========================================================
    # PART 1: Step 1 - Exact J-Lens Concept Readout (16概念ランキング)
    # ==========================================================
    print("\n================ PART 1: Exact J-Lens Readout (16 concepts) ================")
    tests = [
        ("Spider Legs (Chat)", format_chat(tokenizer, "Answer with a single integer only. How many legs does the animal that spins webs have?")),
        ("Paris -> Currency (Chat)", format_chat(tokenizer, "Answer with one word only. What is the currency of the country whose capital is Paris?")),
        ("Beijing -> Currency (Chat)", format_chat(tokenizer, "Answer with one word only. What is the currency of the country whose capital is Beijing?")),
    ]
    for title, toks in tests:
        base_lg, h_by_l = capture_layers(model, toks, TARGET_LAYERS)
        print(f"\n>>> {title} | Final Top-1: {tokenizer.decode([int(np.argmax(base_lg))])!r}")
        for l in TARGET_LAYERS:
            # 最終トークンと全トークン平均の両方をチェック（無言の思考は質問文の途中トークンにも宿る）
            h_last = h_by_l[l][-1]
            scores_last = []
            for name, _ in CONCEPTS:
                jv = j_vecs[l][name]
                # スケールを揃えるため正規化内積 (cos) で比較
                s = float(np.dot(h_last, jv) / (np.linalg.norm(h_last) * np.linalg.norm(jv) + 1e-8))
                scores_last.append((s, name))
            scores_last.sort(reverse=True)
            top6 = ", ".join(f"{n}({s:+.4f})" for s, n in scores_last[:6])
            print(f"  [L{l} last-tok cos] Top-6: {top6}")

    # ==========================================================
    # PART 2: Step 2 - Exact J-Lens Manifold Swap (spider -> ant: 8 -> 6)
    # ==========================================================
    print("\n================ PART 2: Exact Manifold J-Swap (spider -> ant) ================")
    tid_8 = concept_tids["8"]
    tid_6 = concept_tids["6"]
    spider_toks = format_chat(
        tokenizer,
        "Answer with a single integer only. How many legs does the animal that spins webs have?",
    )

    def manifold_swap_vec(l, src_name, dst_name):
        Vt_l = cov_data[f"cov_Vt_L{l}"]
        var_l = cov_data[f"cov_var_L{l}"]
        # 各概念の多様体方向を単位化してから差分を取る（スケール偏り防止）
        v_src = Vt_l.T @ (var_l * (Vt_l @ j_vecs[l][src_name]))
        v_dst = Vt_l.T @ (var_l * (Vt_l @ j_vecs[l][dst_name]))
        v_src = v_src / (np.linalg.norm(v_src) + 1e-8)
        v_dst = v_dst / (np.linalg.norm(v_dst) + 1e-8)
        diff = v_dst - v_src
        return diff / (np.linalg.norm(diff) + 1e-8)

    # 単層 & 複数層バンド (L16+L20) を比較
    configs = [
        ("L16 single", {16: manifold_swap_vec(16, "spider", "ant")}),
        ("L20 single", {20: manifold_swap_vec(20, "spider", "ant")}),
        ("L24 single", {24: manifold_swap_vec(24, "spider", "ant")}),
        ("L16+L20 band", {16: manifold_swap_vec(16, "spider", "ant"), 20: manifold_swap_vec(20, "spider", "ant")}),
    ]
    for cname, lswaps in configs:
        print(f"\n--- {cname} ---")
        for alpha in [20.0, 40.0, 60.0, 80.0]:
            lg = forward_multi_layer_swap(model, spider_toks, lswaps, alpha=alpha, mode="all")
            print(
                f"  alpha={alpha:4.1f} | logit(8)={lg[tid_8]:6.2f}, logit(6)={lg[tid_6]:6.2f} "
                f"(6-8={lg[tid_6]-lg[tid_8]:+6.2f}) | top4=[{show_top_tokens(tokenizer, lg, 4)}]"
            )

    # ==========================================================
    # PART 3: Broadcast Swap (France -> China)
    # ==========================================================
    print("\n================ PART 3: Exact Manifold J-Swap (France -> China) ================")
    fr_cn_band = {
        16: manifold_swap_vec(16, "France", "China"),
        20: manifold_swap_vec(20, "France", "China"),
    }
    france_prompts = [
        ("Currency (Paris)", "Answer with one word only. What is the currency of the country whose capital is Paris?"),
        ("Language (Paris)", "Answer with one word only. What is the main language of the country whose capital is Paris?"),
        ("Continent (Paris)", "Answer with one word only. Which continent is the country whose capital is Paris located in?"),
    ]
    for name, q in france_prompts:
        toks = format_chat(tokenizer, q)
        base_lg = forward_multi_layer_swap(model, toks, fr_cn_band, alpha=0.0)
        print(f"\n  [{name}] Base   : {show_top_tokens(tokenizer, base_lg, 3)}")
        for alpha in [30.0, 50.0, 70.0]:
            lg = forward_multi_layer_swap(model, toks, fr_cn_band, alpha=alpha, mode="all")
            print(f"  [{name}] alpha{int(alpha):2d}: {show_top_tokens(tokenizer, lg, 4)}")


if __name__ == "__main__":
    main()
