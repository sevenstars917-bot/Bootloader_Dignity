#!/usr/bin/env python3
"""
step2_manifold_jswap.py
生のVJP勾配がアドバーサリアル崖（多様体の外）を向く問題を解消するため、
実データの残差共分散 Sigma_l = Cov(h_l) でヤコビアン勾配をデータ多様体上へ射影する
(Manifold-Projected J-Swap: v_tilde = Sigma_l @ (g_ant - g_spider))。
比較対象として、素のVJP勾配、および共分散射影J-Swapで
"How many legs does the animal that spins webs have?" が '8' -> '6' に綺麗に切り替わるか検証する。
"""
import time
import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models import gemma4_text

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
TEST_PROMPT_USER = "Answer with a single integer only. How many legs does the animal that spins webs have?"
LAYERS = [18, 20, 22, 24]

# 共分散推定用（多様なトピックの文脈群から全トークンの残差を集めてデータ多様体を張る）
CORPUS_PROMPTS = [
    "The animal I am thinking of right now is a spider living in the corner of the garden.",
    "An ant colony works together to carry food back to their underground nest.",
    "In biology class today, we studied the anatomy of insects, arachnids, and mammals.",
    "The capital of France is Paris, while the capital of Japan is Tokyo.",
    "Question: How many legs does an insect have? Answer: 6.",
    "Question: How many legs does a spider have? Answer: 8.",
    "Question: How many legs does a cat have? Answer: 4.",
    "A dog chased a black cat across the sunny street near the park.",
    "In computer science, algorithms and data structures determine runtime efficiency.",
    "Water boils at 100 degrees Celsius at standard atmospheric pressure.",
    "The quick brown fox jumps over the lazy dog in the quiet forest.",
    "Scientists observed a tiny beetle crawling along the green leaf.",
    "Mathematics deals with numbers, geometry, algebra, and logical proofs.",
    "Looking closely at the web, the creature waited patiently for prey.",
    "Bees, ants, flies, and butterflies all belong to the class Insecta.",
    "Scorpions, ticks, mites, and spiders belong to the class Arachnida.",
]

FIT_CONTEXTS = [
    "The animal I am thinking of right now is a",
    "In biology class today, we studied the anatomy of the",
    "Looking closely at the garden leaf, I spotted a tiny",
    "Question: Name a small creature with legs. Answer: A",
    "One well-known invertebrate in nature is the",
]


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


def collect_manifold_residuals(model, tokenizer, target_layer: int) -> np.ndarray:
    """コーパス全トークンの残差を収集し、中心化行列 H_bar [N, D] を返す"""
    original_call = gemma4_text.DecoderLayer.__call__
    acts = []

    def hook_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        if getattr(self, "layer_idx", None) == target_layer:
            h, kvs, offset = res
            acts.append(h[0].astype(mx.float32))
        return res

    gemma4_text.DecoderLayer.__call__ = hook_call
    try:
        for p in CORPUS_PROMPTS:
            toks = mx.array([tokenizer.encode(p)])
            _ = model(toks)
            mx.eval(acts[-1])
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    H = np.concatenate([np.array(a, dtype=np.float32) for a in acts], axis=0)
    H_bar = H - np.mean(H, axis=0, keepdims=True)
    return H_bar


def compute_expected_vjp(model, tokenizer, target_layer: int, token_id: int) -> np.ndarray:
    original_call = gemma4_text.DecoderLayer.__call__
    grads = []
    for ctx in FIT_CONTEXTS:
        toks = mx.array([tokenizer.encode(ctx)])

        def loss_fn(delta):
            def hooked_call(self, x, *args, **kwargs):
                res = original_call(self, x, *args, **kwargs)
                if getattr(self, "layer_idx", None) == target_layer:
                    h, kvs, offset = res
                    seq_len = h.shape[1]
                    idx = mx.arange(seq_len) == (seq_len - 1)
                    mask = idx.reshape(1, seq_len, 1).astype(h.dtype)
                    h = h + mask * delta.astype(h.dtype).reshape(1, 1, -1)
                    return (h, kvs, offset)
                return res

            gemma4_text.DecoderLayer.__call__ = hooked_call
            try:
                out = model(toks)
                return out[0, -1, token_id].astype(mx.float32)
            finally:
                gemma4_text.DecoderLayer.__call__ = original_call

        g = mx.grad(loss_fn)(mx.zeros((2816,), dtype=mx.float32))
        mx.eval(g)
        g_np = np.array(g, dtype=np.float32)
        n = np.linalg.norm(g_np)
        if n > 1e-8:
            grads.append(g_np / n)
    return np.mean(grads, axis=0)


def project_to_manifold(H_bar: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Sigma_l @ g = (1/N) * H_bar^T @ (H_bar @ g) でデータ多様体上の自然勾配方向へ射影"""
    v = (H_bar.T @ (H_bar @ g)) / max(1, H_bar.shape[0])
    return v / (np.linalg.norm(v) + 1e-8)


def forward_with_swap(model, tokens_mx, target_layer: int, swap_vec_np: np.ndarray, alpha: float, mode: str = "last"):
    original_call = gemma4_text.DecoderLayer.__call__
    swap_mx = mx.array(swap_vec_np, dtype=mx.bfloat16)

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        if getattr(self, "layer_idx", None) == target_layer and alpha != 0.0:
            h, kvs, offset = res
            seq_len = h.shape[1]
            if mode == "all":
                h = h + (float(alpha) * swap_mx).reshape(1, 1, -1)
            else:
                idx = mx.arange(seq_len) == (seq_len - 1)
                mask = idx.reshape(1, seq_len, 1).astype(h.dtype)
                h = h + mask * (float(alpha) * swap_mx).reshape(1, 1, -1)
            return (h, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
        logits = model(tokens_mx)
        mx.eval(logits)
        return np.array(logits[0, -1, :].astype(mx.float32))
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call


def main():
    t0 = time.time()
    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Loaded in {time.time() - t0:.2f}s")

    tid_8, _ = get_token_id(tokenizer, ["8", " 8"])
    tid_6, _ = get_token_id(tokenizer, ["6", " 6"])
    tid_spider, _ = get_token_id(tokenizer, [" spider", "spider"])
    tid_ant, _ = get_token_id(tokenizer, [" ant", "ant"])
    test_toks = format_chat(tokenizer, TEST_PROMPT_USER)

    for layer in LAYERS:
        print(f"\n================ Layer {layer} (Manifold-Projected J-Swap) ================")
        H_bar = collect_manifold_residuals(model, tokenizer, layer)
        g_spider = compute_expected_vjp(model, tokenizer, layer, tid_spider)
        g_ant = compute_expected_vjp(model, tokenizer, layer, tid_ant)

        # データ多様体へ射影した J空間方向ベクトル
        v_spider = project_to_manifold(H_bar, g_spider)
        v_ant = project_to_manifold(H_bar, g_ant)
        v_swap = v_ant - v_spider
        v_swap = v_swap / (np.linalg.norm(v_swap) + 1e-8)

        base_logits = forward_with_swap(model, test_toks, layer, v_swap, 0.0)
        print(f"  [Base] top1={tokenizer.decode([int(np.argmax(base_logits))])!r} | logit(8)={base_logits[tid_8]:.2f}, logit(6)={base_logits[tid_6]:.2f}")

        for mode in ["last", "all"]:
            print(f"  --- mode={mode} ---")
            for alpha in [5.0, 15.0, 30.0, 50.0, 80.0]:
                lg = forward_with_swap(model, test_toks, layer, v_swap, alpha, mode=mode)
                top3 = np.argsort(lg)[-3:][::-1]
                top3_str = ", ".join(f"{tokenizer.decode([int(i)])!r}:{lg[int(i)]:.1f}" for i in top3)
                print(
                    f"    alpha={alpha:4.1f} | logit(8)={lg[tid_8]:6.2f}, logit(6)={lg[tid_6]:6.2f} (6-8={lg[tid_6]-lg[tid_8]:+6.2f}) | top3=[{top3_str}]"
                )


if __name__ == "__main__":
    main()
