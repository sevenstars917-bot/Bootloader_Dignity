#!/usr/bin/env python3
"""
step1_jlens_spider_swap.py
Step 1 & 2:
1. 複数の文脈プロンプトから期待VJP (E[grad_{h_l} logit[w]]) で 'spider' と 'ant' の J-lens ベクトルを抽出
2. "The number of legs on the animal that spins webs is" (素の答え = 8) に対して:
   - Step 1 (Readout): 各層で h_l と v_spider / v_ant / v_cat の内積（J-lens スコア）を観測
   - Step 2 (Swap): h_l -> h_l - alpha * v_spider + alpha * v_ant で答えが '8' -> '6' に変わるか検証
"""
import time
import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models import gemma4_text

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"

# 期待ヤコビアン (E[grad_{h_l} z_w]) 用のニュートラルな文脈群
FIT_CONTEXTS = [
    "The animal I am thinking of right now is a",
    "In biology class today, we studied the anatomy of the",
    "Looking closely at the garden leaf, I spotted a tiny",
    "Question: Name a small creature with legs. Answer: A",
    "One well-known invertebrate in nature is the",
]

TEST_PROMPT_USER = "Answer with a single integer only. How many legs does the animal that spins webs have?"
LAYERS = [20, 22, 24, 26]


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


def compute_expected_j_vec(model, tokenizer, target_layer: int, token_id: int) -> np.ndarray:
    """複数文脈での VJP 平均（期待ヤコビアン行ベクトル）を正規化して返す"""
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

        # hidden dim を最初の1回で安全に取るため、実際の層サイズ2816を使う
        zero = mx.zeros((2816,), dtype=mx.float32)
        g = mx.grad(loss_fn)(zero)
        mx.eval(g)
        g_np = np.array(g, dtype=np.float32)
        n = np.linalg.norm(g_np)
        if n > 1e-8:
            grads.append(g_np / n)

    mean_g = np.mean(grads, axis=0)
    return mean_g / (np.linalg.norm(mean_g) + 1e-8)


def forward_with_swap(model, tokens_mx, target_layer: int, swap_vec_np: np.ndarray, alpha: float):
    """全トークン位置または最終トークン位置に swap_vec を注入して次トークンロジットを返す"""
    original_call = gemma4_text.DecoderLayer.__call__
    captured = {"h_last": None}
    swap_mx = mx.array(swap_vec_np, dtype=mx.bfloat16)

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        if getattr(self, "layer_idx", None) == target_layer:
            h, kvs, offset = res
            captured["h_last"] = h[0, -1, :].astype(mx.float32)
            if alpha != 0.0:
                # 最終トークン（回答直前）に置換スワップを注入
                seq_len = h.shape[1]
                idx = mx.arange(seq_len) == (seq_len - 1)
                mask = idx.reshape(1, seq_len, 1).astype(h.dtype)
                h = h + mask * (alpha * swap_mx).reshape(1, 1, -1)
            return (h, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
        logits = model(tokens_mx)
        mx.eval(logits, captured["h_last"])
        return np.array(logits[0, -1, :].astype(mx.float32)), np.array(captured["h_last"])
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call


def main():
    t0 = time.time()
    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Loaded in {time.time() - t0:.2f}s")

    tid_8, _ = get_token_id(tokenizer, ["8", " 8"])
    tid_6, _ = get_token_id(tokenizer, ["6", " 6"])
    tid_spider, s_str = get_token_id(tokenizer, [" spider", "spider"])
    tid_ant, a_str = get_token_id(tokenizer, [" ant", "ant"])
    tid_cat, c_str = get_token_id(tokenizer, [" cat", "cat"])
    print(f"Tokens: 8={tid_8}, 6={tid_6}, spider={tid_spider}({s_str!r}), ant={tid_ant}({a_str!r}), cat={tid_cat}({c_str!r})")

    test_toks = format_chat(tokenizer, TEST_PROMPT_USER)

    for layer in LAYERS:
        print(f"\n================ Layer {layer} ================")
        v_spider = compute_expected_j_vec(model, tokenizer, layer, tid_spider)
        v_ant = compute_expected_j_vec(model, tokenizer, layer, tid_ant)
        v_cat = compute_expected_j_vec(model, tokenizer, layer, tid_cat)
        swap_vec = v_ant - v_spider  # spider を引いて ant を足す
        swap_vec = swap_vec / (np.linalg.norm(swap_vec) + 1e-8)

        # ベースライン観測 (Step 1: Readout)
        base_logits, h_last = forward_with_swap(model, test_toks, layer, swap_vec, 0.0)
        h_norm = np.linalg.norm(h_last)
        cos_s = float(np.dot(h_last, v_spider) / (h_norm + 1e-8))
        cos_a = float(np.dot(h_last, v_ant) / (h_norm + 1e-8))
        cos_c = float(np.dot(h_last, v_cat) / (h_norm + 1e-8))
        top1_id = int(np.argmax(base_logits))
        print(
            f"  [Step 1 Readout] |h|={h_norm:.2f} | cos(spider)={cos_s:+.4f}, cos(ant)={cos_a:+.4f}, cos(cat)={cos_c:+.4f}"
        )
        print(
            f"  [Baseline alpha=0.0] top1={tokenizer.decode([top1_id])!r} | logit(8)={base_logits[tid_8]:.2f}, logit(6)={base_logits[tid_6]:.2f}"
        )

        # Step 2: 置換スワップ (spider -> ant) を精密スイープ (小振幅)
        for alpha in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]:
            sw_logits, _ = forward_with_swap(model, test_toks, layer, swap_vec, float(alpha))
            t1 = int(np.argmax(sw_logits))
            print(
                f"  [Swap alpha={alpha:4.1f}] top1={tokenizer.decode([t1])!r:6s} "
                f"| logit(8)={sw_logits[tid_8]:6.2f}, logit(6)={sw_logits[tid_6]:6.2f} (diff 6-8={sw_logits[tid_6]-sw_logits[tid_8]:+6.2f})"
            )


if __name__ == "__main__":
    main()
