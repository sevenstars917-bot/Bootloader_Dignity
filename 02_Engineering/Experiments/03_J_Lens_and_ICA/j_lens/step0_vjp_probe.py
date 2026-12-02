#!/usr/bin/env python3
"""
step0_vjp_probe.py
MLX 4bit (Gemma 4 26B-A4B) の中間層残差 h_l に対する入力摂動 delta の勾配
(VJP: grad_delta logit[target_token]) が 32GB Mac mini で通るかを確認する Step 0 疎通テスト。
あわせて、原典プロンプト "The number of legs on the animal that spins webs is" での
spider / ant / cat の J-lens スコア (h_l . grad_w) と、簡易スワップ (8 -> 6) の手応えも一撃で観測する。
"""
import time
import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models import gemma4_text

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
PROMPT = "Fact: The number of legs on the animal that spins webs is"
PROBE_LAYERS = [18, 22, 26]


def get_single_token_id(tokenizer, word: str) -> int:
    # 先頭スペースあり/なし両方を試して単一トークンIDを取得
    for cand in [f" {word}", word]:
        ids = tokenizer.encode(cand, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0]
    ids = tokenizer.encode(f" {word}", add_special_tokens=False)
    return ids[0]


def run_vjp_probe(model, tokens_mx, target_layer: int, target_token_ids: dict):
    """
    指定層 target_layer の最終トークン残差に delta (shape [D]) を足したときの
    各 target_token ロジットの勾配 (VJP) と、その層の素の残差 h_last を返す。
    """
    original_call = gemma4_text.DecoderLayer.__call__
    captured = {"h_last": None}

    # 1. まず素のフォワードで hidden dim とベースラインロジットを確認
    def capture_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        if getattr(self, "layer_idx", None) == target_layer:
            h, kvs, offset = res
            captured["h_last"] = h[0, -1, :]
        return res

    gemma4_text.DecoderLayer.__call__ = capture_call
    try:
        logits_base = model(tokens_mx)
        mx.eval(logits_base, captured["h_last"])
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    h_last = captured["h_last"]
    d_model = h_last.shape[0]
    base_last_logits = logits_base[0, -1, :]

    grads = {}
    scores = {}
    for name, tid in target_token_ids.items():
        t0 = time.perf_counter()

        def loss_fn(delta):
            # delta: [D], 最終トークン位置のみに加算
            def hooked_call(self, x, *args, **kwargs):
                res = original_call(self, x, *args, **kwargs)
                if getattr(self, "layer_idx", None) == target_layer:
                    h, kvs, offset = res
                    # 最後のトークンだけ delta を加算 (スライス更新を避けてマスク加算)
                    seq_len = h.shape[1]
                    mask = mx.zeros((1, seq_len, 1), dtype=h.dtype)
                    # one-hot for last position
                    idx = mx.arange(seq_len) == (seq_len - 1)
                    mask = idx.reshape(1, seq_len, 1).astype(h.dtype)
                    h = h + mask * delta.astype(h.dtype).reshape(1, 1, -1)
                    return (h, kvs, offset)
                return res

            gemma4_text.DecoderLayer.__call__ = hooked_call
            try:
                out_logits = model(tokens_mx)
                return out_logits[0, -1, tid].astype(mx.float32)
            finally:
                gemma4_text.DecoderLayer.__call__ = original_call

        zero_delta = mx.zeros((d_model,), dtype=mx.float32)
        val, g = mx.value_and_grad(loss_fn)(zero_delta)
        mx.eval(val, g)
        dt = time.perf_counter() - t0

        g_np = np.array(g, dtype=np.float32)
        h_np = np.array(h_last.astype(mx.float32), dtype=np.float32)
        g_norm = float(np.linalg.norm(g_np))
        has_nan = bool(np.isnan(g_np).any() or np.isinf(g_np).any())
        # 線形一次近似による寄与度 (h . grad) とコサイン類似度
        dot = float(np.dot(h_np, g_np))
        cos = dot / (float(np.linalg.norm(h_np)) * g_norm + 1e-8)

        grads[name] = g_np
        scores[name] = {
            "logit": float(val.item()),
            "grad_norm": round(g_norm, 4),
            "dot_h_g": round(dot, 4),
            "cos_h_g": round(cos, 5),
            "nan": has_nan,
            "sec": round(dt, 2),
        }

    return base_last_logits, h_last, grads, scores


def main():
    print(f"=== Step 0: MLX 4bit VJP Probe ({MODEL_ID}) ===")
    t0 = time.time()
    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Loaded in {time.time() - t0:.2f}s")

    tokens = tokenizer.encode(PROMPT)
    tokens_mx = mx.array([tokens])
    print(f"Prompt: {PROMPT!r} (tokens={len(tokens)})")

    targets = {}
    for w in ["8", "6", "spider", "ant", "cat"]:
        tid = get_single_token_id(tokenizer, w)
        targets[w] = tid
        print(f"  token {w!r:8s} -> id={tid} ({tokenizer.decode([tid])!r})")

    for layer in PROBE_LAYERS:
        print(f"\n--- Layer {layer} VJP ---")
        try:
            base_logits, h_last, grads, scores = run_vjp_probe(
                model, tokens_mx, layer, targets
            )
            top_ids = np.argsort(np.array(base_logits.astype(mx.float32)))[-5:][::-1]
            top_str = ", ".join(
                f"{tokenizer.decode([int(i)])!r}:{float(base_logits[int(i)].item()):.2f}"
                for i in top_ids
            )
            print(f"  Base top-5 next tokens: {top_str}")
            for name, info in scores.items():
                print(
                    f"  [{name:6s}] logit={info['logit']:7.3f} | |g|={info['grad_norm']:8.4f} "
                    f"| h·g={info['dot_h_g']:9.4f} | cos={info['cos_h_g']:+.5f} "
                    f"| nan={info['nan']} | {info['sec']}s"
                )
        except Exception as e:
            print(f"  [ERROR] Layer {layer} VJP failed: {type(e).__name__}: {e}")
            break


if __name__ == "__main__":
    main()
