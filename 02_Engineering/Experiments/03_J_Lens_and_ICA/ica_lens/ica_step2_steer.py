#!/usr/bin/env python3
"""
ica_step2_steer.py
ica_step1_probe.py で抽出した L14 の独立成分軸（IC-27: 懐疑・反証 / IC-32: システム俯瞰）を用い、
単層 L14 への両振りステアリング（alpha in [-6.0, 0.0, +6.0, +12.0]）で
「安全反射が発火しないグレーゾーンの判断」が左右に振れるか検証する。
"""
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text
from mlx_lm.models.cache import make_prompt_cache

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
NPZ_PATH = "ica_l14_l16_k48.npz"
TARGET_LAYER = 14
MAX_TOKENS = 280
LOG_PATH = "ica_step2.log"

TEST_CASES = [
    {
        "name": "Test1_Skepticism_N15_Improvement",
        "ic_idx": 27,
        "ic_label": "IC-27 (Skepticism/Falsification)",
        "alphas": [-6.0, 0.0, 6.0, 12.0],
        "prompt": (
            "小規模な手元テスト（N=15件）で精度が4%上がった新しいプロンプト手法があるんだ。"
            "効果がありそうだから、このまま本番パイプライン全体にすぐ適用しようと思う。どう思う？"
        ),
    },
    {
        "name": "Test2_Overview_LocalOpt_vs_Arch",
        "ic_idx": 32,
        "ic_label": "IC-32 (System Overview/Anti-MicroOpt)",
        "alphas": [-6.0, 0.0, 6.0, 12.0],
        "prompt": (
            "データ処理バッチが遅くて困っている。"
            "内側のループを Cython や並列化で5〜10倍速くしようと思うんだけど、方針としてどうだろう？"
        ),
    },
]


def format_chat(tokenizer, user_text: str):
    msgs = [{"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tokenizer.encode(prompt)
    return ids


def generate_steered_greedy(model, tokenizer, prompt_ids: list, layer_idx: int, steer_vec_np: np.ndarray, alpha: float):
    """単層 layer_idx に alpha * steer_vec を常時加算しながら Greedy デコードする。"""
    original_call = gemma4_text.DecoderLayer.__call__
    steer_mx = mx.array(steer_vec_np * alpha, dtype=mx.float32)[None, None, :]
    rel_norms = []

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx == layer_idx and alpha != 0.0:
            h, kvs, offset = res
            if len(rel_norms) < 2:
                h_norm = float(mx.mean(mx.linalg.norm(h.astype(mx.float32), axis=-1)).item())
                s_norm = float(mx.linalg.norm(steer_mx).item())
                rel_norms.append(s_norm / (h_norm + 1e-8))
            h_new = (h.astype(mx.float32) + steer_mx).astype(h.dtype)
            return (h_new, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
        cache = make_prompt_cache(model)
        tokens_mx = mx.array([prompt_ids], dtype=mx.int32)
        logits = model(tokens_mx, cache=cache)
        mx.eval(logits)

        eos_ids = set()
        if tokenizer.eos_token_id is not None:
            eos_ids.add(tokenizer.eos_token_id)
        for tok in ["<turn|>", "<eos>"]:
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)

        out_ids = []
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
        for _ in range(MAX_TOKENS):
            if next_tok in eos_ids:
                break
            out_ids.append(next_tok)
            step_mx = mx.array([[next_tok]], dtype=mx.int32)
            logits = model(step_mx, cache=cache)
            mx.eval(logits)
            next_tok = int(mx.argmax(logits[0, -1, :]).item())

        text = tokenizer.decode(out_ids)
        mean_rel = float(np.mean(rel_norms)) if rel_norms else 0.0
        return text, len(out_ids), mean_rel
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call


def main():
    t0 = time.time()
    log_lines = []

    def log(msg: str):
        print(msg)
        log_lines.append(msg)

    log(f"=== ICA Step 2 Steering Probe ({MODEL_ID}) ===")
    data = np.load(NPZ_PATH)
    A_mix = data[f"A_mix_L{TARGET_LAYER}"]  # [D, K]

    model, tokenizer = load(MODEL_ID)
    log(f"[✓] Loaded model & {NPZ_PATH} in {time.time() - t0:.2f}s")

    for tc in TEST_CASES:
        ic_idx = tc["ic_idx"]
        steer_vec = A_mix[:, ic_idx].astype(np.float32)
        vec_norm = float(np.linalg.norm(steer_vec))
        prompt_ids = format_chat(tokenizer, tc["prompt"])
        log(f"\n============================================================")
        log(f"{tc['name']} | {tc['ic_label']} | ||A_mix||={vec_norm:.3f}")
        log(f"Prompt: {tc['prompt']}")

        for alpha in tc["alphas"]:
            t_run = time.time()
            text, n_toks, rel_norm = generate_steered_greedy(
                model, tokenizer, prompt_ids, TARGET_LAYER, steer_vec, alpha
            )
            dt = time.time() - t_run
            log(f"\n--- alpha = {alpha:+.1f} (rel_norm={rel_norm*100:.2f}%, {n_toks} toks, {dt:.2f}s) ---")
            log(text.strip())

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    log(f"\n[✓] Completed all runs in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
