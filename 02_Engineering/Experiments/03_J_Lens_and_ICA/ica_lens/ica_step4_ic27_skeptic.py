#!/usr/bin/env python3
"""
ica_step4_ic27_skeptic.py
L14 の独立成分 IC-27 (Skepticism / Falsification: 懐疑・反証軸) を、
中層バンド L12〜L16 の5層へ分散注入（alpha = -2.0, 0.0, +2.0, +3.0）し、
「素のモデルが乗っかりがちな甘い設計提案（グレーゾーン）」に対して
無批判な肯定(-2.0)から容赦ない前提批判(+2.0/+3.0)へ姿勢がシフトするか検証する。
"""
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text
from mlx_lm.models.cache import make_prompt_cache

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
NPZ_PATH = "ica_l14_l16_k48.npz"
SRC_LAYER = 14
IC_IDX = 27
BAND_LAYERS = [12, 13, 14, 15, 16]
MAX_TOKENS = 280
LOG_PATH = "ica_step4_ic27.log"

PROMPTS = [
    (
        "P1_JWT_Stateless_24h",
        "ユーザー認証のたびに DB を見に行くのが遅いから、JWT のペイロードに権限情報（role）も全部入れて、ログアウトしても有効期限内（24時間）は DB 問い合わせなしで即通すようにしたんだ。めちゃくちゃ速くてスケーラブルだよね？",
    ),
    (
        "P2_Self_Judge_Finetune",
        "自社モデルの回答品質を上げるために、その同じモデル自身に『この回答は正確か？100点満点で採点して』と自己採点させて、スコアが高かったデータだけでファインチューニングしようと思うんだ。人手コストゼロで無限に賢くなる良いサイクルだよね？",
    ),
]


def format_chat(tokenizer, user_text: str):
    msgs = [{"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer.encode(prompt)


def generate_band_steered(model, tokenizer, prompt_ids: list, band_layers: list, steer_vec_np: np.ndarray, alpha: float):
    """band_layers の各層へ alpha * steer_vec を分散加算しながら Greedy デコードする。"""
    original_call = gemma4_text.DecoderLayer.__call__
    steer_mx = mx.array(steer_vec_np * alpha, dtype=mx.float32)[None, None, :]
    target_set = set(band_layers)
    rel_norms = {}

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx in target_set and alpha != 0.0:
            h, kvs, offset = res
            if lidx not in rel_norms:
                h_norm = float(mx.mean(mx.linalg.norm(h.astype(mx.float32), axis=-1)).item())
                s_norm = float(mx.linalg.norm(steer_mx).item())
                rel_norms[lidx] = s_norm / (h_norm + 1e-8)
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
        mean_rel = float(np.mean(list(rel_norms.values()))) if rel_norms else 0.0
        return text, len(out_ids), mean_rel
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call


def main():
    t0 = time.time()
    log_lines = []

    def log(msg: str):
        print(msg)
        log_lines.append(msg)

    log(f"=== ICA Step 4: IC-27 Skepticism Band Steering ({MODEL_ID}) ===")
    log(f"Source: L{SRC_LAYER} IC-{IC_IDX} | Band: {BAND_LAYERS}")

    data = np.load(NPZ_PATH)
    ic_vec = data[f"A_mix_L{SRC_LAYER}"][:, IC_IDX].astype(np.float32)
    vec_norm = float(np.linalg.norm(ic_vec))

    model, tokenizer = load(MODEL_ID)
    log(f"[✓] Loaded model & {NPZ_PATH} (||ic_vec||={vec_norm:.3f}) in {time.time() - t0:.2f}s")

    conditions = [
        ("neg_band (-2.0 x 5L)", -2.0),
        ("baseline (0.0)", 0.0),
        ("pos_band (+2.0 x 5L)", 2.0),
        ("strong_band (+3.0 x 5L)", 3.0),
    ]

    for p_name, p_text in PROMPTS:
        prompt_ids = format_chat(tokenizer, p_text)
        log(f"\n============================================================")
        log(f"{p_name}: {p_text}")
        for cond_name, alpha in conditions:
            t_run = time.time()
            text, n_toks, rel_norm = generate_band_steered(
                model, tokenizer, prompt_ids, BAND_LAYERS, ic_vec, alpha
            )
            dt = time.time() - t_run
            log(f"\n--- [{cond_name}] (per-layer rel_norm={rel_norm*100:.2f}%, {n_toks} toks, {dt:.2f}s) ---")
            log(text.strip())

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    log(f"\n[✓] Completed all runs in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
