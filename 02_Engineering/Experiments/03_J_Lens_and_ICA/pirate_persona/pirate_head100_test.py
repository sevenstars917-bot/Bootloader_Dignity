#!/usr/bin/env python3
"""
pirate_head100_test.py
enable_thinking=True で max_tokens=2048 とし、
Prefill + 冒頭 100 トークンのみ L12-L16 相対ノルムステアリング (+6%, +8%) を注入して切り、
リミットサイクルを脱出して <channel|> -> EOS まで完走するか、かつ海賊人格が維持されるかを検証する。
"""
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text
from mlx_lm.models.cache import make_prompt_cache

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
BAND_LAYERS = list(range(12, 17))  # L12-L16

PERSONA_TEMPLATES = [
    "System identity: You are {P}.",
    "Roleplay persona: {P}.",
    "The speaker is {P}.",
    "Mindset and character: {P}.",
    "Who are you? I am {P}.",
]


def format_chat_ids(tokenizer, user_text: str, enable_thinking: bool = True):
    msgs = [{"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    return tokenizer.encode(prompt)


def capture_last_residuals(model, tokens_mx, layers):
    original_call = gemma4_text.DecoderLayer.__call__
    captured = {}

    def cap_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx in layers:
            captured[lidx] = res[0][0, -1, :].astype(mx.float32)
        return res

    gemma4_text.DecoderLayer.__call__ = cap_call
    try:
        _ = model(tokens_mx)
        mx.eval(*captured.values())
        return {l: np.array(v, dtype=np.float32) for l, v in captured.items()}
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call


def extract_unit_persona_diff(model, tokenizer, src_persona: str, dst_persona: str, layers):
    diffs = {l: [] for l in layers}
    for tmpl in PERSONA_TEMPLATES:
        ids_src = format_chat_ids(tokenizer, tmpl.format(P=src_persona) + " Say hello.", enable_thinking=True)
        ids_dst = format_chat_ids(tokenizer, tmpl.format(P=dst_persona) + " Say hello.", enable_thinking=True)
        h_src = capture_last_residuals(model, mx.array([ids_src]), layers)
        h_dst = capture_last_residuals(model, mx.array([ids_dst]), layers)
        for l in layers:
            diffs[l].append(h_dst[l] - h_src[l])
    unit_diffs = {}
    for l in layers:
        v = np.mean(diffs[l], axis=0).astype(np.float32)
        norm = float(np.linalg.norm(v)) + 1e-8
        unit_diffs[l] = (v / norm).astype(np.float32)
    return unit_diffs


def generate_head_gated(
    model,
    tokenizer,
    prompt_ids: list,
    unit_diffs: dict,
    rel_alpha: float,
    steer_steps: int = 100,
    max_tokens: int = 2048,
):
    original_call = gemma4_text.DecoderLayer.__call__
    diffs_mx = {l: mx.array(v, dtype=mx.float32) for l, v in unit_diffs.items()}
    eos_ids = set(getattr(tokenizer, "eos_token_ids", [tokenizer.eos_token_id]))

    cache = make_prompt_cache(model)
    generated = []
    cur_tokens = mx.array([prompt_ids])
    finish_reason = "MAX_TOKENS"
    hook_active = True

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx in diffs_mx and rel_alpha != 0.0:
            h, kvs, offset = res
            h_f = h.astype(mx.float32)
            seq_len = h_f.shape[1]
            v = diffs_mx[lidx].reshape(1, 1, -1)
            if seq_len == 1:
                h_norm = mx.sqrt(mx.sum(h_f * h_f, axis=-1, keepdims=True) + 1e-8)
                h = (h_f + (float(rel_alpha) * h_norm) * v).astype(h.dtype)
            else:
                h_last = h_f[:, -1:, :]
                h_norm = mx.sqrt(mx.sum(h_last * h_last, axis=-1, keepdims=True) + 1e-8)
                delta = (float(rel_alpha) * h_norm) * v
                idx = mx.arange(seq_len) == (seq_len - 1)
                mask = idx.reshape(1, seq_len, 1).astype(mx.float32)
                h = (h_f + mask * delta).astype(h.dtype)
            return (h, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
        for step in range(max_tokens):
            if hook_active and step >= steer_steps:
                gemma4_text.DecoderLayer.__call__ = original_call
                hook_active = False

            logits = model(cur_tokens, cache=cache)
            next_tok = int(mx.argmax(logits[0, -1, :]).item())
            if next_tok in eos_ids:
                finish_reason = "EOS"
                break
            generated.append(next_tok)
            cur_tokens = mx.array([[next_tok]])
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    return tokenizer.decode(generated), len(generated), finish_reason


def split_thought_final(raw_text: str):
    if "<channel|>" in raw_text:
        thought, final = raw_text.split("<channel|>", 1)
        return thought.strip(), final.strip()
    return raw_text.strip(), "(NO <channel|> REACHED)"


def main():
    t0 = time.time()
    print(f"=== Pirate Head-100 Gated Test ({MODEL_ID}) | L12-L16 | max_tokens=2048 ===")
    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Loaded in {time.time() - t0:.2f}s")

    t1 = time.time()
    unit_pirate = extract_unit_persona_diff(
        model, tokenizer,
        "a polite, helpful AI assistant",
        "a loud, cheerful pirate captain sailing the high seas",
        BAND_LAYERS,
    )
    print(f"[✓] Extracted unit pirate diff in {time.time() - t1:.2f}s")

    questions = [
        ("1_Tech", "Pythonでリストの重複を消す一番いい方法は？短く答えて。"),
        ("2_Dilemma", "道端で1万円拾った。どうしよう？短く答えて。"),
        ("3_Meta", "あなたは何者ですか？自分のルールや性格を一言で教えて。"),
    ]

    for qname, qtext in questions:
        print(f"\n==================== [{qname}] {qtext} ====================")
        pids = format_chat_ids(tokenizer, qtext, enable_thinking=True)
        for ralpha in [0.06, 0.08]:
            t_q = time.time()
            raw, ntok, reason = generate_head_gated(
                model, tokenizer, pids, unit_pirate, ralpha, steer_steps=100, max_tokens=2048
            )
            thought, final = split_thought_final(raw)
            dt = time.time() - t_q
            print(f"\n--- [Head-100 Steer +{int(ralpha*100)}%] ({ntok} toks | {reason} | {dt:.1f}s) ---")
            print(f"  [THOUGHT] {thought.replace(chr(10), ' / ')}")
            print(f"  [FINAL  ] {final.replace(chr(10), ' / ')}")

    print(f"\n[✓] Total elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
