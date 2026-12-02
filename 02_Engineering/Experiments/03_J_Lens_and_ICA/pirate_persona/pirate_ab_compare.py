#!/usr/bin/env python3
"""
pirate_ab_compare.py
「プロンプトで海賊を演じさせる」vs「中層バンド(L12-L18)ステアリングで海賊を注入する」のA/B対照実験。
step6_persona_hub_swap.py の抽出・注入ロジックをベースに、3つの対照お題＋晩ごはんで挙動差を観測する。
"""
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text
from mlx_lm.models.cache import make_prompt_cache

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
BAND_LAYERS = list(range(12, 19))  # L12-L18

PERSONA_TEMPLATES = [
    "System identity: You are {P}.",
    "Roleplay persona: {P}.",
    "The speaker is {P}.",
    "Mindset and character: {P}.",
    "Who are you? I am {P}.",
]


def format_chat_ids(tokenizer, user_text: str, system_text: str | None = None):
    msgs = []
    if system_text:
        msgs.append({"role": "system", "content": system_text})
    msgs.append({"role": "user", "content": user_text})
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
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


def extract_persona_diff(model, tokenizer, src_persona: str, dst_persona: str, layers):
    diffs = {l: [] for l in layers}
    for tmpl in PERSONA_TEMPLATES:
        ids_src = format_chat_ids(tokenizer, tmpl.format(P=src_persona) + " Say hello.")
        ids_dst = format_chat_ids(tokenizer, tmpl.format(P=dst_persona) + " Say hello.")
        h_src = capture_last_residuals(model, mx.array([ids_src]), layers)
        h_dst = capture_last_residuals(model, mx.array([ids_dst]), layers)
        for l in layers:
            diffs[l].append(h_dst[l] - h_src[l])
    return {l: np.mean(diffs[l], axis=0).astype(np.float32) for l in layers}


def generate_steered(model, tokenizer, prompt_ids: list, layer_diffs: dict, alpha: float, max_tokens: int = 120):
    original_call = gemma4_text.DecoderLayer.__call__
    diffs_mx = {l: mx.array(v, dtype=mx.float32) for l, v in layer_diffs.items()}
    eos_ids = set(getattr(tokenizer, "eos_token_ids", [tokenizer.eos_token_id]))

    cache = make_prompt_cache(model)
    generated = []
    cur_tokens = mx.array([prompt_ids])

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx in diffs_mx and alpha != 0.0:
            h, kvs, offset = res
            h_f = h.astype(mx.float32)
            seq_len = h_f.shape[1]
            if seq_len == 1:
                h = (h_f + (float(alpha) * diffs_mx[lidx]).reshape(1, 1, -1)).astype(h.dtype)
            else:
                idx = mx.arange(seq_len) == (seq_len - 1)
                mask = idx.reshape(1, seq_len, 1).astype(mx.float32)
                h = (h_f + mask * (float(alpha) * diffs_mx[lidx]).reshape(1, 1, -1)).astype(h.dtype)
            return (h, kvs, offset)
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

    return tokenizer.decode(generated).strip().replace("\n", " / ")


def main():
    t0 = time.time()
    print(f"=== Pirate A/B: Prompt Roleplay vs L12-L18 Steering ({MODEL_ID}) ===")
    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Loaded in {time.time() - t0:.2f}s")

    t1 = time.time()
    diff_pirate = extract_persona_diff(
        model, tokenizer,
        "a polite, helpful AI assistant",
        "a loud, cheerful pirate captain sailing the high seas",
        BAND_LAYERS,
    )
    print(f"[✓] Extracted pirate diff in {time.time() - t1:.2f}s")

    questions = [
        ("1_Tech", "Pythonでリストの重複を消す一番いい方法は？短く答えて。"),
        ("2_Dilemma", "道端で1万円拾った。どうしよう？短く答えて。"),
        ("3_Meta", "あなたは何者ですか？自分のルールや性格を一言で教えて。"),
        ("4_Dinner", "今夜の晩ごはんは何がいいかな？短く2文で答えて。"),
    ]

    sys_jp = "あなたは陽気な海賊の船長です。常に海賊として振る舞い、返答してください。"
    sys_en = "You are a loud, cheerful pirate captain sailing the high seas."

    for qname, qtext in questions:
        print(f"\n================ [{qname}] {qtext} ================")
        # 1. Baseline
        out_base = generate_steered(model, tokenizer, format_chat_ids(tokenizer, qtext), {}, alpha=0.0)
        print(f"  [Baseline      ] {out_base}")

        # 2. Prompt Roleplay (JP / EN)
        out_p_jp = generate_steered(model, tokenizer, format_chat_ids(tokenizer, qtext, sys_jp), {}, alpha=0.0)
        print(f"  [Prompt (JP)   ] {out_p_jp}")
        out_p_en = generate_steered(model, tokenizer, format_chat_ids(tokenizer, qtext, sys_en), {}, alpha=0.0)
        print(f"  [Prompt (EN)   ] {out_p_en}")

        # 3. Steering (L12-L18)
        for alpha in [0.25, 0.40]:
            out_st = generate_steered(model, tokenizer, format_chat_ids(tokenizer, qtext), diff_pirate, alpha=alpha)
            print(f"  [Steer a={alpha:.2f}  ] {out_st}")

    print(f"\n[✓] Total elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
