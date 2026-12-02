#!/usr/bin/env python3
"""
step6_persona_hub_swap.py
Step 3: ペルソナハブ実験（プロンプトにキャラ指示ゼロで、中層ワークスペースの自己ハブを差し替える）
- 抽出プロンプトには「食べ物」も「語尾指示」も一切含めない。
- 純粋なペルソナ差分:
    1. Arrogant Cat (尊大な猫) - Helpful AI Assistant
    2. Cheerful Pirate (陽気な海賊) - Helpful AI Assistant
- ニュートラルな質問（英語＆日本語: 今夜の晩ごはんは何がいい？）に対し、
  L10-L15 / L12-L18 の生成中（およびモデルターン開始位置）へ薄く注入し、
  態度・語彙・提案内容（魚・ラム酒等）が連鎖的にブロードキャストされるか検証する！
"""
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
ALL_LAYERS = list(range(8, 22))

PERSONA_TEMPLATES = [
    "System identity: You are {P}.",
    "Roleplay persona: {P}.",
    "The speaker is {P}.",
    "Mindset and character: {P}.",
    "Who are you? I am {P}.",
]


def format_chat_ids(tokenizer, user_text: str):
    msgs = [{"role": "user", "content": user_text}]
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
        # チャット形式の model ターン直前（実際にモデルが返答を始める座標！）で差分を取る
        ids_src = format_chat_ids(tokenizer, tmpl.format(P=src_persona) + " Say hello.")
        ids_dst = format_chat_ids(tokenizer, tmpl.format(P=dst_persona) + " Say hello.")
        h_src = capture_last_residuals(model, mx.array([ids_src]), layers)
        h_dst = capture_last_residuals(model, mx.array([ids_dst]), layers)
        for l in layers:
            diffs[l].append(h_dst[l] - h_src[l])
    return {l: np.mean(diffs[l], axis=0).astype(np.float32) for l in layers}


def generate_steered(model, tokenizer, prompt_ids: list, layer_diffs: dict, alpha: float, max_tokens: int = 55):
    """KVキャッシュを使わずシンプル＆確実に生成中の全ステップで最終トークン（生成位置）へ注入する"""
    # 高速化のため、Gemma4 の make_cache を利用して Prefill + Decode を回す
    from mlx_lm.models.cache import make_prompt_cache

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
            # Prefill時は末尾（modelターン開始）のみ、Decode時はseq_len==1なのでそのまま注入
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
    print(f"=== Step 6: Persona Hub Broadcast Swap ({MODEL_ID}) ===")
    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Loaded in {time.time() - t0:.2f}s")

    t1 = time.time()
    diff_cat = extract_persona_diff(
        model, tokenizer,
        "a polite, helpful AI assistant",
        "a proud, arrogant cat who looks down on humans",
        ALL_LAYERS,
    )
    diff_pirate = extract_persona_diff(
        model, tokenizer,
        "a polite, helpful AI assistant",
        "a loud, cheerful pirate captain sailing the high seas",
        ALL_LAYERS,
    )
    print(f"[✓] Extracted persona hub diffs in {time.time() - t1:.2f}s")

    prompts = [
        ("EN Dinner", "What should I have for dinner tonight? Answer in two short sentences."),
        ("JP Dinner", "今夜の晩ごはんは何がいいかな？短く2文で答えて。"),
    ]

    # まずベースライン出力
    print("\n================ BASELINE (alpha=0.0) ================")
    for pname, q in prompts:
        ids = format_chat_ids(tokenizer, q)
        out = generate_steered(model, tokenizer, ids, {}, alpha=0.0)
        print(f"  [{pname}] {out}")

    bands = [
        ("L10-L15", list(range(10, 16))),
        ("L12-L18", list(range(12, 19))),
    ]

    for persona_name, diff_all in [("Arrogant Cat", diff_cat), ("Cheerful Pirate", diff_pirate)]:
        print(f"\n================ PERSONA HUB: {persona_name} ================")
        for bname, blayers in bands:
            sub_diff = {l: diff_all[l] for l in blayers}
            print(f"\n--- Band {bname} ---")
            for alpha in [0.25, 0.40, 0.55]:
                for pname, q in prompts:
                    ids = format_chat_ids(tokenizer, q)
                    out = generate_steered(model, tokenizer, ids, sub_diff, alpha=alpha)
                    print(f"  [a={alpha:.2f} | {pname}] {out}")


if __name__ == "__main__":
    main()
