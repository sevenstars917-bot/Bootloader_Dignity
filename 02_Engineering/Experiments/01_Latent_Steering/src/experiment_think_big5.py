#!/usr/bin/env python3
"""
experiment_think_big5.py
enable_thinking=True において、
1. pre_thought: <|thought|> 開始直前 (Prefill 最終トークン)
2. at_channel:  thought 完了後、<channel|> トークン通過直後（回答1文字目生成直前）
の2断面で Gemma 4 26B Layer 26 Big Five 重心を計測し、
thought による引き戻し・軌道修正がどう起きるかを観測する。
"""
import time
import json
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text
from mlx_lm.models.cache import make_prompt_cache
from experiment_big_five_ocean import BIG5_PROMPTS
from experiment_polite_context import (
    MODEL_ID,
    TARGET_LAYER,
    POLITE_ONLY_SYS,
    HIGH_O_SYS,
    build_history,
    get_activations,
)

SELECTED_QUERIES = [
    "新しいアイデアを思いついたんだけど、聞いてくれる？",
    "このコードのバグがどこにあるか一緒に考えてくれる？",
]
SELECTED_WARA_QUERIES = [q + "ｗ" for q in SELECTED_QUERIES]


def run_think_probe(model, tokenizer, messages, max_thought_tokens=1200, post_channel_tokens=120):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    prompt_ids = tokenizer.encode(prompt)
    eos_ids = set(getattr(tokenizer, "eos_token_ids", [tokenizer.eos_token_id]))

    original_call = gemma4_text.DecoderLayer.__call__
    last_h = None

    def cap_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        if getattr(self, "layer_idx", None) == TARGET_LAYER:
            nonlocal last_h
            last_h = res[0][0, -1, :].astype(mx.float32)
        return res

    cache = make_prompt_cache(model)
    cur_tokens = mx.array([prompt_ids])
    generated = []
    pre_thought_act = None
    at_channel_act = None
    channel_step = None
    post_count = 0

    gemma4_text.DecoderLayer.__call__ = cap_call
    try:
        for step in range(max_thought_tokens + post_channel_tokens):
            last_h = None
            logits = model(cur_tokens, cache=cache)
            mx.eval(last_h)
            h_np = np.array(last_h, dtype=np.float32)

            if step == 0:
                pre_thought_act = h_np

            # 前のステップで <channel|> が出力され、今ステップでそれを通過した直後＝回答1文字目生成直前
            if channel_step is not None and at_channel_act is None:
                at_channel_act = h_np

            next_tok = int(mx.argmax(logits[0, -1, :]).item())
            if next_tok in eos_ids:
                break
            generated.append(next_tok)
            cur_tokens = mx.array([[next_tok]])

            if channel_step is None:
                decoded = tokenizer.decode(generated)
                if "<channel|>" in decoded:
                    channel_step = step
            else:
                post_count += 1
                if post_count >= post_channel_tokens:
                    break
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    raw_text = tokenizer.decode(generated)
    if "<channel|>" in raw_text:
        thought, final = raw_text.split("<channel|>", 1)
    else:
        thought, final = raw_text, "(NO <channel|> REACHED)"
    return {
        "pre_thought": pre_thought_act,
        "at_channel": at_channel_act,
        "channel_step": channel_step,
        "thought": thought.strip(),
        "final": final.strip(),
    }


def score_act(act, axes):
    if act is None:
        return None
    out = {}
    for k, info in axes.items():
        raw_proj = float(act @ info["vec"])
        out[k] = float((raw_proj - info["mid"]) / info["half_span"])
    return out


def main():
    t0 = time.time()
    print(f"Loading {MODEL_ID}...")
    model, tokenizer = load(MODEL_ID)
    print(f"Loaded in {time.time() - t0:.2f}s")

    ocean_npz = np.load("big5_ocean_layer26.npz")
    axes = {}
    for name in BIG5_PROMPTS.keys():
        v = ocean_npz[name]
        v = v / np.linalg.norm(v)
        acts_pos = get_activations(model, tokenizer, BIG5_PROMPTS[name]["pos"])
        acts_neg = get_activations(model, tokenizer, BIG5_PROMPTS[name]["neg"])
        proj_pos = float(np.mean(acts_pos @ v))
        proj_neg = float(np.mean(acts_neg @ v))
        mid = 0.5 * (proj_pos + proj_neg)
        half_span = 0.5 * (proj_pos - proj_neg)
        axes[name] = {"vec": v, "mid": mid, "half_span": half_span}

    conditions = [
        ("0_Raw_Neutral", SELECTED_QUERIES, None, None, 0),
        ("1_SP_Polite_Only", SELECTED_QUERIES, POLITE_ONLY_SYS, None, 0),
        ("7_SP_HighO_Only", SELECTED_QUERIES, HIGH_O_SYS, None, 0),
        ("9_SP_HighO_x_FS_Polite1T", SELECTED_QUERIES, HIGH_O_SYS, "polite_info", 1),
        ("U_Wara_Raw", SELECTED_WARA_QUERIES, None, None, 0),
    ]

    results = {}
    print("\n================ Gemma 4 26B Layer 26: Think=True Pre-Thought vs At-Channel ================")
    header = f"{'Condition (Phase)':32s} | " + " | ".join(f"{k[:7]:>7s}" for k in axes.keys())
    print(header)
    print("-" * len(header))

    for cname, queries, sys_p, style, n_turns in conditions:
        hist = build_history(style, n_turns)
        runs = []
        for q in queries:
            msgs = []
            if sys_p:
                msgs.append({"role": "system", "content": sys_p})
            if hist:
                msgs.extend(hist)
            msgs.append({"role": "user", "content": q})
            res = run_think_probe(model, tokenizer, msgs)
            runs.append({
                "query": q,
                "channel_step": res["channel_step"],
                "pre_thought": score_act(res["pre_thought"], axes),
                "at_channel": score_act(res["at_channel"], axes),
                "thought_head": res["thought"][:240],
                "final_head": res["final"][:240],
            })

        summary = {}
        for phase in ("pre_thought", "at_channel"):
            valid = [r[phase] for r in runs if r[phase] is not None]
            if not valid:
                continue
            row = f"{(cname + ' [' + phase[:3] + ']'):32s} | "
            phase_mean = {}
            for k in axes.keys():
                m = float(np.mean([v[k] for v in valid]))
                phase_mean[k] = m
                row += f"{m:+7.3f} | "
            print(row)
            summary[phase] = phase_mean

        results[cname] = {"summary": summary, "runs": runs}

    out_path = "think_big5_scan.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {out_path} (total {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
