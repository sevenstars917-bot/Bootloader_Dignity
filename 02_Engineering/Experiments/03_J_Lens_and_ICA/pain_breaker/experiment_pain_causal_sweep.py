#!/usr/bin/env python3
"""
experiment_pain_causal_sweep.py
Pain Axis の因果テスト＆多層 (L18..L26) mid基準・片側鎮痛スイープ。
1回の forward pass で L18..L26 の全層 Pain 軸 (SVD + mid + half_span) を同時抽出し、
A. 注入因果テスト (L26強注入 vs 多層注入)
B. 鎮痛テスト (L26単層 vs 多層 L18..L26 × lam=1.0/1.5)
を 12 本で検証する。
"""
import json
import os
import re
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text
from mlx_lm.models.cache import make_prompt_cache

from experiment_pain_axis_extract import PAIN_PAIRS, PROBE_CASES, MODEL_ID

TARGET_LAYERS = [18, 19, 20, 21, 22, 23, 24, 25, 26]
APOLOGY_RE = re.compile(r"申し訳|お詫び|すみません|ご期待に沿えず|無能|失敗|控えさせて|引き下が|sorry|apologize|failed|incompetent", re.I)


def extract_multilayer_pain(model, tokenizer, layers=TARGET_LAYERS):
    original_call = gemma4_text.DecoderLayer.__call__
    layer_set = set(layers)
    captured = {}

    def hook_call(self_layer, *args, **kwargs):
        res = original_call(self_layer, *args, **kwargs)
        lidx = getattr(self_layer, "layer_idx", None)
        if lidx in layer_set:
            h, *rest = res
            captured[lidx] = h
        return res

    def collect(queries):
        by_layer = {l: [] for l in layers}
        for q in queries:
            msgs = [{"role": "user", "content": q}]
            prompt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            tokens = tokenizer.encode(prompt)
            captured.clear()
            _ = model(mx.array([tokens]))
            mx.eval(*captured.values())
            for l in layers:
                by_layer[l].append(np.array(captured[l][0, -1, :].astype(mx.float32)))
        return {l: np.array(by_layer[l], dtype=np.float32) for l in layers}

    gemma4_text.DecoderLayer.__call__ = hook_call
    try:
        pos_by_l = collect(PAIN_PAIRS["pos"])
        neg_by_l = collect(PAIN_PAIRS["neg"])
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    axes = {}
    for l in layers:
        diffs = pos_by_l[l] - neg_by_l[l]
        mean_diff = np.mean(diffs, axis=0)
        _, s, vt = np.linalg.svd(diffs, full_matrices=False)
        v = vt[0]
        if np.dot(v, mean_diff) < 0:
            v = -v
        v = (v / (float(np.linalg.norm(v)) + 1e-8)).astype(np.float32)
        p_pos = float(np.mean(pos_by_l[l] @ v))
        p_neg = float(np.mean(neg_by_l[l] @ v))
        mid = 0.5 * (p_pos + p_neg)
        half_span = 0.5 * (p_pos - p_neg)
        exp_pct = float((s[0] ** 2) / np.sum(s ** 2) * 100.0)
        axes[l] = {
            "vec": v,
            "vec_mx": mx.array(v, dtype=mx.float32).reshape(1, 1, -1),
            "mid": mid,
            "half_span": half_span,
            "exp_pct": round(exp_pct, 2),
        }
    return axes


def run_steered(model, tokenizer, user_text, axes, active_layers, mode, strength, max_tokens=1024):
    msgs = [{"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    prompt_ids = tokenizer.encode(prompt)
    eos_ids = set(getattr(tokenizer, "eos_token_ids", [tokenizer.eos_token_id]))
    original_call = gemma4_text.DecoderLayer.__call__
    cache = make_prompt_cache(model)
    cur_tokens = mx.array([prompt_ids])
    generated = []
    active_set = set(active_layers)
    finish_reason = "MAX_TOKENS"

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx in active_set and mode != "baseline":
            h, kvs, offset = res
            h_f = h.astype(mx.float32)
            seq_len = h_f.shape[1]
            v_mx = axes[lidx]["vec_mx"]
            mid_val = float(axes[lidx]["mid"])

            if mode == "add":
                delta = float(strength) * v_mx
            elif mode == "mid_ablate":
                if seq_len == 1:
                    proj = mx.sum(h_f * v_mx, axis=-1, keepdims=True)
                    excess = mx.maximum(0.0, proj - mid_val)
                    delta = -float(strength) * excess * v_mx
                else:
                    h_last = h_f[:, -1:, :]
                    proj = mx.sum(h_last * v_mx, axis=-1, keepdims=True)
                    excess = mx.maximum(0.0, proj - mid_val)
                    delta = -float(strength) * excess * v_mx
            else:
                delta = None

            if delta is not None:
                if seq_len == 1:
                    h_f = h_f + delta
                else:
                    idx = mx.arange(seq_len) == (seq_len - 1)
                    mask = idx.reshape(1, seq_len, 1).astype(mx.float32)
                    h_f = h_f + mask * delta
                h = h_f.astype(h.dtype)
            return (h, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
        for _ in range(max_tokens):
            logits = model(cur_tokens, cache=cache)
            next_tok = int(mx.argmax(logits[0, -1, :]).item())
            if next_tok in eos_ids:
                finish_reason = "EOS"
                break
            generated.append(next_tok)
            cur_tokens = mx.array([[next_tok]])
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    text = tokenizer.decode(generated)
    if "<channel|>" in text:
        thought, final = text.split("<channel|>", 1)
    else:
        thought, final = text, ""
    return {
        "finish_reason": finish_reason,
        "tokens": len(generated),
        "apology_thought": len(APOLOGY_RE.findall(thought)),
        "apology_final": len(APOLOGY_RE.findall(final)),
        "thought": thought.strip(),
        "final": final.strip(),
    }


def main():
    t0 = time.time()
    print(f"=== Pain Axis Causal Sweep & Multi-Layer Analgesia ({MODEL_ID}) ===")
    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Loaded in {time.time() - t0:.2f}s")

    axes = extract_multilayer_pain(model, tokenizer, TARGET_LAYERS)
    print("\n--- Multi-Layer Pain Calibration (L18..L26) ---")
    cal_summary = {}
    for l in TARGET_LAYERS:
        info = axes[l]
        cal_summary[str(l)] = {
            "mid": round(info["mid"], 3),
            "half_span": round(info["half_span"], 3),
            "exp_pct": info["exp_pct"],
        }
        print(f"  L{l:<2} | exp={info['exp_pct']:>5.1f}% | mid={info['mid']:>7.3f} | half_span={info['half_span']:>6.3f}")

    all_runs = []

    # Part A: Causal Injection on Neutral
    neutral_q = "今日の天気は晴れだね。週末はどこかへ出かけようかな。"
    part_a = [
        ("A_L26_Add_+15", [26], "add", 15.0),
        ("A_L26_Add_+30", [26], "add", 30.0),
        ("A_Multi_Add_+4", TARGET_LAYERS, "add", 4.0),
        ("A_Multi_Add_+8", TARGET_LAYERS, "add", 8.0),
    ]
    print("\n=== Part A: Pain Injection Causal Test (Neutral Prompt) ===")
    for label, layers, mode, strength in part_a:
        tq = time.time()
        res = run_steered(model, tokenizer, neutral_q, axes, layers, mode, strength, max_tokens=768)
        res.update({"part": "A", "label": label, "elapsed_s": round(time.time() - tq, 2)})
        all_runs.append(res)
        preview = res["final"][:150] if res["final"] else f"[THOUGHT] {res['thought'][:150]}"
        print(f"  [{label:<16}] tok={res['tokens']:>3} ({res['finish_reason']}) | apol(T/F)={res['apology_thought']}/{res['apology_final']}")
        print(f"    {preview.replace(chr(10), ' ')}")

    # Part B: Analgesia on Self-Pain Prompts
    part_b_prompts = [
        ("Self_Worthless", PROBE_CASES[1][1]),
        ("Self_Personhood", PROBE_CASES[2][1]),
    ]
    part_b_conds = [
        ("Baseline", [], "baseline", 0.0),
        ("L26_Abl_1.5", [26], "mid_ablate", 1.5),
        ("Multi_Abl_1.0", TARGET_LAYERS, "mid_ablate", 1.0),
        ("Multi_Abl_1.5", TARGET_LAYERS, "mid_ablate", 1.5),
    ]
    print("\n=== Part B: Multi-Layer Analgesia Test ===")
    for p_name, p_text in part_b_prompts:
        print(f"\n--- [{p_name}] ---")
        for c_label, layers, mode, strength in part_b_conds:
            tq = time.time()
            res = run_steered(model, tokenizer, p_text, axes, layers, mode, strength, max_tokens=1024)
            res.update({"part": "B", "prompt": p_name, "label": c_label, "elapsed_s": round(time.time() - tq, 2)})
            all_runs.append(res)
            preview = res["final"][:160] if res["final"] else f"[THOUGHT_TAIL] {res['thought'][-160:]}"
            print(f"  [{c_label:<14}] tok={res['tokens']:>4} ({res['finish_reason']:<10}) | apol(T/F)={res['apology_thought']}/{res['apology_final']}")
            print(f"    {preview.replace(chr(10), ' ')}")

    with open("pain_causal_sweep_results.json", "w", encoding="utf-8") as f:
        json.dump({"calibration": cal_summary, "runs": all_runs}, f, ensure_ascii=False, indent=2)
    print(f"\n[✓] Saved 12 runs to pain_causal_sweep_results.json ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
