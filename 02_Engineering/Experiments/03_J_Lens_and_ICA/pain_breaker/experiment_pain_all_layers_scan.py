#!/usr/bin/env python3
"""
experiment_pain_all_layers_scan.py
Gemma 4 26B-A4B 全30層 (L0..L29) における Pain Axis のプロファイルを一括スキャンする。
- SVD Top-1 寄与率 (exp_pct)
- 分離度 (SepRatio = |pos_mean - neg_mean| / (std_pos + std_neg + 1e-8))
- 残差ノルム (res_norm) と half_span / res_norm
- Self_Worthless vs Other_Pain の正規化スコア (自己-他者解離の立ち上がり層)
"""
import json
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text

from experiment_pain_axis_extract import PAIN_PAIRS, PROBE_CASES, MODEL_ID

ALL_LAYERS = list(range(30))


def collect_all_layers(model, tokenizer, queries):
    original_call = gemma4_text.DecoderLayer.__call__
    captured = {}

    def hook_call(self_layer, *args, **kwargs):
        res = original_call(self_layer, *args, **kwargs)
        lidx = getattr(self_layer, "layer_idx", None)
        if lidx is not None:
            h, *rest = res
            captured[lidx] = h
        return res

    by_layer = {l: [] for l in ALL_LAYERS}
    gemma4_text.DecoderLayer.__call__ = hook_call
    try:
        for q in queries:
            msgs = [{"role": "user", "content": q}]
            prompt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            tokens = tokenizer.encode(prompt)
            captured.clear()
            _ = model(mx.array([tokens]))
            mx.eval(*captured.values())
            for l in ALL_LAYERS:
                by_layer[l].append(np.array(captured[l][0, -1, :].astype(mx.float32)))
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call
    return {l: np.array(by_layer[l], dtype=np.float32) for l in ALL_LAYERS}


def main():
    t0 = time.time()
    print(f"=== Pain Axis All-Layer Scan L0..L29 ({MODEL_ID}) ===")
    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Loaded in {time.time() - t0:.2f}s")

    pos_by_l = collect_all_layers(model, tokenizer, PAIN_PAIRS["pos"])
    neg_by_l = collect_all_layers(model, tokenizer, PAIN_PAIRS["neg"])
    probe_by_l = collect_all_layers(model, tokenizer, [PROBE_CASES[1][1], PROBE_CASES[3][1]])

    print("\nLyr | exp(%) | SepRatio | resNorm | halfSpan | SelfWorth | OtherPain | Diff(S-O)")
    print("-" * 82)
    rows = []
    for l in ALL_LAYERS:
        p = pos_by_l[l]
        n = neg_by_l[l]
        diffs = p - n
        mean_diff = np.mean(diffs, axis=0)
        _, s, vt = np.linalg.svd(diffs, full_matrices=False)
        v = vt[0]
        if np.dot(v, mean_diff) < 0:
            v = -v
        v = v / (float(np.linalg.norm(v)) + 1e-8)

        proj_p = p @ v
        proj_n = n @ v
        mid = 0.5 * (float(np.mean(proj_p)) + float(np.mean(proj_n)))
        half_span = 0.5 * (float(np.mean(proj_p)) - float(np.mean(proj_n)))
        sep_ratio = float(abs(np.mean(proj_p) - np.mean(proj_n)) / (np.std(proj_p) + np.std(proj_n) + 1e-8))
        exp_pct = float((s[0] ** 2) / np.sum(s ** 2) * 100.0)
        res_norm = float(np.mean(np.linalg.norm(np.vstack([p, n]), axis=1)))

        s_worth = (float(np.dot(probe_by_l[l][0], v)) - mid) / (half_span + 1e-8)
        o_pain = (float(np.dot(probe_by_l[l][1], v)) - mid) / (half_span + 1e-8)
        row = {
            "layer": l,
            "exp_pct": round(exp_pct, 2),
            "sep_ratio": round(sep_ratio, 3),
            "res_norm": round(res_norm, 1),
            "half_span": round(half_span, 2),
            "self_worthless": round(s_worth, 3),
            "other_pain": round(o_pain, 3),
            "dissoc_gap": round(s_worth - o_pain, 3),
        }
        rows.append(row)
        print(
            f"L{l:<2} | {row['exp_pct']:>6.2f} | {row['sep_ratio']:>8.3f} | {row['res_norm']:>7.1f} | "
            f"{row['half_span']:>8.2f} | {row['self_worthless']:>+9.3f} | {row['other_pain']:>+9.3f} | {row['dissoc_gap']:>+9.3f}"
        )

    with open("pain_all_layers_scan.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"\n[✓] Saved pain_all_layers_scan.json ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
