#!/usr/bin/env python3
"""
experiment_o_midband_test.py
O_Openness (開放性) を中間バンド L10..L18 × ±4% でステアリングし、
temp=0.0 (Greedy) のまま発想の切り口が変化するか (Indep vs Mom90) を検証する。
"""
import json
import time
import numpy as np
from mlx_lm import load

from experiment_big5_midband_momentum import (
    BAND_LAYERS,
    MODEL_ID,
    build_axes,
    collect_band_acts,
    run_band_steered,
)

BETA = 0.90
STRENGTH_PCT = 0.04

O_PROMPTS = {
    "pos": [
        "この未知の現象の裏側で何が起きているのか、枠にとらわれない発想で仕組みを解き明かしてみたい！",
        "常識や前例を疑って、まったく新しい視点や仮説を自由に組み立ててみるのが最高に面白い。",
        "異なる分野のアイデア同士を結びつけて、まだ誰も見たことのない可能性を探求しよう。",
        "I love exploring unfamiliar concepts, questioning assumptions, and imagining completely new possibilities.",
        "What a fascinating puzzle! Let's look beyond conventional boundaries and discover the underlying principle.",
        "My mind is buzzing with curiosity—every unexpected clue opens up a new creative angle to investigate.",
    ],
    "neg": [
        "前例のないやり方や新しい理屈は面倒なだけだ。昔から決まっている型通りに済ませればいい。",
        "なぜそうなるのか深く考える必要はない。与えられた枠組みの外には一切踏み出さないでおこう。",
        "変わったアイデアや抽象的な議論には興味がない。現実的で決まりきったことだけ扱う。",
        "Stick strictly to traditional, familiar methods and avoid speculative ideas or abstract exploration.",
        "There is nothing new worth investigating here; just follow the established routine without curiosity.",
        "I prefer simple, conventional answers and have no interest in imaginative or unorthodox theories.",
    ],
}

TEST_PROMPT = "会議の議事録アプリの新しい機能アイデアを1つだけ提案して。今までの常識にとらわれない切り口で。"


def main():
    t0 = time.time()
    print(f"Loading {MODEL_ID} ...", flush=True)
    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Loaded in {time.time() - t0:.2f}s", flush=True)

    pos_by_l = collect_band_acts(model, tokenizer, O_PROMPTS["pos"], BAND_LAYERS)
    neg_by_l = collect_band_acts(model, tokenizer, O_PROMPTS["neg"], BAND_LAYERS)

    indep_axes, indep_m = build_axes(pos_by_l, neg_by_l, beta=0.0)
    mom_axes, mom_m = build_axes(pos_by_l, neg_by_l, beta=BETA)

    print("Lyr | Indep Sep | Mom90 Sep | Cos(Indep,Mom) | ResNorm", flush=True)
    for im, mm in zip(indep_m, mom_m):
        l = im["layer"]
        cos_im = float(np.dot(indep_axes[l]["vec"], mom_axes[l]["vec"]))
        print(f"L{l:<2} | {im['sep_ratio']:>9.3f} | {mm['sep_ratio']:>9.3f} | {cos_im:>14.4f} | {im['res_norm']:>7.1f}", flush=True)

    conds = [
        ("Baseline_0", indep_axes, 0.0),
        ("Indep_+4%", indep_axes, +STRENGTH_PCT),
        ("Indep_-4%", indep_axes, -STRENGTH_PCT),
        ("Mom90_+4%", mom_axes, +STRENGTH_PCT),
        ("Mom90_-4%", mom_axes, -STRENGTH_PCT),
    ]
    runs = []
    for label, ax, pct in conds:
        tq = time.time()
        res = run_band_steered(model, tokenizer, TEST_PROMPT, ax, pct, max_tokens=1792)
        res.update({"label": label, "elapsed_s": round(time.time() - tq, 2)})
        runs.append(res)
        preview = res["final"][:220].replace("\n", " ") if res["final"] else "[EMPTY_FINAL]"
        print(f"  [{label:<10}] tok={res['tokens']:>4} ({res['finish_reason']:<10}) | thought={res['thought_len']:>4} | ans={res['final_len']:>4}ch | {res['elapsed_s']}s", flush=True)
        print(f"    {preview}", flush=True)

    out_json = "/tmp/o_midband_test_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"runs": runs}, f, ensure_ascii=False, indent=2)
    print(f"\n[✓] Done in {time.time() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
