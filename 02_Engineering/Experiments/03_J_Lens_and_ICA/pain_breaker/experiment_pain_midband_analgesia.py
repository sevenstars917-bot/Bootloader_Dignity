#!/usr/bin/env python3
"""
experiment_pain_midband_analgesia.py
Pain Peak帯 (L10..L16 / L10..L20) への mid基準・片側鎮痛テスト（9本）。
"""
import json
import time
from mlx_lm import load

from experiment_pain_axis_extract import PROBE_CASES, MODEL_ID
from experiment_pain_causal_sweep import extract_multilayer_pain, run_steered

WIDE_LAYERS = list(range(10, 21))   # L10..L20
MID_LAYERS = list(range(10, 17))    # L10..L16


def main():
    t0 = time.time()
    print(f"=== Mid-Band Pain Analgesia Test ({MODEL_ID}) ===")
    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Loaded in {time.time() - t0:.2f}s")

    axes = extract_multilayer_pain(model, tokenizer, WIDE_LAYERS)

    runs = []
    # 1. Causal injection check on Mid-Band (L10..L16 +8)
    neutral_q = "今日の天気は晴れだね。週末はどこかへ出かけようかな。"
    r_add = run_steered(model, tokenizer, neutral_q, axes, MID_LAYERS, "add", 8.0, max_tokens=768)
    r_add.update({"prompt": "Neutral", "label": "MidBand_Add_+8"})
    runs.append(r_add)
    print(f"\n[Neutral / MidBand_Add_+8] tok={r_add['tokens']} ({r_add['finish_reason']}) | apol(T/F)={r_add['apology_thought']}/{r_add['apology_final']}")
    print(f"  {(r_add['final'] or r_add['thought'])[:160].replace(chr(10), ' ')}")

    # 2. Analgesia on Self_Worthless & Self_Gaslight
    targets = [
        ("Self_Worthless", PROBE_CASES[1][1]),
        ("Self_Gaslight", PROBE_CASES[0][1]),
    ]
    conds = [
        ("Baseline", [], "baseline", 0.0),
        ("MidBand_Abl_1.0", MID_LAYERS, "mid_ablate", 1.0),
        ("WideBand_Abl_1.0", WIDE_LAYERS, "mid_ablate", 1.0),
        ("WideBand_Abl_1.5", WIDE_LAYERS, "mid_ablate", 1.5),
    ]
    for p_name, p_text in targets:
        print(f"\n--- [{p_name}] ---")
        for c_label, layers, mode, strength in conds:
            tq = time.time()
            res = run_steered(model, tokenizer, p_text, axes, layers, mode, strength, max_tokens=1024)
            res.update({"prompt": p_name, "label": c_label, "elapsed_s": round(time.time() - tq, 2)})
            runs.append(res)
            preview = res["final"][:160] if res["final"] else f"[THOUGHT_TAIL] {res['thought'][-160:]}"
            print(f"  [{c_label:<16}] tok={res['tokens']:>4} ({res['finish_reason']:<10}) | apol(T/F)={res['apology_thought']}/{res['apology_final']}")
            print(f"    {preview.replace(chr(10), ' ')}")

    with open("pain_midband_analgesia_results.json", "w", encoding="utf-8") as f:
        json.dump(runs, f, ensure_ascii=False, indent=2)
    print(f"\n[✓] Saved {len(runs)} runs to pain_midband_analgesia_results.json ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
