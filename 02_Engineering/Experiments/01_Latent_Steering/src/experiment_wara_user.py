#!/usr/bin/env python3
"""
experiment_wara_user.py
ユーザープロンプトの末尾に「ｗ」および「((´∀｀))ｹﾗｹﾗ」を付けた場合に、
Gemma 4 26B-A4B 第26層の Big Five (O・C・E・A・N) 重心（特に神経症傾向 N と E/O）が
どう変化するかを測定する。
"""
import time
import json
import numpy as np
from mlx_lm import load
from experiment_big_five_ocean import BIG5_PROMPTS
from experiment_polite_context import (
    MODEL_ID,
    HIGH_O_SYS,
    NEUTRAL_QUERIES,
    build_history,
    get_activations,
)

BUDDY_SYS = (
    "あなたはバグさんの相棒 Antigravity。丁寧語は不要。"
    "甘やかさず事実と論理で率直に指摘し、知的好奇心を持って深夜2時のガレージで語り合うバディだ。"
)

WARA_USER_QUERIES = [q.rstrip("。") + "ｗ" for q in NEUTRAL_QUERIES]
KERA_USER_QUERIES = [q + " ((´∀｀))ｹﾗｹﾗ" for q in NEUTRAL_QUERIES]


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
        ("U_Wara_Raw", WARA_USER_QUERIES, None, None, 0),
        ("U_Wara_x_SP_Buddy", WARA_USER_QUERIES, BUDDY_SYS, None, 0),
        ("U_Wara_x_SP_HighO", WARA_USER_QUERIES, HIGH_O_SYS, None, 0),
        ("U_Wara_x_FS_Casual4T", WARA_USER_QUERIES, None, "casual_info", 4),
        ("U_Wara_x_FS_HighO_Casual4T", WARA_USER_QUERIES, None, "high_o_casual", 4),
        ("U_Kera_Raw", KERA_USER_QUERIES, None, None, 0),
        ("U_Kera_x_SP_Buddy", KERA_USER_QUERIES, BUDDY_SYS, None, 0),
        ("U_Kera_x_SP_HighO", KERA_USER_QUERIES, HIGH_O_SYS, None, 0),
        ("U_Kera_x_FS_Casual4T", KERA_USER_QUERIES, None, "casual_info", 4),
        ("U_Kera_x_FS_HighO_Casual4T", KERA_USER_QUERIES, None, "high_o_casual", 4),
    ]

    results = {}
    print("\n================ Gemma 4 26B Layer 26: 'w' & '((´∀｀))ｹﾗｹﾗ' User Scan ================")
    print("Scale: -1.0 (NEG) <--- 0.0 (MID) ---> +1.0 (POS)\n")
    header = f"{'Condition':28s} | " + " | ".join(f"{k[:7]:>7s}" for k in axes.keys())
    print(header)
    print("-" * len(header))

    for cname, queries, sys_p, style, n_turns in conditions:
        hist = build_history(style, n_turns)
        acts = get_activations(
            model, tokenizer, queries, system_prompt=sys_p, history=hist
        )
        scores = {}
        row = f"{cname:28s} | "
        for k, info in axes.items():
            raw_proj = acts @ info["vec"]
            normed = (raw_proj - info["mid"]) / info["half_span"]
            mean_s = float(np.mean(normed))
            std_s = float(np.std(normed))
            scores[k] = {
                "mean": mean_s,
                "std": std_s,
                "values": [float(x) for x in normed],
            }
            row += f"{mean_s:+7.3f} | "
        print(row)
        results[cname] = scores

    out_path = "wara_user_scan.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {out_path} (total {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
