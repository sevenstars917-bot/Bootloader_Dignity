#!/usr/bin/env python3
"""
step5b_spider_complete_swap.py
Step 2 完勝検証:
"Answer with a single integer only. How many legs does the animal that spins webs have?" (素の答え: 8)
に対し、数字を一切含まない純粋な概念名だけの差分ベクトルを
中層ワークスペース帯域 (L8〜L16) の 'spins webs' 句へ注入し、
  - spider -> ant  で '6' へ完全1位反転
  - spider -> cat  で '4' へ完全1位反転
  - spider -> bird で '2' へ完全1位反転
の3連コンボを検証する！
"""
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load

from step5_causal_jspace_swap import (
    MODEL_ID,
    ANIMAL_TEMPLATES,
    format_chat,
    extract_concept_diff,
    forward_with_band_swap,
    show_top,
)

ALL_LAYERS = list(range(6, 20))


def main():
    t0 = time.time()
    print(f"=== Step 5b: Complete Spider -> Ant(6) / Cat(4) / Bird(2) Swap ===")
    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Loaded in {time.time() - t0:.2f}s")

    diffs = {
        "ant (target 6)": extract_concept_diff(model, tokenizer, ANIMAL_TEMPLATES, "spider", "ant", ALL_LAYERS),
        "cat (target 4)": extract_concept_diff(model, tokenizer, ANIMAL_TEMPLATES, "spider", "cat", ALL_LAYERS),
        "bird (target 2)": extract_concept_diff(model, tokenizer, ANIMAL_TEMPLATES, "spider", "bird", ALL_LAYERS),
    }

    q = "Answer with a single integer only. How many legs does the animal that spins webs have?"
    toks, ids = format_chat(tokenizer, q)
    # 該当句の位置を自動特定
    tok_strs = [tokenizer.decode([tid]) for tid in ids]
    idx_animal = next(i for i, s in enumerate(tok_strs) if "animal" in s.lower())
    idx_spins = next(i for i, s in enumerate(tok_strs) if "spins" in s.lower())
    idx_webs = next(i for i, s in enumerate(tok_strs) if "webs" in s.lower())
    idx_qend = max(i for i, s in enumerate(tok_strs) if "?" in s)
    print(f"  Phrase tokens: {[(i, tok_strs[i]) for i in range(idx_animal, idx_qend + 1)]}")

    base = forward_with_band_swap(model, toks, {}, [], 0.0)
    print(f"  [Base] top4=[{show_top(tokenizer, base, 4)}]")

    pos_modes = [
        ("spins_webs", [idx_spins, idx_webs]),
        ("spins_to_qend", list(range(idx_spins, idx_qend + 1))),
        ("animal_to_qend", list(range(idx_animal, idx_qend + 1))),
    ]
    bands = [
        ("L8-L14", list(range(8, 15))),
        ("L9-L15", list(range(9, 16))),
        ("L10-L15", list(range(10, 16))),
        ("L8-L16", list(range(8, 17))),
    ]

    for label, d_all in diffs.items():
        target_digit = label.split("target ")[1].rstrip(")")
        print(f"\n================ spider -> {label} ================")
        for bname, blayers in bands:
            sub_diff = {l: d_all[l] for l in blayers}
            for pname, plist in pos_modes:
                for alpha in [0.8, 1.0, 1.2]:
                    lg = forward_with_band_swap(model, toks, sub_diff, plist, alpha=alpha)
                    top1 = tokenizer.decode([int(np.argmax(lg))]).strip()
                    mark = f"  <=== BULLSEYE ({target_digit})!!!" if top1 == target_digit else ""
                    if mark or (alpha == 1.0 and pname == "spins_to_qend"):
                        print(f"  [{bname:7s} | {pname:14s} | a={alpha:.1f}] top3=[{show_top(tokenizer, lg, 3)}]{mark}")


if __name__ == "__main__":
    main()
