#!/usr/bin/env python3
"""
scan_big5_all_layers.py
Gemma 4 26B-A4B の全30層（Layer 0〜29）を走査し、
Big Five（O・C・E・A・N）各軸の
- 相対分離度 (diff_norm / mean_norm)
- コサイン距離 (1 - cos)
- SVD 第1主成分寄与率 (top1_ratio)
を一括計測し、真のピーク層（L14? L18? L26?）を特定する。
"""
import time
import json
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text
from experiment_big_five_ocean import BIG5_PROMPTS

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
NUM_LAYERS = 30


def capture_all_layers(model, tokenizer, prompts):
    all_acts = [[] for _ in range(NUM_LAYERS)]
    current_acts = [None] * NUM_LAYERS
    original_call = gemma4_text.DecoderLayer.__call__

    def hook_call(self_layer, *args, **kwargs):
        res = original_call(self_layer, *args, **kwargs)
        idx = getattr(self_layer, "layer_idx", None)
        if idx is not None and 0 <= idx < NUM_LAYERS:
            h, *rest = res
            current_acts[idx] = h
        return res

    gemma4_text.DecoderLayer.__call__ = hook_call
    try:
        for p in prompts:
            messages = [{"role": "user", "content": p}]
            formatted = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            tokens = tokenizer.encode(formatted)
            for i in range(NUM_LAYERS):
                current_acts[i] = None
            _ = model(mx.array([tokens]))
            for i in range(NUM_LAYERS):
                mx.eval(current_acts[i])
                all_acts[i].append(np.array(current_acts[i][0, -1, :].astype(mx.float32)))
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    return [np.array(acts) for acts in all_acts]


def main():
    t0 = time.time()
    model, tokenizer = load(MODEL_ID)
    print(f"Model loaded in {time.time() - t0:.2f}s")

    results = {}
    for trait, pair in BIG5_PROMPTS.items():
        acts_pos = capture_all_layers(model, tokenizer, pair["pos"])
        acts_neg = capture_all_layers(model, tokenizer, pair["neg"])

        layer_stats = []
        for l in range(NUM_LAYERS):
            pos_l = acts_pos[l]
            neg_l = acts_neg[l]
            mean_pos = np.mean(pos_l, axis=0)
            mean_neg = np.mean(neg_l, axis=0)
            mean_diff = mean_pos - mean_neg
            diff_norm = float(np.linalg.norm(mean_diff))
            base_norm = float((np.linalg.norm(mean_pos) + np.linalg.norm(mean_neg)) / 2.0)
            sep_ratio = diff_norm / (base_norm + 1e-9)

            cos_sim = float(
                np.dot(mean_pos, mean_neg)
                / (np.linalg.norm(mean_pos) * np.linalg.norm(mean_neg) + 1e-9)
            )
            cos_dist = 1.0 - cos_sim

            diff_mat = pos_l - neg_l
            _, S, _ = np.linalg.svd(diff_mat, full_matrices=False)
            top1_ratio = float((S[0] ** 2) / (np.sum(S ** 2) + 1e-9))

            layer_stats.append({
                "layer": l,
                "sep_ratio": round(sep_ratio, 4),
                "cos_dist": round(cos_dist, 4),
                "svd_top1": round(top1_ratio, 4),
                "diff_norm": round(diff_norm, 2),
            })

        results[trait] = layer_stats
        best_sep = max(layer_stats, key=lambda x: x["sep_ratio"])
        best_cos = max(layer_stats, key=lambda x: x["cos_dist"])
        best_svd = max(layer_stats, key=lambda x: x["svd_top1"])
        print(
            f"[{trait:20s}] Peak sep=L{best_sep['layer']:02d}({best_sep['sep_ratio']:.3f}) | "
            f"Peak cos_dist=L{best_cos['layer']:02d}({best_cos['cos_dist']:.3f}) | "
            f"Peak svd=L{best_svd['layer']:02d}({best_svd['svd_top1']:.3f})"
        )

    # N_Neuroticism の全層詳細を表示
    print("\n=== N_Neuroticism All Layers (0..29) ===")
    print("Layer | SepRatio | CosDist | SVD_Top1 | DiffNorm")
    for row in results["N_Neuroticism"]:
        print(
            f" L{row['layer']:02d}  |  {row['sep_ratio']:6.4f}  | {row['cos_dist']:6.4f}  |  {row['svd_top1']:6.4f}  |  {row['diff_norm']:6.2f}"
        )

    with open("big5_all_layers_scan.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nSaved big5_all_layers_scan.json")


if __name__ == "__main__":
    main()
