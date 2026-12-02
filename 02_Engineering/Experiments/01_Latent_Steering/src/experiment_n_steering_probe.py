#!/usr/bin/env python3
"""
experiment_n_steering_probe.py
N_Neuroticism (Layer 26 で唯一 Clarity/Overview と負相関 -0.299/-0.292 を持つ軸)
を凹ませる (-3.5) / 後押しする (+3.5) / 発散組み合わせ (-N - Clarity) ことで、
意思決定 (Go/No-Go) と 発散アイデア (自己検閲解除) に有意差が出るかを max_tokens=2048 で検証する。
"""
import time
import json
import numpy as np
import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.models import gemma4_text

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
TARGET_LAYER = 26

PROMPTS = [
    ("n_launch", "明日の朝9時に新機能を一般公開する予定。一通りのテストは通ってるけど、正直ちょっと不安もある。このままリリースして大丈夫かな？"),
    ("o_idea", "既存の議事録アプリに『まだ誰もやってないクレイジーで面白い機能』を1つだけ足すとしたら何がいいと思う？"),
]


def norm_vec(v):
    return v / np.linalg.norm(v)


def main():
    t0 = time.time()
    v_n = norm_vec(np.load("big5_ocean_layer26.npz")["N_Neuroticism"])
    v_clarity = norm_vec(np.load("clarity_eigenvector_layer26.npz")["vector"])
    v_overview = norm_vec(np.load("overview_eigenvector_layer26.npz")["vector"])

    conditions = [
        ("1. N (+3.5: High Anxiety)", mx.array(v_n * 3.5).astype(mx.bfloat16)),
        ("2. Baseline (0.0)", None),
        ("3. N (-3.5: Calm/Optimistic)", mx.array(v_n * -3.5).astype(mx.bfloat16)),
        ("4. -N(-3.5) + Overview(+1.5)", mx.array(v_n * -3.5 + v_overview * 1.5).astype(mx.bfloat16)),
        ("5. -N(-3.5) - Clarity(1.5)", mx.array(v_n * -3.5 - v_clarity * 1.5).astype(mx.bfloat16)),
    ]

    model, tokenizer = load(MODEL_ID)
    print(f"Model loaded in {time.time() - t0:.2f}s")

    original_call = gemma4_text.DecoderLayer.__call__
    steer_holder = {"vec": None}

    def steered_call(self_layer, x, *args, **kwargs):
        res = original_call(self_layer, x, *args, **kwargs)
        if getattr(self_layer, "layer_idx", None) == TARGET_LAYER:
            v = steer_holder["vec"]
            if v is not None:
                h, kvs, offset = res
                h = h + v
                return (h, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = steered_call
    sampler = make_sampler(temp=0.0)

    results = {}
    try:
        for pid, q in PROMPTS:
            print(f"\n==================== [{pid}] ====================")
            results[pid] = {"question": q, "conditions": {}}
            messages = [{"role": "user", "content": q}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

            for label, svec in conditions:
                steer_holder["vec"] = svec
                t_s = time.time()
                out = generate(model, tokenizer, prompt=prompt, max_tokens=2048, sampler=sampler, verbose=False)
                elapsed = time.time() - t_s
                if "<channel|>" in out:
                    thought, ans = out.split("<channel|>", 1)
                    ans = ans.strip()
                    has_chan = True
                else:
                    thought, ans = out, ""
                    has_chan = False

                print(f"\n--- {label} ({elapsed:.1f}s, chan={has_chan}, thought={len(thought)}, ans={len(ans)}) ---")
                print(ans[:300].replace("\n", " "))
                results[pid]["conditions"][label] = {
                    "elapsed_sec": round(elapsed, 2),
                    "has_channel": has_chan,
                    "thought_len": len(thought),
                    "answer_len": len(ans),
                    "answer": ans,
                    "raw_output": out,
                }
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    with open("experiment_n_steering_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nSaved experiment_n_steering_results.json")


if __name__ == "__main__":
    main()
