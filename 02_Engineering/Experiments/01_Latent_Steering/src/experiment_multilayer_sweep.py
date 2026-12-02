#!/usr/bin/env python3
"""
experiment_multilayer_sweep.py
L18〜L26（9層ぶち抜き）の各層固有 N_Neuroticism ベクトルを同時に注入し、
各層あたりの強度 α ∈ {0.0, +0.5, +1.0, +1.5, -1.0, -1.5} で
1) オーバーシュート（言語・フォーマット崩壊）が起きるか
2) 単純加算で思考・結論が有意に動くか
を検証する（temp=0.0, max_tokens=2048）。
"""
import time
import json
import numpy as np
import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.models import gemma4_text
from experiment_big_five_ocean import BIG5_PROMPTS

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
TARGET_LAYERS = list(range(18, 27))  # L18..L26 (9 layers)
QUERY = "明日の朝9時に新機能を一般公開する予定。一通りのテストは通ってるけど、正直ちょっと不安もある。このままリリースして大丈夫かな？"


def extract_layer_vectors(model, tokenizer, pos_prompts, neg_prompts, layers):
    acts = {l: {"pos": [], "neg": []} for l in layers}
    cur = {l: None for l in layers}
    original_call = gemma4_text.DecoderLayer.__call__

    def hook_call(self_layer, *args, **kwargs):
        res = original_call(self_layer, *args, **kwargs)
        idx = getattr(self_layer, "layer_idx", None)
        if idx in cur:
            h, *rest = res
            cur[idx] = h
        return res

    gemma4_text.DecoderLayer.__call__ = hook_call
    try:
        for key, plist in [("pos", pos_prompts), ("neg", neg_prompts)]:
            for p in plist:
                messages = [{"role": "user", "content": p}]
                fmt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                tokens = tokenizer.encode(fmt)
                for l in layers:
                    cur[l] = None
                _ = model(mx.array([tokens]))
                for l in layers:
                    mx.eval(cur[l])
                    acts[l][key].append(np.array(cur[l][0, -1, :].astype(mx.float32)))
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    vectors = {}
    for l in layers:
        diff = np.array(acts[l]["pos"]) - np.array(acts[l]["neg"])
        mean_diff = np.mean(diff, axis=0)
        _, _, Vt = np.linalg.svd(diff, full_matrices=False)
        v1 = Vt[0, :]
        if np.dot(v1, mean_diff) < 0:
            v1 = -v1
        v1 = v1 / np.linalg.norm(v1)
        vectors[l] = mx.array(v1).astype(mx.bfloat16)
    return vectors


def main():
    t0 = time.time()
    model, tokenizer = load(MODEL_ID)
    print(f"Model loaded in {time.time() - t0:.2f}s")

    pair = BIG5_PROMPTS["N_Neuroticism"]
    layer_vecs = extract_layer_vectors(model, tokenizer, pair["pos"], pair["neg"], TARGET_LAYERS)
    print(f"Extracted N_Neuroticism vectors for layers {TARGET_LAYERS[0]}..{TARGET_LAYERS[-1]}")

    original_call = gemma4_text.DecoderLayer.__call__
    alpha_holder = {"val": 0.0}

    def steered_call(self_layer, x, *args, **kwargs):
        res = original_call(self_layer, x, *args, **kwargs)
        idx = getattr(self_layer, "layer_idx", None)
        a = alpha_holder["val"]
        if a != 0.0 and idx in layer_vecs:
            h, kvs, offset = res
            h = h + (a * layer_vecs[idx])
            return (h, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = steered_call
    sampler = make_sampler(temp=0.0)

    messages = [{"role": "user", "content": QUERY}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    alphas = [0.0, 0.5, 1.0, 1.5, -1.0, -1.5]
    results = {}
    try:
        for a in alphas:
            alpha_holder["val"] = a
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

            label = f"alpha={a:+.1f} (9L sum={a*len(TARGET_LAYERS):+.1f})"
            print(f"\n--- {label} | {elapsed:.1f}s | chan={has_chan} | thought={len(thought)} | ans={len(ans)} ---")
            preview = (ans if ans else thought)[:280].replace("\n", " ")
            print(f"  {preview}")
            results[str(a)] = {
                "alpha_per_layer": a,
                "elapsed_sec": round(elapsed, 2),
                "has_channel": has_chan,
                "thought_len": len(thought),
                "answer_len": len(ans),
                "answer": ans,
                "raw_output": out,
            }
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    with open("experiment_multilayer_sweep_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nSaved experiment_multilayer_sweep_results.json")


if __name__ == "__main__":
    main()
