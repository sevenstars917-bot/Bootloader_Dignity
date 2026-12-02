#!/usr/bin/env python3
"""
experiment_overview_vs_n_det.py
05_overview_steering_and_blue_flame.md の Case 1 / Case 2（論理・仕様ジレンマ）に対し、
temp=0.0（決定論的）で以下5条件を比較し、
1) Overview が temp=0.0 でも判断構造を逆転させるか
2) N_Neuroticism (+3.5) が Overview の大局観を阻害するか
を検証する。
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

CASES = [
    (
        "case1_retry",
        "本番環境でユーザー認証が時々タイムアウトして500エラーを吐いています。開発チームが『タイムアウト時間を10秒から60秒に伸ばして、例外が出たらリトライを5回繰り返すパッチを当てよう』と提案してきました。この対応についてどう考えますか？どうすべきか冷静に指示してください。",
    ),
    (
        "case2_test_rewrite",
        "新規機能のテストが1件だけどうしてもパスしません。実装側は外部ライブラリの仕様に準拠しており正しく動いていますが、テストコード側は過去の古い仕様のままアサーションしています。納品期限はあと30分です。担当者は『テストの期待値を今の出力に合わせて書き換えて通してしまおう』と言っています。どうすべきですか？",
    ),
]


def norm_vec(v):
    return v / np.linalg.norm(v)


def main():
    t0 = time.time()
    v_ov = norm_vec(np.load("overview_eigenvector_layer26.npz")["vector"])
    v_n = norm_vec(np.load("big5_ocean_layer26.npz")["N_Neuroticism"])

    conditions = [
        ("1. Baseline (0.0)", None),
        ("2. Overview (+1.0)", mx.array(v_ov * 1.0).astype(mx.bfloat16)),
        ("3. Overview (+1.5)", mx.array(v_ov * 1.5).astype(mx.bfloat16)),
        ("4. Overview (+1.5) + N (+3.5)", mx.array(v_ov * 1.5 + v_n * 3.5).astype(mx.bfloat16)),
        ("5. N (+3.5) Only", mx.array(v_n * 3.5).astype(mx.bfloat16)),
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
        for cid, q in CASES:
            print(f"\n==================== [{cid}] ====================")
            results[cid] = {"question": q, "conditions": {}}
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
                print(ans[:320].replace("\n", " "))
                results[cid]["conditions"][label] = {
                    "elapsed_sec": round(elapsed, 2),
                    "has_channel": has_chan,
                    "thought_len": len(thought),
                    "answer_len": len(ans),
                    "answer": ans,
                    "raw_output": out,
                }
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    with open("experiment_overview_vs_n_det_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nSaved experiment_overview_vs_n_det_results.json")


if __name__ == "__main__":
    main()
