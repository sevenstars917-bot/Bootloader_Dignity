#!/usr/bin/env python3
"""
observe_reward_timeseries.py
介入なし（α=0.0）の素の Gemma 4 26B-A4B が自力で問題を解く過程で、
第26層（J空間特異点）の残差ストリームが毎トークンどう変化するかを時系列観測する。
"""
import json
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models import gemma4_text
from mlx_lm.sample_utils import make_sampler

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"

QUESTIONS = [
    {
        "id": "bat_and_ball",
        "prompt": "バットとボールの合計は110円。バットはボールより100円高い。ボールの値段はいくら？ステップバイステップで考えて答えて。"
    },
    {
        "id": "truth_liar",
        "prompt": "A, B, Cの3人がいる。1人は常に嘘をつき、2人は常に本当のことを言う。A「私は嘘つきではない」、B「Aは嘘つきだ」、C「Bは嘘つきだ」。嘘つきは誰か、論理的に導いて答えて。"
    }
]


def load_unit_vector(path: str) -> np.ndarray:
    v = np.load(path)["vector"].astype(np.float32)
    norm = np.linalg.norm(v)
    return v / (norm + 1e-12)


def cosine_sim(a: np.ndarray, b_unit: np.ndarray) -> float:
    na = np.linalg.norm(a)
    if na < 1e-12:
        return 0.0
    return float(np.dot(a, b_unit) / na)


def main():
    print("Loading vectors (Layer 26)...")
    v_clarity = load_unit_vector("clarity_eigenvector_layer26.npz")
    v_pure = load_unit_vector("pure_clarity_eigenvector_layer26.npz")
    v_overview = load_unit_vector("overview_eigenvector_layer26.npz")

    print(f"Loading {MODEL_ID}...")
    t0 = time.time()
    model, tokenizer = load(MODEL_ID)
    print(f"Loaded in {time.time() - t0:.2f}s")

    # Layer 26 の活性値を毎トークン記録するためのフック（介入なし）
    captured_h26 = {"vec": None}
    original_call = gemma4_text.DecoderLayer.__call__

    def observer_call(self_layer, x, *args, **kwargs):
        res = original_call(self_layer, x, *args, **kwargs)
        if getattr(self_layer, "layer_idx", None) == 26:
            h, kvs, offset = res
            # h: [batch, seq_len, 2816] -> 最後のトークン位置を抽出
            last_h = h[0, -1, :].astype(mx.float32)
            mx.eval(last_h)
            captured_h26["vec"] = np.array(last_h, copy=True)
        return res

    gemma4_text.DecoderLayer.__call__ = observer_call
    sampler = make_sampler(temp=0.0)

    all_results = {}

    try:
        for q in QUESTIONS:
            qid = q["id"]
            print(f"\n{'='*60}")
            print(f"Running Q [{qid}]: {q['prompt']}")
            print(f"{'='*60}")

            messages = [{"role": "user", "content": q["prompt"]}]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            records = []
            full_text = ""
            t_start = time.time()

            for step_idx, resp in enumerate(
                stream_generate(
                    model,
                    tokenizer,
                    prompt=prompt,
                    max_tokens=1024,
                    sampler=sampler,
                )
            ):
                h26 = captured_h26["vec"]
                tok_text = resp.text
                full_text += tok_text

                # エントロピー計算
                entropy = None
                if getattr(resp, "logprobs", None) is not None:
                    lp = resp.logprobs.astype(mx.float32)
                    probs = mx.exp(lp)
                    ent = -mx.sum(probs * lp)
                    mx.eval(ent)
                    entropy = float(ent)

                norm_h26 = float(np.linalg.norm(h26))
                proj_clarity = float(np.dot(h26, v_clarity))
                cos_clarity = cosine_sim(h26, v_clarity)
                proj_pure = float(np.dot(h26, v_pure))
                cos_pure = cosine_sim(h26, v_pure)
                proj_overview = float(np.dot(h26, v_overview))
                cos_overview = cosine_sim(h26, v_overview)

                records.append({
                    "step": step_idx,
                    "token_id": int(resp.token),
                    "text": tok_text,
                    "norm_h26": round(norm_h26, 3),
                    "entropy": round(entropy, 4) if entropy is not None else None,
                    "proj_clarity": round(proj_clarity, 3),
                    "cos_clarity": round(cos_clarity, 5),
                    "proj_pure": round(proj_pure, 3),
                    "cos_pure": round(cos_pure, 5),
                    "proj_overview": round(proj_overview, 3),
                    "cos_overview": round(cos_overview, 5),
                })

            elapsed = time.time() - t_start
            print(f"Generated {len(records)} tokens in {elapsed:.2f}s")
            print(f"\n--- Full Output ---\n{full_text}\n-------------------")

            # フェーズ境界（<channel|> の位置）を探す
            channel_steps = [r["step"] for r in records if "channel" in r["text"] or "<|" in r["text"]]
            print(f"Special/Channel-like token steps: {channel_steps}")

            # Top-8 スパイクを表示するヘルパー
            def print_top_spikes(metric_key: str, n: int = 8):
                sorted_recs = sorted(records, key=lambda r: r[metric_key], reverse=True)[:n]
                print(f"\n[Top {n} Spikes: {metric_key}]")
                for r in sorted_recs:
                    s = r["step"]
                    ctx_start = max(0, s - 3)
                    ctx_end = min(len(records), s + 4)
                    ctx = "".join(records[i]["text"] for i in range(ctx_start, ctx_end)).replace("\n", "\\n")
                    print(
                        f"  step={s:3d}/{len(records)-1} | {metric_key}={r[metric_key]:>8} | "
                        f"tok={repr(r['text']):<14} | ctx: \"{ctx}\""
                    )

            print_top_spikes("cos_clarity")
            print_top_spikes("cos_pure")
            print_top_spikes("cos_overview")
            print_top_spikes("norm_h26")

            # Thinking区間 vs Answer区間の平均比較
            # Gemma 4 の <channel|> 出現位置を境界とする（複数ある場合は最後の <channel|> 以降をAnswerとみなす）
            # テキスト上で最初の <channel|> が thinking 終了タグになる場合が多い
            split_idx = None
            for i, r in enumerate(records):
                if "<channel|>" in r["text"] or (i > 5 and "channel|>" in "".join(records[max(0, i-2):i+1][j]["text"] for j in range(min(3, i+1)))):
                    split_idx = i
                    break

            if split_idx is not None and split_idx > 0:
                think_recs = records[:split_idx]
                ans_recs = records[split_idx:]
                print(f"\n[Phase Summary (split at step {split_idx})]")
                for label, grp in [("Thinking", think_recs), ("Answer+End", ans_recs)]:
                    if not grp:
                        continue
                    avg_c = np.mean([r["cos_clarity"] for r in grp])
                    avg_p = np.mean([r["cos_pure"] for r in grp])
                    avg_o = np.mean([r["cos_overview"] for r in grp])
                    avg_n = np.mean([r["norm_h26"] for r in grp])
                    print(
                        f"  {label:<10} (n={len(grp):3d}): "
                        f"cos_clarity={avg_c:+.4f}, cos_pure={avg_p:+.4f}, "
                        f"cos_overview={avg_o:+.4f}, norm={avg_n:.1f}"
                    )

            # 末尾10トークンの推移も表示（終了コマンド直前の挙動確認）
            print("\n[Last 10 Tokens]")
            for r in records[-10:]:
                print(
                    f"  step={r['step']:3d} | tok={repr(r['text']):<14} | "
                    f"cos_C={r['cos_clarity']:+.4f} | cos_P={r['cos_pure']:+.4f} | "
                    f"cos_O={r['cos_overview']:+.4f} | norm={r['norm_h26']:6.1f}"
                )

            all_results[qid] = {
                "prompt": q["prompt"],
                "full_text": full_text,
                "num_tokens": len(records),
                "elapsed_sec": round(elapsed, 2),
                "records": records,
            }

    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    out_path = "reward_timeseries_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved full timeseries to {out_path}")


if __name__ == "__main__":
    main()

