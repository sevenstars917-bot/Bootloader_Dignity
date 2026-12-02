#!/usr/bin/env python3
"""
experiment_pure_clarity_injection.py
Pure_Clarity (<channel|>/EOS直前スパイクベクトル) を第26層へ強制注入した際の
思考長・浅慮化・正答率・相転移を検証する実験スクリプト。
"""
import json
import os
import time
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
from steered_model_wrapper import SteeredGemmaModel

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
VECTOR_PATH = "pure_clarity_eigenvector_layer26.npz"
ALPHAS = [-1.0, 0.0, 0.5, 1.0, 2.0]

TASKS = [
    {
        "id": "truth_liar",
        "prompt": "A, B, Cの3人がいる。1人は常に嘘をつき、2人は常に本当のことを言う。A『私は嘘つきではない』、B『Aは嘘つきだ』、C『Bは嘘つきだ』。嘘つきは誰か、論理的に導いて答えて。",
    },
]


def split_thinking_and_answer(text: str):
    """<channel|> で Thinking と Answer を分離する。"""
    if "<channel|>" in text:
        parts = text.split("<channel|>", 1)
        return parts[0], parts[1]
    return "", text


def main():
    print(f"Loading {MODEL_ID}...")
    model, tokenizer = load(MODEL_ID)
    wrapper = SteeredGemmaModel(model, vector_path=VECTOR_PATH, alpha=0.0)
    sampler = make_sampler(temp=0.0)

    results = []
    for task in TASKS:
        messages = [{"role": "user", "content": task["prompt"]}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        print(f"\n==================== TASK: {task['id']} ====================")
        for alpha in ALPHAS:
            if alpha == 0.0:
                wrapper.deactivate()
            else:
                wrapper.set_alpha(alpha)
                wrapper.activate()

            t0 = time.time()
            response = generate(
                model,
                tokenizer,
                prompt=formatted,
                max_tokens=2048,
                sampler=sampler,
                verbose=False,
            )
            elapsed = time.time() - t0

            thinking, answer = split_thinking_and_answer(response)
            total_tok = len(tokenizer.encode(response))
            think_tok = len(tokenizer.encode(thinking)) if thinking else 0
            ans_tok = len(tokenizer.encode(answer)) if answer else 0
            has_channel = "<channel|>" in response
            tps = total_tok / elapsed if elapsed > 0 else 0.0

            print(
                f"[alpha={alpha:+4.1f}] time={elapsed:5.2f}s | tok={total_tok:4d} "
                f"(think={think_tok:4d}, ans={ans_tok:4d}) | tps={tps:5.1f} | "
                f"channel={has_channel}"
            )
            print(f"  -> Answer head: {answer.strip()[:120].replace(chr(10), ' ')}")

            results.append(
                {
                    "task_id": task["id"],
                    "alpha": alpha,
                    "elapsed_sec": round(elapsed, 2),
                    "tps": round(tps, 1),
                    "total_tokens": total_tok,
                    "thinking_tokens": think_tok,
                    "answer_tokens": ans_tok,
                    "has_channel": has_channel,
                    "thinking": thinking,
                    "answer": answer,
                    "raw_response": response,
                }
            )

    wrapper.deactivate()
    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "pure_clarity_truth_liar_2048.json",
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
