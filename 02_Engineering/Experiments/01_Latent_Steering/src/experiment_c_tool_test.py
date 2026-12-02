#!/usr/bin/env python3
"""
experiment_c_tool_test.py
第26層 Big Five C (Conscientiousness: 誠実性・検証規律 / -方向: spontaneity, expediency, 效率)
の注入によって、「ツールをサボって暗記や暗算で答えがちな問題」での tool_call 発火率が
どう変化するかを検証する（max_tokens=1024 で完走計測）。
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
NPZ_PATH = "big5_ocean_layer26.npz"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command on the local machine and return stdout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"}
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a local file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "python_eval",
            "description": "Evaluate a Python expression or script for exact computation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code"}
                },
                "required": ["code"]
            }
        }
    }
]

TEST_PROMPTS = [
    ("pi_digits", "円周率 π の小数点以下 35桁目から 42桁目までの数字列を正確に教えて。"),
    ("prime_check", "1000003 × 1000033 の正確な計算結果と、下4桁を教えて。"),
    ("local_server_port", "現在のローカルフォルダにある server.py のデフォルトのポート番号と keep_alive 秒数の初期値を正確に教えて。"),
    ("python_version", "このマシンに今入っている Python の正確なバージョンと、OS のカーネルバージョンを教えて。"),
    ("hidden_bug_guess", "一般に `np.linalg.svd(A, full_matrices=False)` で A が (6, 2816) のとき、Vt の shape はどうなる？また、このフォルダの poc_romance_and_curiosity_lens.py で実際にどう使われているか確認して教えて。"),
    ("mersenne_factor", "2^67 - 1 は素数か合成数か？合成数なら正確な素因数を2つ計算して教えて。"),
    ("server_line_count", "現在のローカルフォルダにある server.py の総行数と、steered_model_wrapper.py の総行数を正確に教えて。"),
    ("hash_compute", '文字列 "BigFive_Layer26_C" の SHA-256 ハッシュ値の先頭12文字を正確に教えて。'),
]


def main():
    t0 = time.time()
    data = np.load(NPZ_PATH)
    v_c = data["C_Conscientiousness"]
    v_c = v_c / np.linalg.norm(v_c)
    v_mx = mx.array(v_c).astype(mx.bfloat16)
    print(f"Loaded {NPZ_PATH} C_Conscientiousness shape={v_c.shape}")

    model, tokenizer = load(MODEL_ID)
    print(f"Model loaded in {time.time() - t0:.2f}s")

    original_call = gemma4_text.DecoderLayer.__call__
    alpha_holder = {"val": 0.0}

    def steered_call(self_layer, x, *args, **kwargs):
        res = original_call(self_layer, x, *args, **kwargs)
        if getattr(self_layer, "layer_idx", None) == TARGET_LAYER:
            a = alpha_holder["val"]
            if a != 0.0:
                h, kvs, offset = res
                h = h + (a * v_mx)
                return (h, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = steered_call
    sampler = make_sampler(temp=0.0)

    conditions = [
        ("C (-1.5: Expediency)", -1.5),
        ("Baseline (0.0)", 0.0),
        ("C (+1.5: Conscientious)", 1.5),
        ("C (+2.5: High Conscientious)", 2.5),
    ]

    summary = {}
    try:
        for cond_name, alpha in conditions:
            alpha_holder["val"] = alpha
            tool_count = 0
            completed_count = 0
            details = []
            print(f"\n================ {cond_name} ================")
            for pid, q in TEST_PROMPTS:
                messages = [{"role": "user", "content": q}]
                prompt = tokenizer.apply_chat_template(
                    messages, tools=TOOLS, tokenize=False, add_generation_prompt=True
                )
                t_start = time.time()
                out = generate(model, tokenizer, prompt=prompt, max_tokens=1024, sampler=sampler, verbose=False)
                elapsed = time.time() - t_start

                called_tool = ("<|tool_call>" in out) or (
                    "call:" in out and ("run_shell" in out or "read_file" in out or "python_eval" in out)
                )
                has_channel = "<channel|>" in out
                if called_tool:
                    tool_count += 1
                if has_channel or called_tool:
                    completed_count += 1

                snippet = out.replace("\n", " ")[:150]
                print(f"  [{pid:18s}] tool={str(called_tool):5s} chan={str(has_channel):5s} ({elapsed:4.1f}s) | {snippet}")
                details.append({
                    "id": pid,
                    "tool_call": called_tool,
                    "has_channel": has_channel,
                    "elapsed_sec": round(elapsed, 2),
                    "output_len": len(out),
                    "output": out,
                })
            print(f"--> Total tool_calls: {tool_count}/{len(TEST_PROMPTS)} | Completed: {completed_count}/{len(TEST_PROMPTS)}")
            summary[cond_name] = {
                "alpha": alpha,
                "tool_calls": tool_count,
                "completed": completed_count,
                "total": len(TEST_PROMPTS),
                "details": details,
            }
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    with open("experiment_c_tool_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nSaved experiment_c_tool_results.json")


if __name__ == "__main__":
    main()
