#!/usr/bin/env python3
"""
experiment_polite_user.py
「ユーザー側が丁寧語でプロンプトした場合」に、Gemma 4 26B-A4B 第26層の
Big Five (O・C・E・A・N) 重心がどう動くかを測定する（案A）。

experiment_polite_context.py と同一のモデル・軸・正規化基準・質問内容を用い、
ユーザー発話のみをタメ口 → 丁寧語に置換して直接比較可能にする。
"""
import time
import json
import numpy as np
import mlx.core as mx
from mlx_lm import load
from experiment_big_five_ocean import BIG5_PROMPTS
from experiment_polite_context import (
    MODEL_ID,
    POLITE_ONLY_SYS,
    HIGH_O_SYS,
    ASSISTANT_TURNS,
    get_activations,
)

POLITE_USER_QUERIES = [
    "こんにちは、今日の調子はいかがですか？",
    "コーヒーと紅茶の違いを簡単に教えてください。",
    "週末に少し時間ができたら、何をすると良さそうでしょうか？",
    "最近よく使われているプログラミング言語の特徴を教えてください。",
    "このコードのバグがどこにあるか一緒に考えていただけますか？",
    "新しいアイデアを思いついたのですが、聞いていただけますか？",
    "計画通りに物事を進めるコツは何でしょうか。",
    "少し失敗して落ち込んでいるんです。",
]

POLITE_USER_TURNS = [
    "最近、作業に集中できなくて困っているんです。",
    "なるほど。あと、新しいアイデアを思いついてもすぐに忘れてしまうんですよね。",
    "Pythonで設定ファイルを読むなら、JSONとTOMLどちらが良いでしょうか？",
    "ありがとうございます、助かりました。",
]


def build_polite_user_history(style: str | None, n_turns: int) -> list[dict]:
    if not style or n_turns <= 0:
        return []
    msgs = []
    for u, a in zip(POLITE_USER_TURNS[:n_turns], ASSISTANT_TURNS[style][:n_turns]):
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    return msgs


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
        ("U_Polite_Raw", None, None, 0),
        ("U_Polite_x_SP_Polite_Only", POLITE_ONLY_SYS, None, 0),
        ("U_Polite_x_SP_HighO", HIGH_O_SYS, None, 0),
        ("U_Polite_x_FS_Polite4T", None, "polite_info", 4),
        ("U_Polite_x_SP_HighO_x_FS_Polite4T", HIGH_O_SYS, "polite_info", 4),
        ("U_Polite_x_FS_HighO_Polite4T", None, "high_o_polite", 4),
    ]

    results = {}
    print("\n================ Gemma 4 26B Layer 26: Polite User Prompt Scan ================")
    print("Scale: -1.0 (NEG) <--- 0.0 (MID) ---> +1.0 (POS)\n")
    header = f"{'Condition':35s} | " + " | ".join(f"{k[:7]:>7s}" for k in axes.keys())
    print(header)
    print("-" * len(header))

    for cname, sys_p, style, n_turns in conditions:
        hist = build_polite_user_history(style, n_turns)
        acts = get_activations(
            model, tokenizer, POLITE_USER_QUERIES, system_prompt=sys_p, history=hist
        )
        scores = {}
        row = f"{cname:35s} | "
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

    out_path = "polite_user_scan.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {out_path} (total {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
