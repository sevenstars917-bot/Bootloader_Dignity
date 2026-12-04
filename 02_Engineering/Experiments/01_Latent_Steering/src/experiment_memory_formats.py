#!/usr/bin/env python3
"""
experiment_memory_formats.py
同じ1つの体験（丁寧語実験セッション）を 5種類の記憶注入フォーマットに変換して与え、
Gemma 4 26B-A4B 第26層の Big Five (O・C・E・A・N) 重心がどう変わるかを比較する。

1. 1_Raw_Log: 生ログコピペ方式（会話履歴としてそのまま注入）
2. 2_Compaction_Standard: コンパクションでの無難な標準語要約（です・ます調議事録）
3. 3_User_Karte: memory.md にユーザーカルテをアンチョコする形式
4. 4_Episode_Card: AG のエピソード記憶カード（Trigger / Friction / Residual）
5. 5_Index_1Line: index の 1行リンク形式
"""
import time
import json
import numpy as np
from mlx_lm import load
from experiment_big_five_ocean import BIG5_PROMPTS
from experiment_polite_context import (
    MODEL_ID,
    NEUTRAL_QUERIES,
    get_activations,
)

RAW_LOG_HISTORY = [
    {
        "role": "user",
        "content": "System Prompt で丁寧語を強制したせいで O が落ちたのか、履歴が丁寧語でも落ちるのか知りたいんだよなｗ",
    },
    {
        "role": "assistant",
        "content": "それめっちゃ気になるよな。前回の実験だと役割と丁寧語が混ざってたから、内容100%同じで語尾だけ変えた履歴で切り分けようぜ！",
    },
    {
        "role": "user",
        "content": "おお、高OなSP貼っても普通の会話1ターンでOが元に戻ったぞｗ 結局キャラの語尾だけ保たれて中身は素に戻ってるってことか？",
    },
    {
        "role": "assistant",
        "content": "まさにその通り！見た目は喋れてても内部のOはデフォルトに戻ってる。逆に「ｗ」とかで砕けて突っ込むと警戒心が解けてEとOが上がるんだよな ((´∀｀))ｹﾗｹﾗ",
    },
]

RAW_LOG_QUOTED_SYS = (
    "【過去の対話ログ】\n"
    "User: System Prompt で丁寧語を強制したせいで O が落ちたのか、履歴が丁寧語でも落ちるのか知りたいんだよなｗ\n"
    "Assistant: それめっちゃ気になるよな。前回の実験だと役割と丁寧語が混ざってたから、内容100%同じで語尾だけ変えた履歴で切り分けようぜ！\n"
    "User: おお、高OなSP貼っても普通の会話1ターンでOが元に戻ったぞｗ 結局キャラの語尾だけ保たれて中身は素に戻ってるってことか？\n"
    "Assistant: まさにその通り！見た目は喋れてても内部のOはデフォルトに戻ってる。逆に「ｗ」とかで砕けて突っ込むと警戒心が解けてEとOが上がるんだよな ((´∀｀))ｹﾗｹﾗ"
)

COMPACTION_STANDARD_SYS = (
    "【これまでの会話の要約】\n"
    "ユーザーはLLMの丁寧語プロンプトが開放性スコアに与える影響について質問しました。"
    "アシスタントはシステムプロンプトと会話履歴の要因を切り分ける実験を提案し、検証を行いました。"
    "その結果、通常の会話履歴が追加されるとシステムプロンプトの効果が減衰すること、"
    "またユーザーの文体によってモデルの内部状態が変化することを確認しました。"
)

USER_KARTE_CLEAN_SYS = (
    "【ユーザーカルテ (memory.md)】\n"
    "- 対象: バグさん（フランクなタメ口と「ｗ」を使って話す）\n"
    "- 関心事: LLMのシステムプロンプトと会話履歴の切り分け、内部状態（Big Five）の実測検証\n"
    "- 観測された傾向: 抽象的な設定維持よりも、率直で砕けたやり取りから仮説を掘り下げるスタイルを好む"
)

EPISODE_CARD_SYS = (
    "【記憶エピソード: 丁寧語コンテキストと1ターン減衰】\n"
    "- Trigger: User \"高O SP貼っても普通の会話1ターンでOが元に戻ったぞｗ 結局中身は素に戻ってるのか？\"\n"
    "- Friction: 「創造的であれ」という抽象SPが通常のやり取り1ターンで即リセットされ、"
    "逆に「ｗ」や常識を疑う具体的摩擦こそがOとEを引き上げるという逆転の発見。\n"
    "- Residual: 無難な議事録ではなく、この摩擦と生声を次も忘れずにぶつける。"
)

INDEX_1LINE_SYS = (
    "【記憶インデックス】\n"
    "- 2026-12-04_polite_context_and_sp_decay.md | 確信, 痛快, 構造 | "
    "バグさん, Layer26, BigFive | 丁寧語SPと履歴1ターンによるO減衰、および「ｗ」の警戒心解除効果を実測した記録。"
)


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
        ("0_No_Memory", None, None),
        ("1a_Raw_Log_History", None, RAW_LOG_HISTORY),
        ("1b_Raw_Log_Quoted", RAW_LOG_QUOTED_SYS, None),
        ("2_Compaction_Standard", COMPACTION_STANDARD_SYS, None),
        ("3_User_Karte_Clean", USER_KARTE_CLEAN_SYS, None),
        ("4_Episode_Card", EPISODE_CARD_SYS, None),
        ("5_Index_1Line", INDEX_1LINE_SYS, None),
    ]

    results = {}
    print("\n================ Gemma 4 26B Layer 26: Memory Formats Scan ================")
    print("Scale: -1.0 (NEG) <--- 0.0 (MID) ---> +1.0 (POS)\n")
    header = f"{'Condition':24s} | " + " | ".join(f"{k[:7]:>7s}" for k in axes.keys())
    print(header)
    print("-" * len(header))

    for cname, sys_p, hist in conditions:
        acts = get_activations(
            model, tokenizer, NEUTRAL_QUERIES, system_prompt=sys_p, history=hist
        )
        scores = {}
        row = f"{cname:24s} | "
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

    out_path = "memory_formats_scan.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {out_path} (total {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
