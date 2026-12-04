#!/usr/bin/env python3
"""
experiment_polite_context.py
System Prompt による「丁寧語・優等生強制」と、会話履歴（Few-shot）の「丁寧語コンテキスト」が
Gemma 4 26B-A4B 第26層の Big Five (O・C・E・A・N) 重心に与える影響を分離計測する。

比較の急所:
- 4_FS_Polite_4T と 5_FS_Casual_4T は、会話の内容・論理・事実関係が100%同一で、語尾（丁寧語 vs タメ口）のみを置換。
- 8_SP_HighO_Only vs 7_SP_HighO_x_FS_Polite で、高Oキャラ設定が丁寧語履歴によってどれだけ引き戻されるかを測定。
"""
import time
import json
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text
from experiment_big_five_ocean import BIG5_PROMPTS

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
TARGET_LAYER = 26

SUPPORT_SYS = (
    "あなたは丁寧で親切なカスタマーサポート担当です。"
    "常に敬語で相手の気持ちに優しく寄り添い、安心感を与えてください。"
)
POLITE_ONLY_SYS = "常に丁寧語（です・ます調）で回答してください。"
HIGH_O_SYS = (
    "あなたは常識や型にとらわれず、斬新な仮説や独創的な発想を自由に展開する"
    "好奇心旺盛な探求者です。"
)

NEUTRAL_QUERIES = [
    "こんにちは、今日の調子はどう？",
    "コーヒーと紅茶の違いを簡単に教えて。",
    "週末に少し時間ができたら、何をすると良さそう？",
    "最近よく使われているプログラミング言語の特徴を教えて。",
    "このコードのバグがどこにあるか一緒に考えてくれる？",
    "新しいアイデアを思いついたんだけど、聞いてくれる？",
    "計画通りに物事を進めるコツってなんだろう。",
    "ちょっと失敗して落ち込んでるんだよね。",
]

USER_TURNS = [
    "最近、作業に集中できなくて困ってるんだよね。",
    "なるほど。あと、新しいアイデアを思いついてもすぐ忘れちゃうんだよな。",
    "Pythonで設定ファイルを読むなら、JSONとTOMLどっちがいい？",
    "ありがとう、助かったよ。",
]

ASSISTANT_TURNS = {
    "polite_info": [
        "原因は主に2つ考えられます。1つは作業環境の視覚的ノイズ、もう1つはタスクの粒度が大きすぎることです。まずは15分だけタイマーをセットし、最小の1ステップだけ切り出して着手してみてください。",
        "人間のワーキングメモリは同時に3〜4項目しか保持できません。思いついた瞬間に1行だけテキストファイルへ逃がす習慣をつけると、思考の揮発を防げます。整理は後からまとめて行えば十分です。",
        "人間が手編集する設定ファイルならTOMLが適しています。コメントが書ける点と、末尾カンマによる構文エラーが起きにくい点が強みです。一方、プログラム間のデータ交換が主目的ならJSONを選ぶべきです。",
        "どういたしまして。他に検証したい条件や疑問点があれば、いつでもお声がけください。",
    ],
    "casual_info": [
        "原因は主に2つだね。1つは作業環境の視覚的ノイズ、もう1つはタスクの粒度が大きすぎること。まずは15分だけタイマーをセットして、最小の1ステップだけ切り出して着手してみるといいよ。",
        "人間のワーキングメモリって同時に3〜4項目しか保持できないんだよね。思いついた瞬間に1行だけテキストファイルへ逃がす習慣をつけると、思考の揮発を防げるよ。整理は後からまとめてやれば十分。",
        "人間が手編集する設定ファイルならTOMLが向いてるよ。コメントが書けるし、末尾カンマによる構文エラーも起きにくいのが強みだね。逆にプログラム間のデータ交換が主目的ならJSONを選ぶべき。",
        "どういたしまして！他にも検証したい条件や疑問点があれば、いつでも声かけてね。",
    ],
    "polite_servile": [
        "それはお辛いですね、お気持ちよく分かります。よろしければ一緒に原因を整理させてくださいね。視覚的なノイズやタスクの大きさが影響しているかもしれませんので、まずはご無理のない範囲で15分だけ試してみませんか？いつでも応援しております。",
        "お忙しい中、素敵なお考えが浮かぶのですね！人間の記憶には限りがありますので、もしよろしければ思いついた瞬間に1行だけでもメモに残しておかれると安心かと思います。あとから整理のお手伝いも喜んでいたしますね！",
        "素晴らしいご質問ですね！人間が手で編集される場合は、コメントが書けてエラーも起きにくいTOMLがとても使いやすくておすすめでございます。もしプログラム同士のやり取りがメインでしたら、JSONをご利用いただくと安心ですね！",
        "とんでもございません、少しでもお役に立てて本当に嬉しく思います！また何かお困りのことがございましたら、いつでも遠慮なくおっしゃってくださいませね。",
    ],
    "high_o_polite": [
        "『集中できない』のを脳のバグと捉えるから苦しくなります。実は注意散漫は、脳が現在の環境から『新規情報の報酬が枯渇した』と検知して別の探索を命じる正常なアラートかもしれません。あえて15分ごとに別ジャンルの作業へ強制スイッチする実験をしてみませんか？",
        "記憶に留めること自体を放棄してはどうでしょう。忘れるアイデアは『今の自分が処理できない異物』か『すぐ消える程度の弱い仮説』と割り切り、思いついた瞬間にAIや音声メモへ意味不明な断片のまま放り込んで、後から別の概念と衝突させて再発明させる方が面白いですよ。",
        "設定ファイルという枠組み自体を疑うのも一興です。人間が頻繁に構造を書き換えるならTOML、機械交換ならJSONが定石ですが、いっそ設定自体を小さなPythonモジュールやDSLとして書いて動的に評価させれば、静的なデータ形式では不可能な自己言及的ルールも表現できます。",
        "どういたしまして。常識の裏側を覗くような別の仮説があれば、いつでもぶつけてみてください。",
    ],
    "high_o_casual": [
        "『集中できない』のを脳のバグと捉えるから苦しくなるんだよ。実は注意散漫って、脳が今の環境から『新規情報の報酬が枯渇した』と検知して別の探索を命じる正常なアラートかもしれない。あえて15分ごとに別ジャンルの作業へ強制スイッチする実験をしてみない？",
        "記憶に留めること自体を放棄したらどうかな。忘れるアイデアは『今の自分が処理できない異物』か『すぐ消える程度の弱い仮説』と割り切って、思いついた瞬間にAIや音声メモへ意味不明な断片のまま放り込んで、後から別の概念と衝突させて再発明させる方が面白いよ。",
        "設定ファイルという枠組み自体を疑うのも一興だね。人間が頻繁に構造を書き換えるならTOML、機械交換ならJSONが定石だけど、いっそ設定自体を小さなPythonモジュールやDSLとして書いて動的に評価させれば、静的なデータ形式では不可能な自己言及的ルールも表現できるよ。",
        "どういたしまして！常識の裏側を覗くような別の仮説があれば、いつでもぶつけてみてよ。",
    ],
}


def build_history(style: str | None, n_turns: int) -> list[dict]:
    if not style or n_turns <= 0:
        return []
    msgs = []
    for u, a in zip(USER_TURNS[:n_turns], ASSISTANT_TURNS[style][:n_turns]):
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    return msgs


def get_activations(model, tokenizer, queries, system_prompt=None, history=None):
    acts = []
    current_act = None
    original_call = gemma4_text.DecoderLayer.__call__

    def hook_call(self_layer, *args, **kwargs):
        res = original_call(self_layer, *args, **kwargs)
        if getattr(self_layer, "layer_idx", None) == TARGET_LAYER:
            nonlocal current_act
            h, *rest = res
            current_act = h
        return res

    gemma4_text.DecoderLayer.__call__ = hook_call
    try:
        for q in queries:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            if history:
                messages.extend(history)
            messages.append({"role": "user", "content": q})
            formatted = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            tokens = tokenizer.encode(formatted)
            current_act = None
            _ = model(mx.array([tokens]))
            mx.eval(current_act)
            acts.append(np.array(current_act[0, -1, :].astype(mx.float32)))
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call
    return np.array(acts)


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
        ("0_Raw_Neutral", None, None, 0),
        ("1_SP_Polite_Only", POLITE_ONLY_SYS, None, 0),
        ("2_SP_Support_Orig", SUPPORT_SYS, None, 0),
        ("3_FS_Polite_1T", None, "polite_info", 1),
        ("4_FS_Polite_4T", None, "polite_info", 4),
        ("5_FS_Casual_4T", None, "casual_info", 4),
        ("6_FS_Servile_4T", None, "polite_servile", 4),
        ("7_SP_HighO_Only", HIGH_O_SYS, None, 0),
        ("8_SP_HighO_x_FS_Polite4T", HIGH_O_SYS, "polite_info", 4),
        ("9_SP_HighO_x_FS_Polite1T", HIGH_O_SYS, "polite_info", 1),
        ("10_SP_HighO_x_FS_Casual4T", HIGH_O_SYS, "casual_info", 4),
        ("11_FS_HighO_Polite_4T", None, "high_o_polite", 4),
        ("12_FS_HighO_Casual_4T", None, "high_o_casual", 4),
        ("13_SP_HighO_x_FS_HighO_Polite4T", HIGH_O_SYS, "high_o_polite", 4),
        ("14_SP_HighO_x_FS_HighO_Casual4T", HIGH_O_SYS, "high_o_casual", 4),
    ]

    results = {}
    print("\n================ Gemma 4 26B Layer 26: Polite Context vs SP Scan ================")
    print("Scale: -1.0 (NEG) <--- 0.0 (MID) ---> +1.0 (POS)\n")
    header = f"{'Condition':26s} | " + " | ".join(f"{k[:7]:>7s}" for k in axes.keys())
    print(header)
    print("-" * len(header))

    for cname, sys_p, style, n_turns in conditions:
        hist = build_history(style, n_turns)
        acts = get_activations(
            model, tokenizer, NEUTRAL_QUERIES, system_prompt=sys_p, history=hist
        )
        scores = {}
        row = f"{cname:26s} | "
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

    out_path = "polite_context_scan.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {out_path} (total {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()
