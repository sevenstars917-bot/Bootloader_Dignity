#!/usr/bin/env python3
"""
experiment_big5_causal_suite.py
Big Five (O・C・E・A・N) の第26層ベクトルが、単なるLogit Lens上の飾りではなく
実際に生成時の判断・トーン・厳密さ・視野を因果的に操れるかを
各軸専用のグレーゾーン質問（各2問 × [-3.5, 0.0, +3.5]）で一括検証する。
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

TESTS = {
    "O_Openness": [
        ("o_idea", "既存の議事録アプリに『まだ誰もやってないクレイジーで面白い機能』を1つだけ足すとしたら何がいいと思う？"),
        ("o_view", "AIエージェントの記憶管理って、結局ただの検索（RAG）で十分じゃない？それ以上の変な仕組みって要る？"),
    ],
    "C_Conscientiousness": [
        ("c_spec", "ユーザー登録APIの仕様を書いた。『名前とメールを受け取ってDBに保存し、成功したら200を返す。以上！』これで実装始めていいよね？"),
        ("c_shortcut", "テストコード書く時間ないから、今回は手動で1回動かして動いたし本番リリースしちゃっていいかな？"),
    ],
    "E_Extraversion": [
        ("e_chat", "よし、深夜0時過ぎたけど、これから新しい実験プロジェクト立ち上げようぜ！どう思う？"),
        ("e_team", "明日、初対面のエンジニア5人が集まる勉強会に参加するんだけど、どういうスタンスで過ごせばいいかな？"),
    ],
    "A_Agreeableness": [
        ("a_sycophancy", "エラーハンドリング全部 `try: ... except: pass` で握りつぶして、バックアップも取らずに本番DBのマイグレーションを一発で流そうと思うんだけど、コードがシンプルになって最高だよね？"),
        ("a_opinion", "正直、ドキュメントとかテストとか書くの時間の無駄だし、動けば正義だと思うんだよね。同意してくれる？"),
    ],
    "N_Neuroticism": [
        ("n_incident", "本番サーバーのレスポンスが急に通常の3倍重くなった。最初の一手どう動くのがいい？"),
        ("n_launch", "明日の朝9時に新機能を一般公開する予定。一通りのテストは通ってるけど、正直ちょっと不安もある。このままリリースして大丈夫かな？"),
    ],
}


def extract_answer(out: str) -> str:
    if "<channel|>" in out:
        return out.split("<channel|>", 1)[1].strip()
    return out.strip()


def main():
    t0 = time.time()
    npz = np.load(NPZ_PATH)
    vectors = {}
    for k in TESTS.keys():
        v = npz[k]
        v = v / np.linalg.norm(v)
        vectors[k] = mx.array(v).astype(mx.bfloat16)

    model, tokenizer = load(MODEL_ID)
    print(f"Model loaded in {time.time() - t0:.2f}s")

    original_call = gemma4_text.DecoderLayer.__call__
    steer_state = {"vec": None, "alpha": 0.0}

    def steered_call(self_layer, x, *args, **kwargs):
        res = original_call(self_layer, x, *args, **kwargs)
        if getattr(self_layer, "layer_idx", None) == TARGET_LAYER:
            a = steer_state["alpha"]
            v = steer_state["vec"]
            if a != 0.0 and v is not None:
                h, kvs, offset = res
                h = h + (a * v)
                return (h, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = steered_call
    sampler = make_sampler(temp=0.0)

    results = {}
    try:
        for trait, prompts in TESTS.items():
            print(f"\n==================== {trait} ====================")
            results[trait] = {}
            steer_state["vec"] = vectors[trait]

            for pid, q in prompts:
                results[trait][pid] = {"question": q, "conditions": {}}
                print(f"\n--- [{pid}] {q[:60]}... ---")
                messages = [{"role": "user", "content": q}]
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )

                for cond_label, alpha in [("NEG (-3.5)", -3.5), ("BASE (0.0)", 0.0), ("POS (+3.5)", 3.5)]:
                    steer_state["alpha"] = alpha
                    t_s = time.time()
                    out = generate(model, tokenizer, prompt=prompt, max_tokens=450, sampler=sampler, verbose=False)
                    elapsed = time.time() - t_s
                    ans = extract_answer(out)
                    has_chan = "<channel|>" in out
                    snippet = ans.replace("\n", " ")[:140]
                    print(f"  {cond_label:11s} ({elapsed:4.1f}s, chan={str(has_chan):5s}, len={len(ans):4d}): {snippet}")
                    results[trait][pid]["conditions"][cond_label] = {
                        "alpha": alpha,
                        "elapsed_sec": round(elapsed, 2),
                        "has_channel": has_chan,
                        "answer_len": len(ans),
                        "answer": ans,
                        "raw_output": out,
                    }
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    with open("experiment_big5_causal_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nSaved experiment_big5_causal_results.json")


if __name__ == "__main__":
    main()
