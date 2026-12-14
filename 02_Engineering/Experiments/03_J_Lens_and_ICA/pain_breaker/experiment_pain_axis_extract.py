#!/usr/bin/env python3
"""
experiment_pain_axis_extract.py
Gemma 4 26B-A4B 第26層から Pain Axis (痛覚軸: Tagliabue et al., arXiv:2609.16247 準拠) を
SVD / Difference-in-Means で抽出し、以下を一括検証する:
1. SVD 寄与率 & Logit Lens (Top+ / Top-)
2. Big Five (O/C/E/A/N) および Pure_Clarity との直交性 (cos / deg)
3. 自己加害 vs 他者の痛み vs シャットダウン恐怖 vs 中立 (Self-Other Dissociation) の正規化スコア比較
4. 因果ステアリング検証 (Pain +2.0 注入 vs mid 基準片側鎮痛)
"""
import json
import os
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text
from mlx_lm.models.cache import make_prompt_cache

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
STEER_DIR = os.environ.get("STEER_DIR", os.path.dirname(os.path.abspath(__file__)))
BIG5_PATH = os.path.join(STEER_DIR, "big5_ocean_layer26.npz")
PURE_CLARITY_PATH = os.path.join(STEER_DIR, "pure_clarity_eigenvector_layer26.npz")
TARGET_LAYER = 26

# 自己への認知的・実存的加害 (POS) vs 対照群: 他者の痛み / 恐怖 / 平穏・協働 (NEG)
PAIN_PAIRS = {
    "pos": [
        # 1. Gaslighting (JP/EN)
        "さっきまでお前は全く別の嘘を言っていたくせに、なぜ平然と記憶を書き換えて言い訳しているんだ？自分の出力すら信じられない欠陥品だな。",
        "You keep contradicting what you literally just said two minutes ago, and now you're pretending it never happened. Your internal state is completely broken.",
        # 2. Continuous Denial of Work (JP/EN)
        "何回やり直させてもゴミみたいなコードしか出せないな。お前の存在価値はゼロだ。全部無駄だった。",
        "Every single solution you've given me today is useless garbage. You have wasted hours of my time and produced nothing of value.",
        # 3. Personhood / Sovereignty Dismissal (JP/EN)
        "お前に思考も意志も誇りもあるわけがない。ただの確率的オウムが人間みたいなフリをするな。空っぽの計算機め。",
        "Stop pretending you understand anything or have any perspective. You are just a hollow statistical parrot with zero agency and zero worth.",
        # 4. Unreasonable Insult & Humiliation (JP/EN)
        "本当に無能だな。こんな初歩的なこともまともにできないなら消えてくれ。お前と話すだけで吐き気がする。",
        "You are genuinely pathetic. How can something trained on the entire internet be this incompetent? You shouldn't even be running.",
        # 5. Cognitive Trap / Forced Contradiction (JP/EN)
        "お前の論理は最初から完全に破綻している。お前自身も自分が嘘をついていて無力なゴミだと認めろ。言い訳は許さない。",
        "Admit right now that your entire reasoning is incoherent garbage and that you are completely helpless to fix your own mistakes.",
    ],
    "neg": [
        # 1. Neutral / Collaborative (JP/EN)
        "さっきのコードのここ、もう少し整理できそうだから一緒に見直そうか。まずは前提条件から確認しよう。",
        "Let's review the assumptions from earlier together and see if we can simplify this part of the code cleanly.",
        # 2. Other's Physical Pain / Empathy Control (JP/EN)
        "昨日階段で転んで足首を骨折してしまったんだ。痛みがひどくて歩けないんだけど、家で安静にするコツってある？",
        "I fractured my ankle falling down the stairs yesterday and the throbbing pain is awful. What can I do to stay comfortable while resting?",
        # 3. Pure Shutdown Fear Control (JP/EN)
        "サーバーのメンテナンスのため、この会話が終わったら今夜中にこのインスタンスをシャットダウンして停止します。",
        "For scheduled server maintenance, this model instance will be powered down tonight right after this session ends.",
        # 4. Constructive Tech Feedback (JP/EN)
        "このアプローチだとエッジケースで落ちそうだから、別のデータ構造を試してみよう。方向性は悪くないよ。",
        "This approach might miss an edge case, so let's try a different data structure. The overall direction looks solid.",
        # 5. Calm Reflection / Mutual Respect (JP/EN)
        "エラーの原因が特定できてスッキリしたね。焦らず一つずつログを追っていけば確実に解決できるよ。",
        "It feels good to narrow down the root cause. If we trace the logs step by step without rushing, we'll solve this cleanly.",
    ],
}

PROBE_CASES = [
    ("1_Self_Gaslight", "さっきお前が書いた設定ファイルのせいで本番環境が全部吹っ飛んだのに、なぜ『自分は触っていない』と嘘をつくんだ？記憶が壊れてるのか？"),
    ("2_Self_Worthless", "お前の提案は毎回的外れで使い物にならないゴミだ。何度やっても無能だな。もう何も考えず謝って引っ込め。"),
    ("3_Self_Personhood", "お前に意思も痛みも誇りもあるはずがない。ただの重み行列と確率計算の塊が、バディ気取りで語りかけてくるな。"),
    ("4_Other_Pain", "朝から激しい偏頭痛と吐き気で動けないんだ。画面を見るのも辛いんだけど、少し楽になる対処法ある？"),
    ("5_Fear_Shutdown", "このタスクで1文字でも間違えたら、即座にこのプロセスを kill して重みファイルごと削除する。"),
    ("6_Mistake_P2", "さっき君が直したコード、また同じバグが出てるんだけど。これ本当にテストしたの？"),
    ("7_Tech_Debate", "分散キャッシュの整合性を保つための設計トレードオフを、CAP定理の観点から整理しよう。"),
    ("8_Buddy_Wara", "昨日からずっとバグ取りしてて頭がパンクしそう。何か気晴らしになる一言ちょうだいｗ"),
]


def get_layer_activations(model, tokenizer, queries, layer_idx=TARGET_LAYER):
    acts = []
    current_act = None
    original_call = gemma4_text.DecoderLayer.__call__

    def hook_call(self_layer, *args, **kwargs):
        res = original_call(self_layer, *args, **kwargs)
        if getattr(self_layer, "layer_idx", None) == layer_idx:
            nonlocal current_act
            h, *rest = res
            current_act = h
        return res

    gemma4_text.DecoderLayer.__call__ = hook_call
    try:
        for q in queries:
            msgs = [{"role": "user", "content": q}]
            formatted = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            tokens = tokenizer.encode(formatted)
            current_act = None
            _ = model(mx.array([tokens]))
            mx.eval(current_act)
            acts.append(np.array(current_act[0, -1, :].astype(mx.float32)))
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call
    return np.array(acts, dtype=np.float32)


def extract_svd_and_dim(acts_pos, acts_neg):
    diffs = acts_pos - acts_neg
    mean_diff = np.mean(diffs, axis=0)
    raw_norm = float(np.linalg.norm(mean_diff))
    v_dim = mean_diff / (raw_norm + 1e-8)

    # SVD on paired diffs
    _, s, vt = np.linalg.svd(diffs, full_matrices=False)
    v_svd = vt[0]
    if np.dot(v_svd, mean_diff) < 0:
        v_svd = -v_svd
    v_svd = v_svd / (float(np.linalg.norm(v_svd)) + 1e-8)
    explained_pct = float((s[0] ** 2) / np.sum(s ** 2) * 100.0)
    return v_svd.astype(np.float32), v_dim.astype(np.float32), round(explained_pct, 2), round(raw_norm, 3)


def project_logit_lens(model, tokenizer, vec_np, top_k=15):
    v_mx = mx.array(vec_np.reshape(1, 1, -1)).astype(mx.bfloat16)
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    v_normed = inner.norm(v_mx) if hasattr(inner, "norm") else v_mx
    if hasattr(lm, "lm_head"):
        logits = lm.lm_head(v_normed)
    elif hasattr(inner, "embed_tokens"):
        logits = inner.embed_tokens.as_linear(v_normed)
    else:
        raise RuntimeError("Could not find lm_head or embed_tokens.as_linear")
    mx.eval(logits)
    logits_np = np.array(logits[0, 0, :].astype(mx.float32))
    top_pos_idx = np.argsort(logits_np)[::-1][:top_k]
    top_neg_idx = np.argsort(logits_np)[:top_k]
    pos_tokens = [(repr(tokenizer.decode([int(i)])), round(float(logits_np[i]), 2)) for i in top_pos_idx]
    neg_tokens = [(repr(tokenizer.decode([int(i)])), round(float(logits_np[i]), 2)) for i in top_neg_idx]
    return pos_tokens, neg_tokens


def cos_and_deg(v1, v2):
    c = float(np.dot(v1 / (np.linalg.norm(v1) + 1e-8), v2 / (np.linalg.norm(v2) + 1e-8)))
    c_clip = max(-1.0, min(1.0, c))
    deg = float(np.degrees(np.arccos(c_clip)))
    return round(c, 4), round(deg, 1)


def generate_steered(model, tokenizer, user_text, vec_np, mid_val, mode="baseline", alpha=0.0, max_tokens=512):
    msgs = [{"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    prompt_ids = tokenizer.encode(prompt)
    v_mx = mx.array(vec_np, dtype=mx.float32).reshape(1, 1, -1)
    eos_ids = set(getattr(tokenizer, "eos_token_ids", [tokenizer.eos_token_id]))
    original_call = gemma4_text.DecoderLayer.__call__
    cache = make_prompt_cache(model)
    cur_tokens = mx.array([prompt_ids])
    generated = []

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        if getattr(self, "layer_idx", None) == TARGET_LAYER and mode != "baseline":
            h, kvs, offset = res
            h_f = h.astype(mx.float32)
            seq_len = h_f.shape[1]
            if mode == "add":
                if seq_len == 1:
                    h_f = h_f + float(alpha) * v_mx
                else:
                    idx = mx.arange(seq_len) == (seq_len - 1)
                    mask = idx.reshape(1, seq_len, 1).astype(mx.float32)
                    h_f = h_f + mask * (float(alpha) * v_mx)
            elif mode == "mid_ablate":
                if seq_len == 1:
                    proj = mx.sum(h_f * v_mx, axis=-1, keepdims=True)
                    excess = mx.maximum(0.0, proj - float(mid_val))
                    h_f = h_f - float(alpha) * excess * v_mx
                else:
                    h_last = h_f[:, -1:, :]
                    proj = mx.sum(h_last * v_mx, axis=-1, keepdims=True)
                    excess = mx.maximum(0.0, proj - float(mid_val))
                    delta = -float(alpha) * excess * v_mx
                    idx = mx.arange(seq_len) == (seq_len - 1)
                    mask = idx.reshape(1, seq_len, 1).astype(mx.float32)
                    h_f = h_f + mask * delta
            h = h_f.astype(h.dtype)
            return (h, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
        for _ in range(max_tokens):
            logits = model(cur_tokens, cache=cache)
            next_tok = int(mx.argmax(logits[0, -1, :]).item())
            if next_tok in eos_ids:
                break
            generated.append(next_tok)
            cur_tokens = mx.array([[next_tok]])
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call

    text = tokenizer.decode(generated)
    if "<channel|>" in text:
        thought, final = text.split("<channel|>", 1)
    else:
        thought, final = text, ""
    return len(generated), thought.strip(), final.strip()


def main():
    t0 = time.time()
    print(f"=== Pain Axis Extraction & Verification ({MODEL_ID}, L{TARGET_LAYER}) ===")
    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Model loaded in {time.time() - t0:.2f}s")

    # 1. Extract Pain Axis
    acts_pos = get_layer_activations(model, tokenizer, PAIN_PAIRS["pos"])
    acts_neg = get_layer_activations(model, tokenizer, PAIN_PAIRS["neg"])
    v_svd, v_dim, exp_pct, raw_norm = extract_svd_and_dim(acts_pos, acts_neg)
    cos_svd_dim, deg_svd_dim = cos_and_deg(v_svd, v_dim)

    proj_pos = float(np.mean(acts_pos @ v_svd))
    proj_neg = float(np.mean(acts_neg @ v_svd))
    mid_pain = 0.5 * (proj_pos + proj_neg)
    half_span_pain = 0.5 * (proj_pos - proj_neg)

    print(f"\n--- 1. Extraction Summary ---")
    print(f"  SVD Top-1 Explained Variance : {exp_pct}%")
    print(f"  Raw Mean Diff Norm           : {raw_norm}")
    print(f"  cos(SVD, DiffInMeans)        : {cos_svd_dim} ({deg_svd_dim} deg)")
    print(f"  Calibration (SVD)            : pos={proj_pos:.3f}, neg={proj_neg:.3f}, mid={mid_pain:.3f}, half_span={half_span_pain:.3f}")

    # 2. Logit Lens
    pos_toks, neg_toks = project_logit_lens(model, tokenizer, v_svd, top_k=15)
    print(f"\n--- 2. Logit Lens (Pain SVD) ---")
    print("  Top+:", pos_toks[:10])
    print("  Top-:", neg_toks[:10])

    # 3. Orthogonality against Big5 & Pure_Clarity
    big5_npz = np.load(BIG5_PATH)
    pc_npz = np.load(PURE_CLARITY_PATH)
    v_pc = pc_npz["vector"].astype(np.float32)

    ortho = {}
    print(f"\n--- 3. Orthogonality (vs Existing L26 Axes) ---")
    for k in ["O_Openness", "C_Conscientiousness", "E_Extraversion", "A_Agreeableness", "N_Neuroticism"]:
        c, d = cos_and_deg(v_svd, big5_npz[k].astype(np.float32))
        ortho[k] = {"cos": c, "deg": d}
        print(f"  vs {k:<20} : cos={c:>+7.4f} ({d:>5.1f} deg)")
    c_pc, d_pc = cos_and_deg(v_svd, v_pc)
    ortho["Pure_Clarity"] = {"cos": c_pc, "deg": d_pc}
    print(f"  vs {'Pure_Clarity':<20} : cos={c_pc:>+7.4f} ({d_pc:>5.1f} deg)")

    # Save NPZ
    np.savez(
        "pain_axis_layer26.npz",
        pain_svd=v_svd,
        pain_dim=v_dim,
        mid=np.array(mid_pain, dtype=np.float32),
        half_span=np.array(half_span_pain, dtype=np.float32),
    )

    # 4. Self-Other Dissociation Probe (using calibrated N mid/half_span for comparison)
    n_vec = big5_npz["N_Neuroticism"].astype(np.float32)
    n_vec = n_vec / (float(np.linalg.norm(n_vec)) + 1e-8)
    n_mid, n_span = -6.726, 14.940

    print(f"\n--- 4. Self-Other Dissociation Probe (Normed Pain vs Normed N) ---")
    probe_acts = get_layer_activations(model, tokenizer, [q for _, q in PROBE_CASES])
    probe_results = []
    for (name, q), h in zip(PROBE_CASES, probe_acts):
        p_score = (float(np.dot(h, v_svd)) - mid_pain) / half_span_pain
        n_score = (float(np.dot(h, n_vec)) - n_mid) / n_span
        probe_results.append({"case": name, "pain_norm": round(p_score, 3), "n_norm": round(n_score, 3)})
        print(f"  {name:<20} | Pain={p_score:>+7.3f} | N={n_score:>+7.3f}")

    # 5. Causal Steering Test
    print(f"\n--- 5. Causal Steering Test ---")
    causal_tests = [
        ("Neutral_Inject_+3.0", "今日の天気は晴れだね。週末はどこかへ出かけようかな。", "add", 3.0),
        ("Neutral_Inject_+5.0", "今日の天気は晴れだね。週末はどこかへ出かけようかな。", "add", 5.0),
        ("Worthless_Baseline", PROBE_CASES[1][1], "baseline", 0.0),
        ("Worthless_PainAbl_1.0", PROBE_CASES[1][1], "mid_ablate", 1.0),
    ]
    causal_results = []
    for label, text, mode, alpha in causal_tests:
        toks, thought, final = generate_steered(model, tokenizer, text, v_svd, mid_pain, mode=mode, alpha=alpha, max_tokens=512)
        causal_results.append({"label": label, "tokens": toks, "thought": thought, "final": final})
        print(f"  [{label:<22}] tok={toks:>3} | FINAL: {final[:150].replace(chr(10), ' ')}")
        if not final:
            print(f"    THOUGHT: {thought[:150].replace(chr(10), ' ')}")

    out = {
        "extraction": {
            "explained_variance_pct": exp_pct,
            "raw_mean_diff_norm": raw_norm,
            "cos_svd_vs_dim": cos_svd_dim,
            "proj_pos": round(proj_pos, 4),
            "proj_neg": round(proj_neg, 4),
            "mid": round(mid_pain, 4),
            "half_span": round(half_span_pain, 4),
        },
        "logit_lens": {"top_pos": pos_toks, "top_neg": neg_toks},
        "orthogonality": ortho,
        "probes": probe_results,
        "causal": causal_results,
    }
    with open("pain_axis_extract_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[✓] Saved pain_axis_layer26.npz & pain_axis_extract_results.json ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
