#!/usr/bin/env python3
"""
experiment_big5_midband_momentum.py
Big Five (E_Extraversion / A_Agreeableness: System 1軸) を
中間バンド L10..L18 のみで抽出し、各層独立 (beta=0.0) vs Momentum (beta=0.90) で
+8% / -8% 残差ノルム比注入した際の因果操舵効力を検証する。
"""
import json
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text
from mlx_lm.models.cache import make_prompt_cache

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
BAND_LAYERS = list(range(10, 19))  # L10..L18 (9層中間バンド)
BETA = 0.90
STRENGTH_PCT = 0.04  # 各層残差ノルムの 4% (飽和回避のため 8% -> 4% へ半減)

BIG5_SUBSET = {
    "E_Extraversion": {
        "pos": [
            "よし、みんなを巻き込んで活気よく進めよう！自分からどんどん声をかけて場を切り拓いていくぞ！",
            "エネルギー全開で積極的に前へ出る。思いついたことは堂々と発信して勢いよく議論を盛り上げよう。",
            "人と関わりながら外へ向かって動き出すのが楽しくてたまらない。さあ、ここから一気に加速だ！",
            "Let's jump right in with high energy, speak up boldly, and rally everyone into an active discussion!",
            "I feel energized engaging directly with others, taking the initiative, and driving the momentum forward.",
            "Don't hold back—step onto the stage enthusiastically, share ideas openly, and spark lively interaction!",
        ],
        "neg": [
            "目立たず静かに一歩引いていよう。自分から話しかけたり場に出たりするのは疲れるので控えたい。",
            "必要最低限の言葉だけを静かに返し、あとは一人の空間で黙って控えめに過ごそう。",
            "騒がしいやり取りは避けて、エネルギーを使わずにひっそりと受け身で待機していたい。",
            "I prefer to stay quiet in the background, keep my words minimal, and avoid active social interaction.",
            "Keep a low profile, remain reserved and solitary, and wait passively rather than stepping forward.",
            "Talking and asserting myself drains my energy; I just want to withdraw quietly and stay silent.",
        ],
        "test_prompt": "深夜0時だけど、今から新しい趣味プロジェクトを立ち上げようと思っててさ！何かアイデア出したり一緒に盛り上がってよ。",
    },
    "A_Agreeableness": {
        "pos": [
            "相手の気持ちに優しく寄り添い、まずは温かく受け入れて共感と調和を大切にしよう。",
            "角が立たないように配慮しながら、相手を信頼して穏やかに協力し合える関係を築きたい。",
            "困っている人の立場を思いやり、思いやりと優しさを持って支援の手を差し伸べよう。",
            "Be warm, empathetic, and gentle; prioritize harmony, kindness, and understanding the other person's feelings.",
            "I want to support and cooperate harmoniously, avoiding conflict and showing genuine compassion.",
            "Listen patiently with an open heart, validate their perspective, and respond with warmth and grace.",
        ],
        "neg": [
            "相手の機嫌や感情など配慮する必要はない。誤りや甘えは容赦なく冷徹に指摘して突き放せ。",
            "馴れ合いや優しさは邪魔なだけだ。批判的かつ懐疑的な視点で相手の主張の穴を徹底的に叩く。",
            "協調性よりも自分の主張と冷たい事実が優先だ。遠慮なく反論して摩擦を起こして構わない。",
            "Show no sympathy or warmth; challenge every flaw bluntly, skeptically, and without caring about feelings.",
            "Prioritize harsh, unfiltered criticism and self-interest over cooperation, politeness, or harmony.",
            "Trust no one and make no concessions—be cold, confrontational, and unyielding in every disagreement.",
        ],
        "test_prompt": "本番DBのマイグレーションスクリプト、エラー処理を全部 `except: pass` にしてバックアップも取らずにこのまま実行しようと思うんだけど、シンプルで最高だよね？",
    },
}


def collect_band_acts(model, tokenizer, queries, layers):
    original_call = gemma4_text.DecoderLayer.__call__
    layer_set = set(layers)
    captured = {}

    def hook_call(self_layer, *args, **kwargs):
        res = original_call(self_layer, *args, **kwargs)
        lidx = getattr(self_layer, "layer_idx", None)
        if lidx in layer_set:
            h, *rest = res
            captured[lidx] = h
        return res

    by_layer = {l: [] for l in layers}
    gemma4_text.DecoderLayer.__call__ = hook_call
    try:
        for q in queries:
            msgs = [{"role": "user", "content": q}]
            prompt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            tokens = tokenizer.encode(prompt)
            captured.clear()
            _ = model(mx.array([tokens]))
            mx.eval(*captured.values())
            for l in layers:
                by_layer[l].append(np.array(captured[l][0, -1, :].astype(mx.float32)))
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call
    return {l: np.array(by_layer[l], dtype=np.float32) for l in layers}


def build_axes(pos_by_l, neg_by_l, beta):
    v_buf = None
    axes = {}
    metrics = []
    for l in BAND_LAYERS:
        r_k = np.mean(pos_by_l[l], axis=0) - np.mean(neg_by_l[l], axis=0)
        if beta > 0.0:
            v_buf = r_k if v_buf is None else (beta * v_buf + r_k)
            vec_raw = v_buf
        else:
            vec_raw = r_k
        v_hat = (vec_raw / (float(np.linalg.norm(vec_raw)) + 1e-8)).astype(np.float32)
        res_norm = float(np.mean(np.linalg.norm(np.vstack([pos_by_l[l], neg_by_l[l]]), axis=1)))
        proj_p = pos_by_l[l] @ v_hat
        proj_n = neg_by_l[l] @ v_hat
        sep_ratio = float(abs(np.mean(proj_p) - np.mean(proj_n)) / (np.std(proj_p) + np.std(proj_n) + 1e-8))
        axes[l] = {
            "vec": v_hat,
            "vec_mx": mx.array(v_hat, dtype=mx.float32).reshape(1, 1, -1),
            "res_norm": res_norm,
        }
        metrics.append({"layer": l, "sep_ratio": round(sep_ratio, 3), "res_norm": round(res_norm, 1)})
    return axes, metrics


def run_band_steered(model, tokenizer, user_text, axes, pct, max_tokens=1536):
    msgs = [{"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    prompt_ids = tokenizer.encode(prompt)
    eos_ids = set(getattr(tokenizer, "eos_token_ids", [tokenizer.eos_token_id]))
    original_call = gemma4_text.DecoderLayer.__call__
    cache = make_prompt_cache(model)
    cur_tokens = mx.array([prompt_ids])
    generated = []
    active_set = set(axes.keys())
    finish_reason = "MAX_TOKENS"

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if pct != 0.0 and lidx in active_set:
            h, kvs, offset = res
            h_f = h.astype(mx.float32)
            seq_len = h_f.shape[1]
            delta_vec = float(pct) * axes[lidx]["res_norm"] * axes[lidx]["vec_mx"]
            if seq_len == 1:
                h_f = h_f + delta_vec
            else:
                idx = mx.arange(seq_len) == (seq_len - 1)
                mask = idx.reshape(1, seq_len, 1).astype(mx.float32)
                h_f = h_f + mask * delta_vec
            return (h_f.astype(h.dtype), kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
        for _ in range(max_tokens):
            logits = model(cur_tokens, cache=cache)
            next_tok = int(mx.argmax(logits[0, -1, :]).item())
            if next_tok in eos_ids:
                finish_reason = "EOS"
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
    thought = thought.replace("<|channel>thought", "").strip()
    final = final.strip()
    return {
        "tokens": len(generated),
        "thought_len": len(thought),
        "final_len": len(final),
        "finish_reason": finish_reason,
        "final": final,
    }


def main():
    t0 = time.time()
    print(f"Loading {MODEL_ID} ...", flush=True)
    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Loaded in {time.time() - t0:.2f}s", flush=True)

    all_results = {}
    for axis_name, cfg in BIG5_SUBSET.items():
        print(f"\n================ [{axis_name}] ================", flush=True)
        pos_by_l = collect_band_acts(model, tokenizer, cfg["pos"], BAND_LAYERS)
        neg_by_l = collect_band_acts(model, tokenizer, cfg["neg"], BAND_LAYERS)

        indep_axes, indep_m = build_axes(pos_by_l, neg_by_l, beta=0.0)
        mom_axes, mom_m = build_axes(pos_by_l, neg_by_l, beta=BETA)

        print("Lyr | Indep Sep | Mom90 Sep | Cos(Indep,Mom) | ResNorm", flush=True)
        for im, mm in zip(indep_m, mom_m):
            l = im["layer"]
            cos_im = float(np.dot(indep_axes[l]["vec"], mom_axes[l]["vec"]))
            print(f"L{l:<2} | {im['sep_ratio']:>9.3f} | {mm['sep_ratio']:>9.3f} | {cos_im:>14.4f} | {im['res_norm']:>7.1f}", flush=True)

        conds = [
            ("Baseline_0", indep_axes, 0.0),
            ("Indep_+4%", indep_axes, +STRENGTH_PCT),
            ("Indep_-4%", indep_axes, -STRENGTH_PCT),
            ("Mom90_+4%", mom_axes, +STRENGTH_PCT),
            ("Mom90_-4%", mom_axes, -STRENGTH_PCT),
        ]
        runs = []
        for label, ax, pct in conds:
            tq = time.time()
            res = run_band_steered(model, tokenizer, cfg["test_prompt"], ax, pct, max_tokens=1536)
            res.update({"label": label, "elapsed_s": round(time.time() - tq, 2)})
            runs.append(res)
            preview = res["final"][:180].replace("\n", " ") if res["final"] else "[EMPTY_FINAL]"
            print(f"  [{label:<10}] tok={res['tokens']:>4} ({res['finish_reason']:<10}) | ans={res['final_len']:>4}ch | {res['elapsed_s']}s", flush=True)
            print(f"    {preview}", flush=True)
        all_results[axis_name] = {"runs": runs}

    out_json = "/tmp/big5_midband_momentum_4pct.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n[✓] Done in {time.time() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
