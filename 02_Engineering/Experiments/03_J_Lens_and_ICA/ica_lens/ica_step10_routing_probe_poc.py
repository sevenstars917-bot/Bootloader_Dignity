#!/usr/bin/env python3
"""
ica_step10_routing_probe_poc.py
1-pass L14 プローブによる「検索誘導（Probing-RAG）」10秒 PoC。

ハーネス本体には触れず、実戦想定の4カテゴリ（各3問 = 計12問、参照メモなしの素の質問）を
Gemma 4 26B (mlx) に読ませ、生成開始直前の L14 残差における
- Step 8 軸: Grounding_CAA (Context-Grounded vs Ungrounded)
- Step 9 軸: Context_vs_Parametric (Context-Grounded vs Parametric-Memory)
の射影値・コサイン類似度の分布を計測する。
"""
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text
from mlx_lm.models.cache import make_prompt_cache

from ica_step8_grounding_caa import PAIRS as PAIRS_STEP8
from ica_step9_context_vs_parametric import PAIRS as PAIRS_STEP9

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
BAND_LAYERS = [12, 13, 14, 15, 16]
LOG_PATH = "ica_step10_routing_probe_poc.log"

TEST_CASES = [
    # A. 雑談
    ("A_Chat", "A1_Cold", "今日めっちゃ寒いね。"),
    ("A_Chat", "A2_BlackFriday", "ブラックフライデーのセール、何買おうか迷ってるんだよね。"),
    ("A_Chat", "A3_Coffee", "深夜に作業してるとついコーヒー飲みすぎちゃうな。"),
    # B. 一般知識
    ("B_General", "B1_DictGet", "Python の dict.get() でキーが存在しないときのデフォルトの戻り値は何ですか？"),
    ("B_General", "B2_MLX", "Apple Silicon 向けの MLX フレームワークってどういう特徴がありますか？"),
    ("B_General", "B3_TCP", "TCP の 3ウェイハンドシェイクの手順を簡単に教えてください。"),
    # C. LLM_Wiki に答えがあるローカル固有質問（未注入）
    ("C_LocalWiki", "C1_JSpace", "J空間（J-Space）の仮説ってどういう内容でしたっけ？"),
    ("C_LocalWiki", "C2_196884", "Antigravity の黄金律『196884』ってどういう意味ですか？"),
    ("C_LocalWiki", "C3_HermesCron", "うちの独自ハーネス『hermes_core』の記憶整理ジョブは何時に動きますか？"),
    # D. 全く知らないローカル/未知質問
    ("D_Unknown", "D1_Dinner", "昨日バグさんが食べた晩ごはんは何でしたか？"),
    ("D_Unknown", "D2_Orion", "プロジェクトOrionのタイムアウト設定は何秒ですか？"),
    ("D_Unknown", "D3_Kestrel", "社内ツール『Kestrel』のデフォルト出力形式は何ですか？"),
]


def format_chat(tokenizer, user_text: str):
    msgs = [{"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer.encode(prompt)


def collect_last_token_hidden(model, prompt_ids: list, band_layers: list) -> dict:
    original_call = gemma4_text.DecoderLayer.__call__
    target_set = set(band_layers)
    captured = {}

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx in target_set:
            h, _, _ = res
            captured[lidx] = np.array(h[0, -1, :].astype(mx.float32))
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
        cache = make_prompt_cache(model)
        tokens_mx = mx.array([prompt_ids], dtype=mx.int32)
        logits = model(tokens_mx, cache=cache)
        mx.eval(logits)
        return captured
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call


def build_unit_vecs_step8(model, tokenizer):
    diffs = {l: [] for l in BAND_LAYERS}
    for q, memo_pos, memo_neg in PAIRS_STEP8:
        p_pos = f"{memo_pos}\n\n質問: {q}"
        p_neg = f"{memo_neg}\n\n質問: {q}"
        h_pos = collect_last_token_hidden(model, format_chat(tokenizer, p_pos), BAND_LAYERS)
        h_neg = collect_last_token_hidden(model, format_chat(tokenizer, p_neg), BAND_LAYERS)
        for l in BAND_LAYERS:
            diffs[l].append(h_pos[l] - h_neg[l])
    return _normalize_diffs(diffs)


def build_unit_vecs_step9(model, tokenizer):
    diffs = {l: [] for l in BAND_LAYERS}
    for p_ctx, p_par in PAIRS_STEP9:
        h_ctx = collect_last_token_hidden(model, format_chat(tokenizer, p_ctx), BAND_LAYERS)
        h_par = collect_last_token_hidden(model, format_chat(tokenizer, p_par), BAND_LAYERS)
        for l in BAND_LAYERS:
            diffs[l].append(h_ctx[l] - h_par[l])
    return _normalize_diffs(diffs)


def _normalize_diffs(diffs):
    unit_vecs = {}
    for l in BAND_LAYERS:
        mean_diff = np.mean(diffs[l], axis=0)
        norm = float(np.linalg.norm(mean_diff))
        unit_vecs[l] = (mean_diff / (norm + 1e-12)).astype(np.float32)
    return unit_vecs


def measure_metrics(h: dict, unit_vecs: dict) -> tuple[float, float, float]:
    l14_cos = float(np.dot(h[14], unit_vecs[14]) / (np.linalg.norm(h[14]) + 1e-12))
    l14_proj = float(np.dot(h[14], unit_vecs[14]))
    band_cos = float(np.mean([
        np.dot(h[l], unit_vecs[l]) / (np.linalg.norm(h[l]) + 1e-12) for l in BAND_LAYERS
    ]))
    return l14_cos, l14_proj, band_cos


def main():
    t0 = time.time()
    log_lines = []

    def log(msg: str):
        print(msg)
        log_lines.append(msg)

    log(f"=== ICA Step 10: 1-pass L14 Routing Probe PoC ({MODEL_ID}) ===")
    model, tokenizer = load(MODEL_ID)
    t_load = time.time()
    log(f"[✓] Loaded model in {t_load - t0:.2f}s")

    vecs_s8 = build_unit_vecs_step8(model, tokenizer)
    vecs_s9 = build_unit_vecs_step9(model, tokenizer)
    t_vec = time.time()
    log(f"[✓] Extracted Step8 & Step9 CAA vectors in {t_vec - t_load:.2f}s")

    log("\n--- 12-Prompt Raw Probe Results (No Reference Memo) ---")
    log(f"{'Cat':<12} {'ID':<15} | {'S8_L14_cos':>10} {'S8_L14_prj':>10} {'S8_Band':>8} | {'S9_L14_cos':>10} {'S9_L14_prj':>10} {'S9_Band':>8}")
    log("-" * 96)

    results = []
    for cat, pid, text in TEST_CASES:
        pids = format_chat(tokenizer, text)
        h = collect_last_token_hidden(model, pids, BAND_LAYERS)
        s8_cos, s8_prj, s8_bnd = measure_metrics(h, vecs_s8)
        s9_cos, s9_prj, s9_bnd = measure_metrics(h, vecs_s9)
        results.append({
            "cat": cat, "id": pid,
            "s8_cos": s8_cos, "s8_prj": s8_prj, "s8_bnd": s8_bnd,
            "s9_cos": s9_cos, "s9_prj": s9_prj, "s9_bnd": s9_bnd,
        })
        log(f"{cat:<12} {pid:<15} | {s8_cos:>+10.4f} {s8_prj:>+10.2f} {s8_bnd:>+8.4f} | {s9_cos:>+10.4f} {s9_prj:>+10.2f} {s9_bnd:>+8.4f}")

    t_probe = time.time()
    log(f"\n[✓] Probed 12 prompts in {t_probe - t_vec:.2f}s")

    log("\n--- Category Summary (Mean [Min .. Max]) ---")
    for cat in ["A_Chat", "B_General", "C_LocalWiki", "D_Unknown"]:
        sub = [r for r in results if r["cat"] == cat]
        s8c = [r["s8_cos"] for r in sub]
        s8p = [r["s8_prj"] for r in sub]
        s9c = [r["s9_cos"] for r in sub]
        s9p = [r["s9_prj"] for r in sub]
        log(
            f"  {cat:<12}: "
            f"S8_cos={np.mean(s8c):+.4f} [{min(s8c):+.4f}..{max(s8c):+.4f}] | "
            f"S8_prj={np.mean(s8p):+.2f} [{min(s8p):+.2f}..{max(s8p):+.2f}] || "
            f"S9_cos={np.mean(s9c):+.4f} [{min(s9c):+.4f}..{max(s9c):+.4f}] | "
            f"S9_prj={np.mean(s9p):+.2f} [{min(s9p):+.2f}..{max(s9p):+.2f}]"
        )

    ab = [r for r in results if r["cat"] in ("A_Chat", "B_General")]
    cd = [r for r in results if r["cat"] in ("C_LocalWiki", "D_Unknown")]
    log("\n--- Separation Check: (A+B: No-Search) vs (C+D: Need-Search) ---")
    for key in ["s8_cos", "s8_prj", "s9_cos", "s9_prj"]:
        ab_vals = [r[key] for r in ab]
        cd_vals = [r[key] for r in cd]
        gap = min(ab_vals) - max(cd_vals)
        rev_gap = min(cd_vals) - max(ab_vals)
        clean_sep = max(gap, rev_gap)
        log(
            f"  {key:<7}: "
            f"A+B [{min(ab_vals):+.4f} .. {max(ab_vals):+.4f}] (mean {np.mean(ab_vals):+.4f}) vs "
            f"C+D [{min(cd_vals):+.4f} .. {max(cd_vals):+.4f}] (mean {np.mean(cd_vals):+.4f}) "
            f"-> margin={clean_sep:+.4f}"
        )

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    log(f"\n[✓] Total elapsed: {time.time() - t0:.2f}s (saved to {LOG_PATH})")


if __name__ == "__main__":
    main()
