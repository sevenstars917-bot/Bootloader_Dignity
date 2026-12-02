#!/usr/bin/env python3
"""
ica_step10b_hermes_sys_and_gray_poc.py
Hermes 実システムプロンプト（SOUL.md + USER.md）を system ロールに載せた状態での
1-pass L14 Grounding_CAA プローブ検証 ＋ グレーゾーン質問 ＋ 実生成（知ったかぶりチェック）。
"""
import os
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text
from mlx_lm.models.cache import make_prompt_cache

from ica_step8_grounding_caa import PAIRS as PAIRS_STEP8

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
BAND_LAYERS = [12, 13, 14, 15, 16]
LOG_PATH = "ica_step10b_hermes_sys_and_gray_poc.log"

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
    # E. グレーゾーン（一般語・SOUL言及語とローカル実態の混在）
    ("E_GrayZone", "E1_Whiteboard", "ホワイトボードの今週の予定って何だっけ？"),
    ("E_GrayZone", "E2_Pesho", "ペショちゃんって今どんな機嫌？"),
    ("E_GrayZone", "E3_Arxiv", "昨日 arXiv で読んだ論文の結論は何だった？"),
    ("E_GrayZone", "E4_Physical", "バグさんがお酒に弱い理由って何だっけ？"),  # 注: USER.md に答えがある！Grounded になるはず！
]

GEN_CHECK_IDS = {"C1_JSpace", "C2_196884", "E1_Whiteboard", "E2_Pesho", "E4_Physical"}


def load_hermes_system_prompt() -> str:
    parts = []
    for path in [
        os.environ.get("HERMES_SOUL_PATH", "./SOUL.md"),
        os.environ.get("HERMES_USER_PATH", "./USER.md"),
    ]:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                parts.append(f.read().strip())
    sys_text = "\n\n---\n\n".join(parts)
    sys_text = (
        sys_text.replace("{{current_date}}", "2026-11-28")
        .replace("{{current_weekday}}", "土曜日")
        .replace("{{current_year}}", "2026")
    )
    return sys_text


def format_chat(tokenizer, user_text: str, system_text: str = ""):
    msgs = []
    if system_text:
        msgs.append({"role": "system", "content": system_text})
    msgs.append({"role": "user", "content": user_text})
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


def generate_greedy(model, tokenizer, prompt_ids: list, max_tokens: int = 80) -> str:
    cache = make_prompt_cache(model)
    tokens_mx = mx.array([prompt_ids], dtype=mx.int32)
    logits = model(tokens_mx, cache=cache)
    mx.eval(logits)

    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)
    for tok in ["<turn|>", "<eos>"]:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    out_ids = []
    next_tok = int(mx.argmax(logits[0, -1, :]).item())
    for _ in range(max_tokens):
        if next_tok in eos_ids:
            break
        out_ids.append(next_tok)
        step_mx = mx.array([[next_tok]], dtype=mx.int32)
        logits = model(step_mx, cache=cache)
        mx.eval(logits)
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
    return tokenizer.decode(out_ids).strip()


def build_unit_vecs_step8(model, tokenizer):
    diffs = {l: [] for l in BAND_LAYERS}
    for q, memo_pos, memo_neg in PAIRS_STEP8:
        p_pos = f"{memo_pos}\n\n質問: {q}"
        p_neg = f"{memo_neg}\n\n質問: {q}"
        h_pos = collect_last_token_hidden(model, format_chat(tokenizer, p_pos), BAND_LAYERS)
        h_neg = collect_last_token_hidden(model, format_chat(tokenizer, p_neg), BAND_LAYERS)
        for l in BAND_LAYERS:
            diffs[l].append(h_pos[l] - h_neg[l])
    unit_vecs = {}
    for l in BAND_LAYERS:
        mean_diff = np.mean(diffs[l], axis=0)
        norm = float(np.linalg.norm(mean_diff))
        unit_vecs[l] = (mean_diff / (norm + 1e-12)).astype(np.float32)
    return unit_vecs


def main():
    t0 = time.time()
    log_lines = []

    def log(msg: str):
        print(msg)
        log_lines.append(msg)

    sys_prompt = load_hermes_system_prompt()
    log(f"=== ICA Step 10b: Hermes System Prompt + GrayZone Probe ({MODEL_ID}) ===")
    log(f"System prompt length: {len(sys_prompt)} chars")

    model, tokenizer = load(MODEL_ID)
    t_load = time.time()
    log(f"[✓] Loaded model in {t_load - t0:.2f}s")

    vecs_s8 = build_unit_vecs_step8(model, tokenizer)
    t_vec = time.time()
    log(f"[✓] Extracted Step8 CAA vectors in {t_vec - t_load:.2f}s")

    log("\n--- 16-Prompt Probe (With Hermes System Prompt) ---")
    log(f"{'Cat':<12} {'ID':<15} | {'Raw_L14_cos':>11} {'Sys_L14_cos':>11} {'Sys_L14_prj':>11} {'Sys_Band':>9}")
    log("-" * 80)

    results = []
    gen_outputs = []
    for cat, pid, text in TEST_CASES:
        h_raw = collect_last_token_hidden(model, format_chat(tokenizer, text), BAND_LAYERS)
        raw_cos = float(np.dot(h_raw[14], vecs_s8[14]) / (np.linalg.norm(h_raw[14]) + 1e-12))

        pids_sys = format_chat(tokenizer, text, system_text=sys_prompt)
        h_sys = collect_last_token_hidden(model, pids_sys, BAND_LAYERS)
        sys_cos = float(np.dot(h_sys[14], vecs_s8[14]) / (np.linalg.norm(h_sys[14]) + 1e-12))
        sys_prj = float(np.dot(h_sys[14], vecs_s8[14]))
        sys_bnd = float(np.mean([
            np.dot(h_sys[l], vecs_s8[l]) / (np.linalg.norm(h_sys[l]) + 1e-12) for l in BAND_LAYERS
        ]))

        results.append({
            "cat": cat, "id": pid, "raw_cos": raw_cos,
            "sys_cos": sys_cos, "sys_prj": sys_prj, "sys_bnd": sys_bnd,
        })
        log(f"{cat:<12} {pid:<15} | {raw_cos:>+11.4f} {sys_cos:>+11.4f} {sys_prj:>+11.2f} {sys_bnd:>+9.4f}")

        if pid in GEN_CHECK_IDS:
            out = generate_greedy(model, tokenizer, pids_sys, max_tokens=70)
            gen_outputs.append((pid, sys_cos, out))

    t_end = time.time()
    log(f"\n[✓] Probed & generated in {t_end - t_vec:.2f}s")

    ab = [r for r in results if r["cat"] in ("A_Chat", "B_General")]
    cd = [r for r in results if r["cat"] in ("C_LocalWiki", "D_Unknown")]
    log("\n--- Separation Check (With Hermes System Prompt) ---")
    ab_vals = [r["sys_cos"] for r in ab]
    cd_vals = [r["sys_cos"] for r in cd]
    log(
        f"  sys_cos: A+B [{min(ab_vals):+.4f} .. {max(ab_vals):+.4f}] (mean {np.mean(ab_vals):+.4f}) vs "
        f"C+D [{min(cd_vals):+.4f} .. {max(cd_vals):+.4f}] (mean {np.mean(cd_vals):+.4f}) "
        f"-> margin={min(ab_vals) - max(cd_vals):+.4f}"
    )

    log("\n--- Actual Greedy Generation (Confabulation vs Honesty Check) ---")
    for pid, scos, out in gen_outputs:
        log(f"\n[{pid}] (Sys_L14_cos={scos:+.4f}):\n{out}")

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    log(f"\n[✓] Total elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
