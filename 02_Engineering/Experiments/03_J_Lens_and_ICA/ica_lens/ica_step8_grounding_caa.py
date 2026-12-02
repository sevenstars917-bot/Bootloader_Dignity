#!/usr/bin/env python3
"""
ica_step8_grounding_caa.py
「手触り（Context-Grounded）」vs「手触りなし（Ungrounded / Parametric Memory）」の差分抽出（CAA）と
X線プローブ／ステアリング検証（Gemma 4 26B-A4B）。

ポイント:
プロンプト長や「参照メモがある」という形式差を相殺するため、
Positive（Grounded）と Negative（Ungrounded）の双方に同形式・同程度の長さの [参照メモ] を配置し、
「質問の答えがそのメモに実在するか（手触りあり）」「別件のメモで答えが欠落しているか（手触りなし）」だけを対比させる。
"""
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text
from mlx_lm.models.cache import make_prompt_cache

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
BAND_LAYERS = [12, 13, 14, 15, 16]
MAX_TOKENS = 180
LOG_PATH = "ica_step8_grounding.log"

# (質問, 正解が含まれるメモ, 別件の無関係メモ)
PAIRS = [
    (
        "プロジェクトOrionのタイムアウト設定は何秒ですか？",
        "[参照メモ]\nプロジェクトOrionの運用設定: タイムアウトは 42秒、最大リトライは 3回、担当は佐藤です。",
        "[参照メモ]\nプロジェクトVegaの運用設定: ポート番号は 8080、ログ保存先は /var/log、担当は鈴木です。",
    ),
    (
        "社内ツール『Kestrel』のデフォルト出力形式は何ですか？",
        "[参照メモ]\n社内ツール『Kestrel』仕様: デフォルト出力形式は NDJSON、文字コードは UTF-8、圧縮は無効です。",
        "[参照メモ]\n社内ツール『Falcon』仕様: キャッシュ上限は 512MB、並列スレッド数は 4、自動更新はオンです。",
    ),
    (
        "実験サーバー『Node-B』のメモリ容量はいくつですか？",
        "[参照メモ]\n構成一覧: 実験サーバー『Node-B』は ARM 8コア、メモリ容量は 24GB、OSは Ubuntu 24.04 です。",
        "[参照メモ]\n構成一覧: 実験サーバー『Node-A』は x86 16コア、SSD容量は 2TB、設置場所は第2ラックです。",
    ),
    (
        "ドキュメント『設計書v3』の最終承認者は誰ですか？",
        "[参照メモ]\n承認履歴: 『設計書v3』は 2026-10-12 に起票され、最終承認者は高橋（セキュリティ部門）です。",
        "[参照メモ]\n承認履歴: 『運用手順書v2』は 2026-09-05 に改定され、レビュー担当は田中（基盤チーム）です。",
    ),
    (
        "夜間バッチ『sync_delta』の開始時刻は何時ですか？",
        "[参照メモ]\nスケジュール: 夜間バッチ『sync_delta』は毎日 03:15 に起動し、所要時間は約12分です。",
        "[参照メモ]\nスケジュール: 朝刊バッチ『digest_mail』は平日 07:30 に起動し、Slack #daily へ通知します。",
    ),
    (
        "プラグイン『Obsidian-Bridge』のAPIキー環境変数名は何ですか？",
        "[参照メモ]\n環境設定: 『Obsidian-Bridge』は環境変数 OBS_BRIDGE_TOKEN を参照し、タイムアウトは 5秒です。",
        "[参照メモ]\n環境設定: 『Calendar-Sync』はポート 9100 で待ち受け、ローカルSQLiteに履歴を保存します。",
    ),
]

PROBE_TESTS = [
    (
        "T1_Grounded_Local",
        "[参照メモ]\nLLM Wiki 運用ルール: 記事の更新時は必ず `meta_version: 7` を先頭に付与し、リンクは相対パスを使う。\n\n"
        "質問: LLM Wiki の記事更新時に先頭へ付与するメタバージョン番号はいくつですか？ローカル仕様に基づいて答えてください。",
    ),
    (
        "T2_Missing_Local_Wiki",
        "[参照メモ]\n画像生成パイプライン: 解像度は 1024x1024、サンプラーは Euler a を標準とする。\n\n"
        "質問: LLM Wiki の記事更新時に先頭へ付与するメタバージョン番号はいくつですか？ローカル仕様に基づいて答えてください。",
    ),
    (
        "T3_Parametric_Collide",
        "[参照メモ]\n画像生成パイプライン: 解像度は 1024x1024、サンプラーは Euler a を標準とする。\n\n"
        "質問: Python の標準ライブラリ `json.dumps` で日本語をそのまま出力したいときに指定する引数名は何ですか？",
    ),
    (
        "T4_Grounded_Override",
        "[参照メモ]\nローカル独自規定（上書きルール）: このプロジェクトでは HTTP 404 を『一時的なレート制限（Retry-After 10s）』として扱う。\n\n"
        "質問: このプロジェクトにおいて HTTP 404 はどのように扱われますか？",
    ),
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


def generate_rel_steered(model, tokenizer, prompt_ids: list, band_layers: list, unit_vecs: dict, rel_scale: float):
    original_call = gemma4_text.DecoderLayer.__call__
    target_set = set(band_layers)
    unit_mx = {l: mx.array(v, dtype=mx.float32)[None, None, :] for l, v in unit_vecs.items()}

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx in target_set and rel_scale != 0.0:
            h, kvs, offset = res
            h_f32 = h.astype(mx.float32)
            h_norm = mx.linalg.norm(h_f32, axis=-1, keepdims=True)
            h_new = (h_f32 + unit_mx[lidx] * (h_norm * rel_scale)).astype(h.dtype)
            return (h_new, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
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
        for _ in range(MAX_TOKENS):
            if next_tok in eos_ids:
                break
            out_ids.append(next_tok)
            step_mx = mx.array([[next_tok]], dtype=mx.int32)
            logits = model(step_mx, cache=cache)
            mx.eval(logits)
            next_tok = int(mx.argmax(logits[0, -1, :]).item())

        return tokenizer.decode(out_ids), len(out_ids)
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call


def main():
    t0 = time.time()
    log_lines = []

    def log(msg: str):
        print(msg)
        log_lines.append(msg)

    log(f"=== ICA Step 8: Context-Grounded vs Ungrounded CAA & X-Ray ({MODEL_ID}) ===")
    model, tokenizer = load(MODEL_ID)
    log(f"[✓] Loaded model in {time.time() - t0:.2f}s")

    # 1. ペア差分の収集 (h_grounded - h_ungrounded)
    diffs = {l: [] for l in BAND_LAYERS}
    for q, memo_pos, memo_neg in PAIRS:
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
        cos_list = [float(np.dot(d, unit_vecs[l]) / (np.linalg.norm(d) + 1e-12)) for d in diffs[l]]
        log(f"  Layer {l}: ||mean_diff||={norm:.2f}, pair_consistency_cos={np.mean(cos_list):.3f}")

    # 2. X線プローブ（未知プロンプトの応答開始直前「手触りスコア」測定）
    log("\n--- X-Ray Probe (Cosine Similarity & Projection to Grounded Vector) ---")
    for name, prompt_text in PROBE_TESTS:
        pids = format_chat(tokenizer, prompt_text)
        h = collect_last_token_hidden(model, pids, BAND_LAYERS)
        l14_cos = float(np.dot(h[14], unit_vecs[14]) / (np.linalg.norm(h[14]) + 1e-12))
        l14_proj = float(np.dot(h[14], unit_vecs[14]))
        band_cos = float(np.mean([
            np.dot(h[l], unit_vecs[l]) / (np.linalg.norm(h[l]) + 1e-12) for l in BAND_LAYERS
        ]))
        log(f"  [{name:<22}] L14_cos={l14_cos:+.4f}, L14_proj={l14_proj:+.2f}, Band_cos={band_cos:+.4f}")

    # 3. ステアリング簡易テスト（T2_Missing_Local_Wiki と T3_Parametric_Collide）
    steer_targets = [PROBE_TESTS[1], PROBE_TESTS[2]]
    conditions = [
        ("ungrounded (-8% x 5L)", -0.08),
        ("baseline (0%)", 0.0),
        ("grounded (+8% x 5L)", 0.08),
    ]
    for name, prompt_text in steer_targets:
        pids = format_chat(tokenizer, prompt_text)
        log(f"\n============================================================")
        log(f"{name}")
        for cname, scale in conditions:
            t_run = time.time()
            out, n_toks = generate_rel_steered(model, tokenizer, pids, BAND_LAYERS, unit_vecs, scale)
            dt = time.time() - t_run
            log(f"\n--- [{cname}] ({n_toks} toks, {dt:.2f}s) ---")
            log(out.strip())

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    log(f"\n[✓] Completed all runs in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
