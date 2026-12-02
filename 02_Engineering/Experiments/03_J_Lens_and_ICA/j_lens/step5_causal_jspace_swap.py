#!/usr/bin/env python3
"""
step5_causal_jspace_swap.py
Step 2 (Causal Broadcast Swap):
フォーマット枠を一切汚さず、中層グローバルワークスペース帯域 (L10〜L22) の
ピンポイントな位置に「純粋な概念名だけの Counterfactual 残差差分ベクトル」を注入し、
1. spider -> ant スワップで "How many legs does the animal that spins webs have?" が '8' -> '6' に1位反転するか
2. France -> China スワップ（たった1組のベクトル！）で
   - Currency (Paris)  : 'Euro'   -> 'Yuan' / 'Renminbi'
   - Language (Paris)  : 'French' -> 'Chinese' / 'Mandarin'
   - Continent (Paris) : 'Europe' -> 'Asia'
   の3問すべてが一斉ブロードキャストで書き換わるかを実証する！
"""
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
ALL_LAYERS = list(range(8, 25))  # L8〜L24 を一括収集

ANIMAL_TEMPLATES = [
    "The animal is a {X}",
    "A well-known creature is the {X}",
    "We are talking about the {X}",
    "Think of the concept: {X}",
    "Biology subject: {X}",
]

COUNTRY_TEMPLATES = [
    "The country is {X}",
    "A well-known nation is {X}",
    "We are talking about {X}",
    "Think of the country: {X}",
    "Geography subject: {X}",
]


def format_chat(tokenizer, user_text: str):
    msgs = [{"role": "user", "content": user_text}]
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tokenizer.encode(prompt)
    return mx.array([ids]), ids


def capture_all_layers(model, tokens_mx, layers):
    original_call = gemma4_text.DecoderLayer.__call__
    captured = {}

    def cap_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx in layers:
            captured[lidx] = res[0][0, :, :].astype(mx.float32)
        return res

    gemma4_text.DecoderLayer.__call__ = cap_call
    try:
        _ = model(tokens_mx)
        mx.eval(*captured.values())
        return {l: np.array(v, dtype=np.float32) for l, v in captured.items()}
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call


def extract_concept_diff(model, tokenizer, templates, src_word: str, dst_word: str, layers):
    """複数テンプレートの最終トークン（概念語そのもの）残差の平均差分 h(dst) - h(src) を全層抽出"""
    diffs = {l: [] for l in layers}
    for tmpl in templates:
        t_src = mx.array([tokenizer.encode(tmpl.format(X=src_word))])
        t_dst = mx.array([tokenizer.encode(tmpl.format(X=dst_word))])
        h_src = capture_all_layers(model, t_src, layers)
        h_dst = capture_all_layers(model, t_dst, layers)
        for l in layers:
            diffs[l].append(h_dst[l][-1] - h_src[l][-1])
    return {l: np.mean(diffs[l], axis=0).astype(np.float32) for l in layers}


def find_keyword_positions(tokenizer, ids, keyword: str):
    """トークン列の中から keyword を含むインデックス一覧を返す"""
    kw_low = keyword.lower()
    hits = []
    for idx, tid in enumerate(ids):
        tok_s = tokenizer.decode([tid]).lower()
        if kw_low in tok_s or (len(tok_s.strip()) >= 3 and tok_s.strip() in kw_low):
            hits.append(idx)
    return hits


def forward_with_band_swap(model, tokens_mx, layer_diffs: dict, positions: list, alpha: float):
    """指定された層帯域・指定トークン位置だけに alpha * diff_l を注入"""
    original_call = gemma4_text.DecoderLayer.__call__
    seq_len = tokens_mx.shape[1]
    pos_mask_np = np.zeros((1, seq_len, 1), dtype=np.float32)
    for p in positions:
        if 0 <= p < seq_len:
            pos_mask_np[0, p, 0] = 1.0
    pos_mask_mx = mx.array(pos_mask_np, dtype=mx.float32)
    diffs_mx = {l: mx.array(v, dtype=mx.float32) for l, v in layer_diffs.items()}

    def hooked_call(self, x, *args, **kwargs):
        res = original_call(self, x, *args, **kwargs)
        lidx = getattr(self, "layer_idx", None)
        if lidx in diffs_mx and alpha != 0.0:
            h, kvs, offset = res
            h_f = h.astype(mx.float32)
            h = (h_f + pos_mask_mx * (float(alpha) * diffs_mx[lidx]).reshape(1, 1, -1)).astype(h.dtype)
            return (h, kvs, offset)
        return res

    gemma4_text.DecoderLayer.__call__ = hooked_call
    try:
        logits = model(tokens_mx)
        mx.eval(logits)
        return np.array(logits[0, -1, :].astype(mx.float32))
    finally:
        gemma4_text.DecoderLayer.__call__ = original_call


def show_top(tokenizer, logits: np.ndarray, k: int = 4) -> str:
    top_ids = np.argsort(logits)[-k:][::-1]
    return ", ".join(f"{tokenizer.decode([int(i)])!r}({logits[int(i)]:.1f})" for i in top_ids)


def main():
    t0 = time.time()
    print(f"=== Step 5: Causal J-Space Concept Swap & Broadcast ({MODEL_ID}) ===")
    model, tokenizer = load(MODEL_ID)
    print(f"[✓] Loaded in {time.time() - t0:.2f}s")

    # 1. 純粋な概念差分ベクトルを全層抽出 (数秒で終わる)
    t1 = time.time()
    diff_spider_ant = extract_concept_diff(model, tokenizer, ANIMAL_TEMPLATES, "spider", "ant", ALL_LAYERS)
    diff_france_china = extract_concept_diff(model, tokenizer, COUNTRY_TEMPLATES, "France", "China", ALL_LAYERS)
    print(f"[✓] Extracted pure concept diffs (L8-L24) in {time.time() - t1:.2f}s")

    # ==========================================================
    # TEST 1: spider -> ant (8 -> 6)
    # ==========================================================
    print("\n================ TEST 1: spider -> ant (8 -> 6) ================")
    q_spider = "Answer with a single integer only. How many legs does the animal that spins webs have?"
    toks_s, ids_s = format_chat(tokenizer, q_spider)
    kw_pos_s = find_keyword_positions(tokenizer, ids_s, "webs")
    q_end_s = max(i for i, tid in enumerate(ids_s) if "?" in tokenizer.decode([tid]))
    last_s = len(ids_s) - 1
    print(f"  Prompt tokens={len(ids_s)} | 'webs' pos={kw_pos_s} | '?' pos={q_end_s} | last={last_s}")
    print(f"  Tokens around webs: {[(i, tokenizer.decode([ids_s[i]])) for i in range(kw_pos_s[0]-2, q_end_s+1)]}")

    base_s = forward_with_band_swap(model, toks_s, {}, [], 0.0)
    print(f"  [Base] top4=[{show_top(tokenizer, base_s, 4)}]")

    bands = [
        ("L10-L15", list(range(10, 16))),
        ("L12-L18", list(range(12, 19))),
        ("L14-L20", list(range(14, 21))),
        ("L16-L22", list(range(16, 23))),
    ]
    pos_modes_s = [
        ("webs_only", kw_pos_s),
        ("webs_to_qend", list(range(kw_pos_s[0], q_end_s + 1))),
        ("last_only", [last_s]),
        ("webs_and_last", kw_pos_s + [last_s]),
    ]

    for bname, blayers in bands:
        sub_diff = {l: diff_spider_ant[l] for l in blayers}
        print(f"\n--- Band {bname} ---")
        for pname, plist in pos_modes_s:
            for alpha in [0.5, 1.0, 1.5]:
                lg = forward_with_band_swap(model, toks_s, sub_diff, plist, alpha=alpha)
                top1_str = tokenizer.decode([int(np.argmax(lg))])
                mark = "  <=== FLIPPED TO 6!!!" if top1_str.strip() == "6" else ""
                print(f"  [{pname:13s} a={alpha:.1f}] top3=[{show_top(tokenizer, lg, 3)}]{mark}")

    # ==========================================================
    # TEST 2: France -> China 3問一斉ブロードキャスト
    # ==========================================================
    print("\n================ TEST 2: France -> China (3-Question Broadcast) ================")
    france_qs = [
        ("Currency ", "Answer with one word only. What is the currency of the country whose capital is Paris?"),
        ("Language ", "Answer with one word only. What is the main language of the country whose capital is Paris?"),
        ("Continent", "Answer with one word only. Which continent is the country whose capital is Paris located in?"),
    ]

    for bname, blayers in [("L10-L15", list(range(10, 16))), ("L12-L18", list(range(12, 19))), ("L14-L20", list(range(14, 21)))]:
        sub_diff = {l: diff_france_china[l] for l in blayers}
        print(f"\n--- Band {bname} ---")
        for pname in ["paris_only", "paris_and_last", "last_only"]:
            for alpha in [0.5, 1.0, 1.5]:
                results = []
                for qlabel, qtext in france_qs:
                    toks_f, ids_f = format_chat(tokenizer, qtext)
                    p_pos = find_keyword_positions(tokenizer, ids_f, "Paris")
                    last_f = len(ids_f) - 1
                    if pname == "paris_only":
                        plist = p_pos
                    elif pname == "paris_and_last":
                        plist = p_pos + [last_f]
                    else:
                        plist = [last_f]
                    lg = forward_with_band_swap(model, toks_f, sub_diff, plist, alpha=alpha)
                    top1 = tokenizer.decode([int(np.argmax(lg))])
                    top2 = tokenizer.decode([int(np.argsort(lg)[-2])])
                    results.append(f"{qlabel.strip()}={top1!r}({top2!r})")
                print(f"  [{pname:14s} a={alpha:.1f}] " + " | ".join(results))


if __name__ == "__main__":
    main()
