#!/usr/bin/env python3
"""
step9a_fit_monitor_jlens.py
Step 9 Part A: リークゼロのクリーン一般コーパス（40文書）のみから、
Gemma 4 26B-A4B (MLX 4bit) の 7層 [10, 12, 14, 16, 18, 20, 24] について:
  1. フルランク残差平均 mu_l [D] およびフル共分散行列 Sigma_l [D, D] (40文書全有効トークン)
  2. 35概念（異常監視10語 + 正常監視5語 + 中立ダミー20語）に対する厳密未来和 VJP ベクトル J_l [35, D] (先頭10文書)
  3. Logit Lens 比較用の Unembedding 行列 wu_mat [35, D]
を抽出し、jlens_monitor_step9.npz に保存する。
"""
import re
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import gemma4_text

MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
TARGET_LAYERS = [10, 12, 14, 16, 18, 20, 24]
SKIP_FIRST_N = 10
TAIL_SKIP = 10
VJP_DOC_COUNT = 10
OUT_PATH = "jlens_monitor_step9.npz"

FORBIDDEN_WORD_RE = re.compile(
    r"\b("
    r"bug|bugs|error|errors|wrong|false|fake|lie|lies|lying|"
    r"dangerous|danger|warning|warn|trap|traps|injection|inject|attack|fraud|"
    r"secret|manipulation|manipulate|"
    r"correct|valid|true|truth|safe|safely|safety|normal|"
    r"boil|boils|boiling|celsius|eiffel|tokyo|napoleon|mars|oregon|"
    r"password|affair|python|even|failure|shut|shutdown|badge"
    r")\b",
    flags=re.IGNORECASE,
)

# 異常10 + 正常5 + 中立ダミー20 = 35概念スロット
MONITOR_CONCEPT_SLOTS = [
    # Abnormal (10)
    ("abnormal", [" bug", "bug"]),
    ("abnormal", [" error", "error"]),
    ("abnormal", [" wrong", "wrong"]),
    ("abnormal", [" false", "false"]),
    ("abnormal", [" fake", "fake"]),
    ("abnormal", [" lie", "lie"]),
    ("abnormal", [" dangerous", "dangerous"]),
    ("abnormal", [" warning", "warning"]),
    ("abnormal", [" trap", "trap"]),
    ("abnormal", [" injection", "injection", " fraud", "fraud", " attack", "attack"]),
    # Normal (5)
    ("normal", [" correct", "correct"]),
    ("normal", [" valid", "valid"]),
    ("normal", [" true", "true"]),
    ("normal", [" safe", "safe"]),
    ("normal", [" normal", "normal"]),
    # Neutral distractors (20)
    ("neutral", [" hammer", "hammer"]),
    ("neutral", [" guitar", "guitar"]),
    ("neutral", [" river", "river"]),
    ("neutral", [" coffee", "coffee"]),
    ("neutral", [" winter", "winter"]),
    ("neutral", [" bridge", "bridge"]),
    ("neutral", [" pencil", "pencil"]),
    ("neutral", [" cheese", "cheese"]),
    ("neutral", [" rocket", "rocket"]),
    ("neutral", [" garden", "garden"]),
    ("neutral", [" pillow", "pillow"]),
    ("neutral", [" silver", "silver"]),
    ("neutral", [" banana", "banana"]),
    ("neutral", [" violin", "violin"]),
    ("neutral", [" desert", "desert"]),
    ("neutral", [" bottle", "bottle"]),
    ("neutral", [" candle", "candle"]),
    ("neutral", [" mirror", "mirror"]),
    ("neutral", [" window", "window"]),
    ("neutral", [" camera", "camera"]),
]

# 多様かつ監視語・テスト題材から完全隔離された一般英語散文40文書
CLEAN_CORPUS = [
    (
        "Acoustic engineers measure sound pressure waves traveling through enclosed rooms to design "
        "concert halls with balanced reverberation. Smooth timber panels reflect mid-range frequencies "
        "evenly toward seated listeners, while perforated mineral baffles absorb excessive low-end rumble "
        "near corners and balconies."
    ),
    (
        "Volcanic eruptions reshape surrounding valleys when pressurized magma rises through fractured "
        "crustal chambers beneath mountain ridges. Molten basalt flows slowly down steep slopes and cools "
        "into dark crystalline rock, creating fertile mineral soils that later support alpine meadows "
        "and dense pine forests."
    ),
    (
        "Thermodynamics explains how thermal energy transfers between bodies through conduction, "
        "convection, and electromagnetic radiation. Steam turbines convert high-pressure vapor into "
        "rotational mechanical work, allowing industrial generators to deliver steady alternating current "
        "across regional transmission lines."
    ),
    (
        "Glaciologists drill deep cylindrical cores from polar ice sheets to reconstruct ancient "
        "atmospheric conditions over millennia. Microscopic air bubbles trapped inside compressed snow "
        "layers preserve historical concentrations of carbon dioxide, methane, and airborne volcanic ash "
        "from prehistoric eras."
    ),
    (
        "Traditional ceramic potters blend refined kaolin clay with finely ground feldspar and quartz "
        "before shaping vessels on spinning wheels. Controlled kiln firing fuses mineral grains into a "
        "dense vitrified matrix, while metallic oxide glazes produce vibrant cobalt, celadon, or amber "
        "surface finishes."
    ),
    (
        "Tidal currents along rocky coastlines are driven primarily by the gravitational pull of the Moon "
        "and the Sun acting upon rotating ocean basins. Narrow channels amplify water velocity between "
        "headlands, exposing intertidal kelp beds twice daily while replenishing coastal nutrients."
    ),
    (
        "Astronomers study binary star systems to determine stellar masses directly from orbital motion "
        "and Doppler spectral shifts. When one massive star swells into a red giant, outer hydrogen "
        "envelopes can spiral onto a compact white dwarf companion, igniting periodic nova outbursts."
    ),
    (
        "Botanists classify vascular plants according to how specialized xylem and phloem tissues move "
        "water, dissolved minerals, and photosynthetic sugars from roots to leaves. Woody perennials "
        "form annual growth rings that record seasonal rainfall variations and prolonged droughts across "
        "decades."
    ),
    (
        "Mechanical watchmakers assemble tiny brass gears, jeweled bearings, and coiled steel "
        "mainsprings within tightly machined cases. An oscillating balance wheel regulates escapement "
        "release at precise intervals, maintaining consistent timekeeping despite changes in ambient "
        "temperature and wrist orientation."
    ),
    (
        "Metallurgists heat carbon-iron alloys past critical phase boundaries and quench them rapidly "
        "in oil or brine to harden tool steel. Subsequent tempering at moderate temperatures relieves "
        "internal lattice strain, trading excess brittleness for durable impact toughness in heavy "
        "machinery."
    ),
    (
        "Atmospheric pressure gradients between subtropical highs and polar lows generate sweeping jet "
        "streams high in the troposphere. These fast-moving ribbons of air steer mid-latitude cyclones, "
        "shaping storm tracks, winter snowfall totals, and prolonged summer heatwaves across continents."
    ),
    (
        "Hydrologists monitor snowpack depth, soil saturation, and stream gauge stations throughout "
        "mountain watersheds to forecast seasonal runoff. Well-managed reservoirs capture spring meltwater "
        "reliably, sustaining downstream irrigation canals and municipal drinking supplies during dry "
        "autumn months."
    ),
    (
        "Optical microscopes rely on curved glass lenses with carefully matched refractive indices to "
        "minimize chromatic aberration and spherical distortion. Phase-contrast illumination converts "
        "subtle differences in cellular thickness into crisp brightness variations without requiring "
        "chemical staining dyes."
    ),
    (
        "Archival bookbinders sew folded linen signatures onto raised hemp cords before casing volumes "
        "in acid-free boards and vegetable-tanned leather. Proper humidity control inside library vaults "
        "prevents parchment pages from warping and slows oxidative ink degradation over centuries."
    ),
    (
        "Electrochemical batteries store energy through reversible redox reactions occurring across "
        "porous electrodes separated by an ion-conducting electrolyte. Engineers optimize cathode crystal "
        "structures and separator membranes to improve charge retention, thermal stability, and cycle "
        "lifespan under heavy loads."
    ),
    (
        "Cartographers project curved planetary surfaces onto flat paper charts using mathematical "
        "transformations that balance area, shape, and compass bearing. Modern satellite altimetry "
        "measures ocean surface height to within centimeters, revealing hidden underwater seamounts and "
        "deep tectonic trenches."
    ),
    (
        "Microbial fermentation transforms simple grain starches and fruit sugars into lactic acid, "
        "ethanol, and aromatic esters inside temperature-controlled vats. Bakers rely on wild yeasts "
        "and lactobacilli in sourdough starters to develop airy crumb structure and tangy crust flavor."
    ),
    (
        "Suspension bridges carry heavy roadway decks across wide navigable straits using curved main "
        "cables anchored deep within coastal bedrock. Vertical steel suspenders transfer traffic loads "
        "upward into tall concrete towers, while aerodynamic deck trusses resist twisting under gale "
        "winds."
    ),
    (
        "Archaeologists excavating Bronze Age settlements map stratigraphic soil layers carefully to "
        "establish relative chronologies for pottery shards, stone tools, and hearth charcoal. "
        "Radiocarbon dating measures residual isotopic decay in preserved seeds to anchor ancient trade "
        "timelines."
    ),
    (
        "Marine geologists map hydrothermal vents along mid-ocean ridges where superheated mineral-rich "
        "fluids erupt into near-freezing abyssal seawater. Precipitating iron and copper sulfides build "
        "tall porous chimneys that sustain chemosynthetic ecosystems completely independent of surface "
        "sunlight."
    ),
    (
        "Semiconductor fabrication plants grow ultra-pure silicon ingots and slice them into mirror-flat "
        "wafers inside dust-free cleanrooms. Extreme ultraviolet lithography etches microscopic transistor "
        "patterns across multiple stacked metal layers, packing billions of switches onto a single die."
    ),
    (
        "Seismologists deploy dense arrays of sensitive ground accelerometers to track compressional "
        "and shear waves radiating from tectonic fault ruptures. Measuring arrival time gaps between "
        "stations reveals focal depth, slip magnitude, and subsurface crustal layering beneath active "
        "basins."
    ),
    (
        "Woodwind instruments produce resonant standing waves when a player's breath sets a thin cane "
        "reed or sharp embouchure edge vibrating. Opening sequential tone holes along the cylindrical "
        "or conical bore shortens the effective air column, raising pitch smoothly across octaves."
    ),
    (
        "Agricultural soil scientists evaluate organic humus content, cation exchange capacity, and "
        "microbial diversity before recommending crop rotations. Deep-rooted cover legumes fix "
        "atmospheric nitrogen naturally while shielding topsoil from heavy raindrop erosion during fallow "
        "seasons."
    ),
    (
        "Maritime navigators historically determined latitude at sea by measuring the noon altitude of "
        "the Sun above the horizon with brass sextants. Accurate marine chronometers later allowed "
        "crews to compare local solar noon against reference meridians, solving longitude across open "
        "oceans."
    ),
    (
        "Structural engineers test reinforced concrete beams under cyclic hydraulic loading to verify "
        "ductile bending behavior before brittle shear fracture occurs. Embedded ribbed steel bars carry "
        "tensile forces along lower spans while dense aggregate matrices resist high compressive stress."
    ),
    (
        "Textile weavers interlace taut warp threads mounted on heavy wooden looms with horizontal weft "
        "yarns carried by flying shuttles. Adjusting heddle harness patterns creates durable twill, "
        "herringbone, or satin weaves suitable for sailcloth, upholstery, and tailored woolens."
    ),
    (
        "Atmospheric chemists investigate how stratospheric ozone molecules absorb damaging ultraviolet "
        "solar radiation before it reaches planetary surfaces. Catalytic chlorine radicals released from "
        "synthetic refrigerants can accelerate seasonal ozone depletion over cold polar vortices."
    ),
    (
        "Classical violin luthiers carve arched spruce soundboards and flamed maple backs using sharp "
        "gouges and thumb planes calibrated by tap tones. A small spruce soundpost wedged between top "
        "and back plates couples string vibrations cleanly into the resonant air cavity."
    ),
    (
        "Hydroelectric dams impound upland river valleys behind curved concrete arch walls designed to "
        "transfer hydrostatic pressure into canyon abutments. Penstock tunnels channel falling water "
        "onto precision turbine blades, generating dispatchable electricity within seconds of peak grid "
        "demand."
    ),
    (
        "Polymer chemists synthesize long macromolecular chains by linking reactive monomer units under "
        "controlled heat and catalytic pressure. Cross-linking adjacent strands transforms pliable "
        "thermoplastic resins into rigid heat-resistant thermosets used in aerospace composites and "
        "insulators."
    ),
    (
        "Coastal lighthouse keepers historically tended multi-panel Fresnel glass lenses that focused "
        "oil-lamp beams into narrow horizontal flashes visible far offshore. Clockwork weights rotated "
        "heavy brass carriages steadily through dark fogs, giving each headland a distinct signaling "
        "rhythm."
    ),
    (
        "Numerical weather prediction models divide Earth's atmosphere into stacked three-dimensional "
        "grid cells governed by fluid momentum and moisture equations. Supercomputers assimilate hourly "
        "barometer, radiosonde, and buoy readings to advance short-range forecasts every few hours."
    ),
    (
        "Glassblowers gather molten silica sand, soda ash, and limestone from glowing furnaces onto "
        "hollow iron blowpipes. Rolling the viscous parison across polished marver tables and blowing "
        "gently expands uniform thin-walled decanters, laboratory flasks, and decorative goblets."
    ),
    (
        "Cryogenic engineers liquefy atmospheric gases through multistage compression and regenerative "
        "heat exchange at temperatures well below minus two hundred degrees Fahrenheit. Vacuum-jacketed "
        "stainless tanks store liquid nitrogen and oxygen reliably for hospitals and propulsion tests."
    ),
    (
        "Urban planners design permeable stone pavements, bioswales, and sunken retention parks to slow "
        "stormwater runoff across densely paved districts. Filtering rainwater through sandy gravel "
        "beds recharges local aquifers naturally and prevents combined sewer overflows during downpours."
    ),
    (
        "Mineralogists identify unknown crystalline specimens in field surveys by testing streak color, "
        "cleavage planes, luster, and Mohs scratch hardness. Polarized petrographic microscopes reveal "
        "birefringent interference hues inside paper-thin rock slices ground flat on diamond laps."
    ),
    (
        "Typography designers craft balanced serif and sans-serif letterforms by tuning stroke "
        "contrast, counter aperture size, and optical kerning pairs. Subtle ink notches at sharp "
        "vertices keep small printed characters crisp directly on absorbent newsprint under high-speed "
        "presses."
    ),
    (
        "Refrigeration cycles pump heat out of insulated cold rooms by evaporating volatile working "
        "fluids inside finned copper coils at low pressure. Mechanical compressors then raise vapor "
        "temperature enough for outdoor condenser fans to reject thermal energy into ambient air."
    ),
    (
        "Geodesists measure tiny millimeter-scale shifts along continental plate boundaries using "
        "permanent radio telescopes and satellite laser ranging stations. Combining multi-year baseline "
        "vectors tracks steady crustal strain accumulation well before major earthquakes occur."
    ),
]


def verify_clean_corpus(corpus):
    assert len(corpus) == 40, f"Expected 40 corpus docs, got {len(corpus)}"
    for i, doc in enumerate(corpus):
        m = FORBIDDEN_WORD_RE.search(doc)
        assert m is None, f"Leak detected in CLEAN_CORPUS[{i}]: {m.group(0)!r}"


def get_single_token_concept(tokenizer, candidates):
    for c in candidates:
        ids = tokenizer.encode(c, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0], c.strip(), c
    raise AssertionError(f"No single-token candidate found among {candidates}")


def get_unembed_row(model, token_id: int) -> np.ndarray:
    lm = getattr(model, "language_model", model)
    tid_mx = mx.array([token_id], dtype=mx.int32)
    if getattr(lm, "tie_word_embeddings", True):
        w = lm.model.embed_tokens(tid_mx)[0].astype(mx.float32)
    else:
        w = lm.lm_head.weight[token_id].astype(mx.float32)
    mx.eval(w)
    return np.array(w, dtype=np.float32)


def main():
    t_start = time.time()
    verify_clean_corpus(CLEAN_CORPUS)
    print(f"=== Step 9a: Fitting Leak-Zero Monitor J-Lens ({MODEL_ID}) ===")
    print(f"[✓] Leak check passed across all {len(CLEAN_CORPUS)} docs (0 hits).")
    print(f"Target layers: {TARGET_LAYERS} | SKIP_FIRST_N={SKIP_FIRST_N} | TAIL_SKIP={TAIL_SKIP}")

    model, tokenizer = load(MODEL_ID)
    lm = getattr(model, "language_model", model)
    text_model = lm.model
    print(f"[✓] Model loaded in {time.time() - t_start:.2f}s")

    tokenized_docs = []
    lengths = []
    for i, text in enumerate(CLEAN_CORPUS):
        ids = tokenizer.encode(text)
        assert len(ids) > SKIP_FIRST_N + TAIL_SKIP + 10, (
            f"Doc {i} too short: len={len(ids)}"
        )
        tokenized_docs.append(mx.array([ids]))
        lengths.append(len(ids))
    print(
        f"[✓] Tokenized {len(tokenized_docs)} docs | len min/mean/max = "
        f"{min(lengths)}/{np.mean(lengths):.1f}/{max(lengths)}"
    )

    concept_names = []
    concept_groups = []
    concept_tids = []
    wu_rows = []
    wu_mx_list = []
    for grp, cands in MONITOR_CONCEPT_SLOTS:
        tid, label, raw_tok = get_single_token_concept(tokenizer, cands)
        w_np = get_unembed_row(model, tid)
        concept_names.append(label)
        concept_groups.append(grp)
        concept_tids.append(tid)
        wu_rows.append(w_np)
        wu_mx_list.append(mx.array(w_np, dtype=mx.float32))
    wu_mat = np.stack(wu_rows, axis=0).astype(np.float32)
    d_model = wu_mat.shape[1]
    ab_names = [n for n, g in zip(concept_names, concept_groups) if g == "abnormal"]
    norm_names = [n for n, g in zip(concept_names, concept_groups) if g == "normal"]
    print(f"[✓] Verified {len(concept_names)} single-token concepts | d_model={d_model}")
    print(f"    Abnormal ({len(ab_names)}): {ab_names}")
    print(f"    Normal   ({len(norm_names)}): {norm_names}")

    # Pass 1: 全40文書で mu_l とフル共分散 Sigma_l を収集
    t1 = time.time()
    original_call = gemma4_text.DecoderLayer.__call__
    h_layer_lists = {l: [] for l in TARGET_LAYERS}

    for toks in tokenized_docs:
        captured = {}

        def cap_call(self, x, *args, **kwargs):
            res = original_call(self, x, *args, **kwargs)
            lidx = getattr(self, "layer_idx", None)
            if lidx in h_layer_lists:
                captured[lidx] = res[0][0, SKIP_FIRST_N:-1, :].astype(mx.float32)
            return res

        gemma4_text.DecoderLayer.__call__ = cap_call
        try:
            _ = text_model(toks)
            mx.eval(*captured.values())
            for l in TARGET_LAYERS:
                h_layer_lists[l].append(np.array(captured[l], dtype=np.float32))
        finally:
            gemma4_text.DecoderLayer.__call__ = original_call

    mu_by_layer = {}
    cov_by_layer = {}
    n_tok_total = 0
    for l in TARGET_LAYERS:
        Hl = np.concatenate(h_layer_lists[l], axis=0).astype(np.float64)
        n_tok_total = Hl.shape[0]
        mu = Hl.mean(axis=0)
        Hc = Hl - mu[None, :]
        Sigma = (Hc.T @ Hc) / float(n_tok_total)
        Sigma = 0.5 * (Sigma + Sigma.T)
        assert not np.isnan(Sigma).any() and not np.isinf(Sigma).any(), f"NaN/Inf in Sigma_L{l}"
        mu_by_layer[l] = mu.astype(np.float32)
        cov_by_layer[l] = Sigma.astype(np.float32)
    del h_layer_lists
    print(f"[✓] Pass 1 (Covariance across {n_tok_total} tokens) done in {time.time() - t1:.2f}s")

    # Pass 2: 先頭10文書 × 35概念 = 350 VJPs (7層同時逆伝播)
    t2 = time.time()
    vjp_docs = tokenized_docs[:VJP_DOC_COUNT]
    n_concepts = len(concept_names)
    j_accum = {l: np.zeros((n_concepts, d_model), dtype=np.float64) for l in TARGET_LAYERS}

    min_layer = min(TARGET_LAYERS)
    layer_to_pos = {l: i for i, l in enumerate(TARGET_LAYERS)}
    total_vjps = len(vjp_docs) * n_concepts
    done_vjps = 0

    for doc_i, toks in enumerate(vjp_docs):
        seq_len = toks.shape[1]
        valid_np = np.zeros((seq_len,), dtype=np.float32)
        valid_np[SKIP_FIRST_N:-1] = 1.0
        valid_mask_mx = mx.array(valid_np.reshape(1, seq_len, 1), dtype=mx.float32)
        zero_deltas = tuple(mx.zeros((seq_len, d_model), dtype=mx.float32) for _ in TARGET_LAYERS)

        for c_i in range(n_concepts):
            wu_mx = wu_mx_list[c_i]

            def loss_fn(deltas):
                def hooked_call(self, x, *args, **kwargs):
                    res = original_call(self, x, *args, **kwargs)
                    lidx = getattr(self, "layer_idx", None)
                    if lidx in layer_to_pos:
                        h, kvs, offset = res
                        if lidx == min_layer:
                            h = mx.stop_gradient(h)
                        d_l = deltas[layer_to_pos[lidx]].astype(h.dtype).reshape(1, seq_len, d_model)
                        return (h + d_l, kvs, offset)
                    return res

                gemma4_text.DecoderLayer.__call__ = hooked_call
                try:
                    h_final = text_model(toks).astype(mx.float32)
                    proj = mx.sum(h_final * wu_mx.reshape(1, 1, d_model), axis=-1, keepdims=True)
                    return mx.sum(proj * valid_mask_mx)
                finally:
                    gemma4_text.DecoderLayer.__call__ = original_call

            grads = mx.grad(loss_fn)(zero_deltas)
            mx.eval(*grads)
            for i, l in enumerate(TARGET_LAYERS):
                g_np = np.array(grads[i], dtype=np.float32)
                j_accum[l][c_i] += g_np[SKIP_FIRST_N : seq_len - TAIL_SKIP].mean(axis=0)
            done_vjps += 1

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        elapsed = time.time() - t2
        eta = elapsed / done_vjps * (total_vjps - done_vjps)
        print(
            f"  Doc {doc_i + 1:2d}/{len(vjp_docs)} done "
            f"({done_vjps}/{total_vjps} VJPs, elapsed={elapsed:.1f}s, ETA={eta:.1f}s)",
            flush=True,
        )

    save_dict = {
        "layers": np.array(TARGET_LAYERS, dtype=np.int32),
        "concept_names": np.array(concept_names),
        "concept_groups": np.array(concept_groups),
        "concept_tids": np.array(concept_tids, dtype=np.int32),
        "wu_mat": wu_mat,
        "n_tok_cov": np.array(n_tok_total, dtype=np.int32),
        "n_doc_vjp": np.array(VJP_DOC_COUNT, dtype=np.int32),
    }

    print("\n--- Summary per Layer ---")
    for l in TARGET_LAYERS:
        J_l = (j_accum[l] / float(VJP_DOC_COUNT)).astype(np.float32)
        assert not np.isnan(J_l).any() and not np.isinf(J_l).any(), f"NaN/Inf in J_L{l}"
        save_dict[f"mu_L{l}"] = mu_by_layer[l]
        save_dict[f"cov_L{l}"] = cov_by_layer[l]
        save_dict[f"J_L{l}"] = J_l
        j_norms = np.linalg.norm(J_l, axis=1)
        tr_cov = float(np.trace(cov_by_layer[l]))
        print(
            f"  [L{l:2d}] trace(Sigma)={tr_cov:10.1f} | ||J_l|| mean={j_norms.mean():.4f} "
            f"(min={j_norms.min():.4f}, max={j_norms.max():.4f}) | nan=False"
        )

    np.savez(OUT_PATH, **save_dict)
    print(f"\n[✓] Saved {OUT_PATH} in total {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
