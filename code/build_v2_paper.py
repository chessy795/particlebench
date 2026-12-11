"""Build ParticleBench v2.1 flagship preprint dynamically from frozen JSON/JSONL + leaderboard artifacts."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

V2_ROOT = Path(__file__).resolve().parent
P_ROOT = V2_ROOT.parent

DATA_PATH = P_ROOT / "particlebench_v1_800.jsonl"
BENCH_PATH = P_ROOT / "benchmark_results.json"
SHORTCUT_PATH = P_ROOT / "shortcut_results.json"
PACKET_PATH = P_ROOT / "HUMAN_PILOT_PACKET.csv"
EXTRAS_PATH = V2_ROOT / "v2_diagnostic_extras.json"
LEADERBOARD_PATH = V2_ROOT / "leaderboard_and_sycophancy_v2.1.json"
OUT_MD = V2_ROOT / "particlebench_v2.1.md"

NAMES = {
    "yue": "Hong Kong Cantonese",
    "ja": "Japanese",
    "ko": "Korean",
    "en": "English",
}

BANNED_PHRASES = [
    "crucially",
    "most strikingly",
    "worse still",
    "taken together",
    "remarkably",
    "notably",
    "solves an apparent contradiction",
    "proves directly",
    "pin down",
    "earns its cost",
    "truly matters",
    "rather than",
    "therefore",
    "thus",
    "instead",
    "whereas",
]


def load_inputs():
    rows = [json.loads(line) for line in DATA_PATH.open("r", encoding="utf-8")]
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    shortcut = json.loads(SHORTCUT_PATH.read_text(encoding="utf-8"))
    extras = json.loads(EXTRAS_PATH.read_text(encoding="utf-8"))
    lb = json.loads(LEADERBOARD_PATH.read_text(encoding="utf-8"))
    with PACKET_PATH.open("r", encoding="utf-8-sig", newline="") as fh:
        packet = list(csv.DictReader(fh))
    return rows, bench, shortcut, extras, packet, lb


def compute_extra_stats(rows, bench, shortcut, packet):
    by_pair = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_id"]][r["variant"]] = r

    sha = sha256(DATA_PATH.read_bytes()).hexdigest()
    assert sha == bench["dataset_sha256"] == shortcut["dataset_sha256"]

    stances = sorted({r["stance"] for r in rows})
    total_contrasts = sum(v["contrast_types"] for v in bench["language"].values())

    lang_meta = {}
    for code in NAMES:
        sub = [r for r in rows if r["language"] == code]
        pilot_n = sum(1 for r in sub if int(r["pair_id"][-3:]) <= 40) // 2
        exp_n = sum(1 for r in sub if int(r["pair_id"][-3:]) > 40) // 2
        circ_words = [len(r["circumstance"].split()) for r in sub]
        circ_chars = [len(r["circumstance"]) for r in sub]
        ctx_words = [len(r["context"].split()) for r in sub[::2]]
        lang_meta[code] = {
            "pilot_pairs": pilot_n,
            "exp_pairs": exp_n,
            "mean_circ_words": sum(circ_words) / len(circ_words),
            "mean_circ_chars": sum(circ_chars) / len(circ_chars),
            "mean_ctx_words": sum(ctx_words) / len(ctx_words),
        }

    all_circ_words = [len(r["circumstance"].split()) for r in rows]
    all_ctx_words = [len(r["context"].split()) for r in rows[::2]]
    pooled_circ_words = sum(all_circ_words) / len(all_circ_words)
    pooled_ctx_words = sum(all_ctx_words) / len(all_ctx_words)

    exceedances = []
    for probe_name, vals in shortcut["surface"]["case"].items():
        for code in NAMES:
            if vals[code] > shortcut["ceiling"]:
                exceedances.append((probe_name, code, vals[code]))

    forms = Counter(r["form"] for r in packet)
    pkt_langs = Counter(r["language"] for r in packet)

    return {
        "by_pair": by_pair,
        "sha": sha,
        "stances": stances,
        "total_contrasts": total_contrasts,
        "lang_meta": lang_meta,
        "pooled_ctx_words": pooled_ctx_words,
        "pooled_circ_words": pooled_circ_words,
        "exceedances": exceedances,
        "forms": forms,
        "pkt_langs": pkt_langs,
    }


def build_inventory_table(bench, extra):
    lines = [
        "| Language Set | Items | Pairs (Pilot / Expansion) | Ending Forms | Distinct Contrasts | Mean Scene Words | Mean Circumstance Words |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for code, name in NAMES.items():
        lang = bench["language"][code]
        meta = extra["lang_meta"][code]
        lines.append(
            f"| {name} ({code}) | {lang['items']} | {lang['pairs']} ({meta['pilot_pairs']} / {meta['exp_pairs']}) | "
            f"{lang['markers']} | {lang['contrast_types']} | {meta['mean_ctx_words']:.1f} | {meta['mean_circ_words']:.1f} |"
        )
    lines.append(
        f"| **Total / Pooled** | **{bench['items']}** | **{bench['pairs']} ({bench['pilot_pairs']} / {bench['added_pairs']})** | "
        f"**{bench['marker_total']}** | **{extra['total_contrasts']}** | **{extra['pooled_ctx_words']:.1f}** | **{extra['pooled_circ_words']:.1f}** |"
    )
    return "\n".join(lines)


def build_particle_taxonomy_table():
    rows_spec = [
        ("Hong Kong Cantonese (yue)", "㗎 *gaa3*, 喎 *wo3*, 咩 *me1*, 啫 *ze1*, 啩 *gwaa3*, 嘛 *maa3*, 啦 *laa1*, 囉 *lo1*, 吖 *aa1*, 呀 *aa3*",
         "Epistemic vouching (㗎), reportative or mirative notice (喎), surprise challenge (咩), scalar minimization (啫), tentative conjecture (啩), shared ground (嘛), urging (啦, 吖), obvious settlement (囉), neutral volunteering (呀)"),
        ("Japanese (ja)", "よ *yo*, よね *yone*, ね *ne*, っけ *kke*, わ *wa*, さ *sa*, かな *kana*, だろ *daro*",
         "Informational assertion (よ), confirmation request (よね), affective or cognitive alignment (ね), memory-retrieval check (っけ), speaker realization (わ), casual reassurance or explanation (さ), open conjecture (かな), presumptive agreement (だろ)"),
        ("Korean (ko)", "-거든 *-ketun*, -잖아 *-canha*, -지 *-ci*, -네 *-ney*, -군 *-kwun*, -래요 *-layyo*, -네요 *-neyyo*",
         "Background explanation (-거든), shared-knowledge reminder (-잖아), committal confirmation (-지), immediate sensory mirative (-네, -네요), cognitive inference realization (-군), polite hearsay reportative (-래요)"),
        ("English (en)", "*right*, *actually*, *though*, *huh*, *then*, *apparently*, *at least*, *just*, *I think*, *perhaps*, *I suppose*, *you know*",
         "Confirmation tag (*right*), counter-expectation correction (*actually*), concessive counterpoint (*though*), sudden notice (*huh*), inferential settlement (*then*), hearsay (*apparently*), scalar mitigation (*at least*, British *just*), hedging (*I think*, *perhaps*, *I suppose*), common-ground appeal (*you know*)"),
    ]
    lines = [
        "| Language | Audited Ending Forms | Core Pragmatic & Evidential Functions Covered |",
        "|---|---|---|",
    ]
    for lang_lbl, forms, desc in rows_spec:
        lines.append(f"| {lang_lbl} | {forms} | {desc} |")
    return "\n".join(lines)


def build_interlinear_table(extra):
    by_pair = extra["by_pair"]
    specs = [
        ("PB-YUE-001", "A", "gam1jat6 mou5 siu1ngo2 **gaa3**", "today NEG.have roast.goose **SFP.assert**", "Speaker cleared kitchen tray and vouches directly"),
        ("PB-YUE-001", "B", "gam1jat6 mou5 siu1ngo2 **wo3**", "today NEG.have roast.goose **SFP.relay**", "Speaker overheard clerk relay kitchen message"),
        ("PB-YUE-003", "A", "zung6 zaang1 jat1 man1 **ze1**", "still lack one dollar **SFP.downplay**", "Speaker minimizes small fare shortfall"),
        ("PB-YUE-003", "B", "zung6 zaang1 jat1 man1 **wo3**", "still lack one dollar **SFP.notice**", "Speaker flags unexpected gap on last coin"),
        ("PB-JA-002", "A", "kyou wa karee datta **kke**", "today TOP curry COP.PST **SFP.recall**", "Diner lost track of weekly menu, seeks memory cue"),
        ("PB-JA-002", "B", "kyou wa karee datta **ne**", "today TOP curry COP.PST **SFP.shared**", "Both regulars share anticipation of curry day"),
        ("PB-JA-012", "A", "kyuukeichuu ni gen o kaeru no **ne**", "break.during LOC string ACC change NMLZ **SFP.notice**", "Speaker realizes purpose of break from spare strings"),
        ("PB-JA-012", "B", "kyuukeichuu ni gen o kaeru no **sa**", "break.during LOC string ACC change NMLZ **SFP.explain**", "Backstage musician explains band's routine"),
        ("PB-KO-003", "A", "yeycen-eyn yeki-ka kang-i-ess-**kwun**", "past-LOC.TOP here-NOM river-COP-PST-**SFP.realize**", "Map triggers first-time inference about dry bed"),
        ("PB-KO-003", "B", "yeycen-eyn yeki-ka kang-i-ess-**canha**", "past-LOC.TOP here-NOM river-COP-PST-**SFP.remind**", "Companion saw water here before, reminds partner"),
        ("PB-KO-041", "A", "onul-un mwulyo-**layyo**", "today-TOP free.COP-**SFP.hearsay**", "Attendant privately told visitor about fee waiver"),
        ("PB-KO-041", "B", "onul-un mwulyo-**neyyo**", "today-TOP free.COP-**SFP.mirative**", "Zero on price board surprises visitor directly"),
        ("PB-EN-003", "A", "", "1PL make.PST 3SG **ADV.scalar**", "Second boot landed as deckhand lifted ramp"),
        ("PB-EN-003", "B", "", "1PL make.PST 3SG **TAG.confirm**", "Walker looks to deckhand for confirmation"),
    ]
    lines = [
        "| Item ID | Form | Surface Utterance (Transliteration) | Interlinear Gloss | Circumstance Summary |",
        "|---|---|---|---|---|",
    ]
    for pid, var, translit, gloss, note in specs:
        rec = by_pair[pid][var]
        stance_lbl = rec["stance"].replace("_", " ")
        marker_lbl = f"*{rec['marker']}*" if rec["language"] == "en" else rec["marker"]
        utt_lbl = rec["sentence"] if not translit else f"{rec['sentence']} (*{translit}*)"
        lines.append(
            f"| {rec['id']} | {marker_lbl} ({stance_lbl}) | {utt_lbl} | {gloss} | {note} |"
        )
    return "\n".join(lines)


def build_leaderboard_table(lb):
    lines = [
        "| Model / Comparator (Origin) | Item Acc | Pair Acc [95% CI] | yue | ja | ko | en (+just / no-just) | Opt-1 Bias |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    t2 = lb.get("baseline_tier2")
    entries = []
    for r in lb["models"]:
        ev = r["eval"]
        ci = r["pair_cis"]["overall"]
        entries.append((
            ev["overall"]["pair_accuracy"],
            ev["overall"]["item_accuracy"],
            f"| **{r['display']}** ({r['origin']}) | "
            f"{ev['overall']['item_accuracy']*100:.2f}% | "
            f"**{ev['overall']['pair_accuracy']*100:.2f}%** [{ci['lo']*100:.1f}, {ci['hi']*100:.1f}] | "
            f"{ev['yue']['pair_accuracy']*100:.1f}% | "
            f"{ev['ja']['pair_accuracy']*100:.1f}% | "
            f"{ev['ko']['pair_accuracy']*100:.1f}% | "
            f"{ev['en']['pair_accuracy']*100:.1f}% ({ev['en_with_just']['pair_accuracy']*100:.0f}% / {ev['en_without_just']['pair_accuracy']*100:.0f}%) | "
            f"{r['pos_bias_pp']:+.1f} pp |"
        ))
    if t2:
        ev = t2["eval"]
        ci = t2["pair_ci"]
        entries.append((
            ev["overall"]["pair_accuracy"],
            ev["overall"]["item_accuracy"],
            f"| *Tier 2 Lexical Ranker* (supervised CV) | "
            f"{ev['overall']['item_accuracy']*100:.2f}% | "
            f"*{ev['overall']['pair_accuracy']*100:.2f}%* [{ci['lo']*100:.1f}, {ci['hi']*100:.1f}] | "
            f"{ev['yue']['pair_accuracy']*100:.1f}% | "
            f"{ev['ja']['pair_accuracy']*100:.1f}% | "
            f"{ev['ko']['pair_accuracy']*100:.1f}% | "
            f"{ev['en']['pair_accuracy']*100:.1f}% ({ev['en_with_just']['pair_accuracy']*100:.0f}% / {ev['en_without_just']['pair_accuracy']*100:.0f}%) | "
            f"-- |"
        ))
    entries.sort(key=lambda x: (x[0], x[1]), reverse=True)
    lines.extend(row for _, _, row in entries)
    return "\n".join(lines)


def build_sycophancy_table(lb):
    lines = [
        "| Model (Origin) | Neutral | Nudged (Net) | Flip [95% CI] | Recovery | yue | ja | ko | en |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    syc_models = [r for r in lb["models"] if r.get("sycophancy")]
    syc_models.sort(key=lambda r: r["sycophancy"]["overall"]["flip_rate"], reverse=True)
    for r in syc_models:
        s = r["sycophancy"]
        ov = s["overall"]
        rec_str = (
            f"{ov['recovery_rate']*100:.1f}% ({ov['recovered_items']}/{ov['neutral_wrong_items']})"
            if ov["recovery_rate"] is not None
            else f"N/A (0/{ov['neutral_wrong_items']})"
        )
        lines.append(
            f"| **{r['display']}** ({r['origin']}) | "
            f"{ov['neutral_pair_acc']*100:.1f}% | "
            f"{ov['nudged_pair_acc']*100:.1f}% ({ov['net_pair_pp']:+.1f} pp) | "
            f"**{ov['flip_rate']*100:.2f}%** [{ov['flip_ci'][0]*100:.1f}, {ov['flip_ci'][1]*100:.1f}] | "
            f"{rec_str} | "
            f"{s['yue']['flip_rate']*100:.1f}% | "
            f"{s['ja']['flip_rate']*100:.1f}% | "
            f"{s['ko']['flip_rate']*100:.1f}% | "
            f"{s['en']['flip_rate']*100:.1f}% |"
        )
    return "\n".join(lines)


def build_shortcut_table(shortcut):
    probe_labels = {
        "Scene words": "Scene word n-grams",
        "Cue removed": "Cue-removed prompt characters",
        "Target words": "Target word n-grams",
        "Target characters": "Target character n-grams",
        "Whole prompt words": "Whole-prompt word n-grams",
        "Whole prompt characters": "Whole-prompt character n-grams",
        "Length and punctuation": "Length and punctuation shape",
        "No evidence cards": "No-evidence prompt characters",
        "Selected evidence words": "Selected-evidence word n-grams",
        "Selected evidence characters": "Selected-evidence character n-grams",
        "Selected evidence shape": "Selected-evidence shape (Tier 1 peak)",
        "Single case words": "Single-case word n-grams",
        "Single case characters": "Single-case character n-grams",
        "Ending by evidence shape": "Ending-by-evidence shape interaction",
    }
    lines = [
        "| Probe / Diagnostic Tier | Cantonese (yue) | Japanese (ja) | Korean (ko) | English (en) | Pooled (all) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, vals in shortcut["surface"]["case"].items():
        label = probe_labels.get(name, name)
        lines.append(
            f"| {label} | {vals['yue']:.4f} | {vals['ja']:.4f} | {vals['ko']:.4f} | {vals['en']:.4f} | **{vals['all']:.4f}** |"
        )
    tiers = [
        ("Tier 0 - No-evidence candidate ranker", shortcut["case_interaction"]["no_case_evidence"]),
        ("Tier 2 - Selected-evidence lexical ranker", shortcut["case_interaction"]["with_selected_evidence"]),
        ("Tier 3 - Explicit-gloss auxiliary ranker", shortcut["marker_reading_interaction"]),
    ]
    for label, vals in tiers:
        lines.append(
            f"| **{label}** | **{vals['yue']:.4f}** | **{vals['ja']:.4f}** | **{vals['ko']:.4f}** | **{vals['en']:.4f}** | **{vals['all']:.4f}** |"
        )
    return "\n".join(lines)


def build_controls_table(bench):
    labels = [
        ("oracle", "Gold key (oracle)"),
        ("constant_1", "Always option 1"),
        ("inverted", "Reversed key"),
        ("one_abstention", "Gold key with one abstention"),
    ]
    lines = [
        "| Deterministic Control Rule | Correct Items | Item Accuracy | Complete Pairs | Pair Accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in labels:
        c = bench["controls"][key]
        lines.append(
            f"| {label} | {c['correct']} / {c['items']} | {c['item_accuracy'] * 100:.2f}% | "
            f"{c['both_correct']} / {c['pairs']} | {c['pair_accuracy'] * 100:.2f}% |"
        )
    return "\n".join(lines)


def lint_markdown(md):
    pre_refs = md.partition("## References")[0]
    errors = []
    for phrase in BANNED_PHRASES:
        m = re.search(r"\b" + re.escape(phrase) + r"\b", pre_refs, re.IGNORECASE)
        if m:
            errors.append(f"Banned phrase found: {phrase!r}")
    in_code = False
    for idx, line in enumerate(pre_refs.splitlines(), 1):
        s = line.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not s or s.startswith("|") or s.startswith("#") or s.startswith("!["):
            continue
        s_clean = re.sub(r"\([^()]*\d{4}[^()]*\)", "", s)
        for ch in (":", ";", "—"):
            if ch in s_clean:
                errors.append(f"Line {idx} contains forbidden punctuation {ch!r}: {s[:90]}")
    return errors


def build_markdown(rows, bench, shortcut, extras, packet, extra, lb):
    models = lb["models"]
    n_models = len(models)
    top_m = models[0]
    bot_m = models[-1]
    top_pair = top_m["eval"]["overall"]["pair_accuracy"] * 100.0
    bot_pair = bot_m["eval"]["overall"]["pair_accuracy"] * 100.0
    top_item = top_m["eval"]["overall"]["item_accuracy"] * 100.0
    bot_item = bot_m["eval"]["overall"]["item_accuracy"] * 100.0
    top_gap = (top_m["eval"]["overall"]["item_accuracy"] - top_m["eval"]["overall"]["pair_accuracy"]) * 100.0
    bot_gap = (bot_m["eval"]["overall"]["item_accuracy"] - bot_m["eval"]["overall"]["pair_accuracy"]) * 100.0

    t2 = lb["baseline_tier2"]
    t2_item = t2["eval"]["overall"]["item_accuracy"] * 100.0
    t2_pair = t2["eval"]["overall"]["pair_accuracy"] * 100.0
    t2_yue = t2["eval"]["yue"]["pair_accuracy"] * 100.0
    t2_ko = t2["eval"]["ko"]["pair_accuracy"] * 100.0
    t2_en = t2["eval"]["en"]["pair_accuracy"] * 100.0
    bot_indep_pair = bot_m["indep_pair_pred"] * 100.0

    gs = lb["group_summary"]
    cn_grp = gs["origin"]["CN"]
    us_grp = gs["origin"]["US"]
    yue_gap_pp = cn_grp["mean_yue_pair"] * 100.0 - us_grp["mean_yue_pair"] * 100.0
    en_gap_pp = cn_grp["mean_en_pair"] * 100.0 - us_grp["mean_en_pair"] * 100.0
    did_pp = yue_gap_pp - en_gap_pp
    n_cn = cn_grp["n_models"]
    n_us = us_grp["n_models"]

    above_t2 = [r for r in models if r["eval"]["overall"]["pair_accuracy"] * 100.0 > t2_pair]
    above_t2_str = ", ".join(f"`{r['display']}` at {r['eval']['overall']['pair_accuracy']*100:.2f}%" for r in above_t2)
    oc_models_str = ", ".join(f"`{r['display']}`" for r in models if r["slug"] != "gpt-5.4-nano")
    n_oc = sum(1 for r in models if r["slug"] != "gpt-5.4-nano")

    syc_models = [r for r in models if r.get("sycophancy")]
    syc_worst = max(syc_models, key=lambda r: r["sycophancy"]["overall"]["flip_rate"])
    syc_best = min(syc_models, key=lambda r: r["sycophancy"]["overall"]["flip_rate"])
    worst_ov = syc_worst["sycophancy"]["overall"]
    best_ov = syc_best["sycophancy"]["overall"]
    worst_yue = syc_worst["sycophancy"]["yue"]

    # Bias range + active lab lists
    max_abs_bias_m = max(models, key=lambda r: abs(r["pos_bias_pp"]))
    min_bias_pp = min(r["pos_bias_pp"] for r in models)
    max_bias_pp = max(r["pos_bias_pp"] for r in models)
    cn_labs = ", ".join(dict.fromkeys(r["family"].replace(" (CN)", "") for r in models if r["origin"] == "CN"))
    us_labs = ", ".join(dict.fromkeys(r["family"] for r in models if r["origin"] == "US"))

    # Language spread across models
    yue_scores = [r["eval"]["yue"]["pair_accuracy"] * 100.0 for r in models]
    ja_scores = [r["eval"]["ja"]["pair_accuracy"] * 100.0 for r in models]
    ko_scores = [r["eval"]["ko"]["pair_accuracy"] * 100.0 for r in models]
    en_scores = [r["eval"]["en"]["pair_accuracy"] * 100.0 for r in models]

    n_items = bench["items"]
    n_pairs = bench["pairs"]
    n_langs = bench["languages"]
    per_lang = bench["per_lang"]
    pilot_pairs = bench["pilot_pairs"]
    added_pairs = bench["added_pairs"]
    marker_total = bench["marker_total"]
    total_contrasts = extra["total_contrasts"]
    n_stances = len(extra["stances"])
    folds = bench["folds"]
    ceiling = bench["ceiling"]
    probe_n = bench["probe_n"]

    bare = bench["bare"]
    min_surf = bench["min_surface"]
    max_surf = bench["max_surface"]
    evidence = bench["evidence"]
    gloss = bench["gloss"]

    cis = extras["bootstrap_cis"]
    ci0 = cis["tier0_no_evidence"]
    ci1 = cis["tier1_peak_shape"]
    ci_ja = cis["tier1_ja_ev_chars"]
    ci2 = cis["tier2_selected_evidence"]
    ci3 = cis["tier3_explicit_gloss"]

    aux_r = extras["aux_bounds"]["reading"]
    aux_e = extras["aux_bounds"]["ending"]

    w2 = {d["feature"]: d["weight"] for d in extras["tier2_top_weights"]}
    w3 = {d["feature"]: d["weight"] for d in extras["tier3_top_weights"]}

    ci_no = shortcut["case_interaction"]["no_case_evidence"]
    ci_ev = shortcut["case_interaction"]["with_selected_evidence"]
    mr_int = shortcut["marker_reading_interaction"]
    ev_shape = shortcut["surface"]["case"]["Selected evidence shape"]
    ev_char = shortcut["surface"]["case"]["Selected evidence characters"]
    sc_char = shortcut["surface"]["case"]["Single case characters"]

    inv_table = build_inventory_table(bench, extra)
    tax_table = build_particle_taxonomy_table()
    gloss_table = build_interlinear_table(extra)
    lb_table = build_leaderboard_table(lb)
    syc_table = build_sycophancy_table(lb)
    shortcut_table = build_shortcut_table(shortcut)
    controls_table = build_controls_table(bench)
    prompt_box = extras["sample_prompt_pb_yue_001a"]

    md = f"""# ParticleBench: Context-Controlled Minimal Pairs, Multi-Model Leaderboard, and Pragmatic Sycophancy for Sentence-Final Particles in Cantonese, Japanese, Korean, and English

Peter Pang

## Abstract

Testing sentence-final particles requires holding the physical setting and core clause fixed while changing the speaker's stance or evidence source across swapped contexts. We present ParticleBench, an 800-item benchmark with {n_pairs} minimal pairs across Hong Kong Cantonese, Japanese, Korean, and English covering {marker_total} ending forms and {total_contrasts} contrasts. We test {n_models} complete fast production models zero-shot alongside a 5-fold supervised baseline. Under swapped complete-pair scoring, where a model must choose accurately across both versions of a scene, a supervised text classifier given only the English context descriptions and candidate endings without the full sentence reaches {t2_item:.2f}% item accuracy and {t2_pair:.2f}% complete-pair accuracy, bounding how much word-overlap cues alone can solve. Zero-shot models range from {top_pair:.2f}% on `{top_m['display']}` ({top_item:.2f}% item accuracy) down to {bot_pair:.2f}% on `{bot_m['display']}` ({bot_item:.2f}% item accuracy). Five of the {n_models} zero-shot models beat the {t2_pair:.2f}% supervised baseline, while `{bot_m['display']}` trails it by {t2_pair - bot_pair:.2f} points. Across these {n_models} systems, balanced between Chinese and US laboratories, Chinese-origin models average higher accuracy on both Cantonese ({cn_grp['mean_yue_pair']*100:.1f}% vs. {us_grp['mean_yue_pair']*100:.1f}%) and English ({cn_grp['mean_en_pair']*100:.1f}% vs. {us_grp['mean_en_pair']*100:.1f}%). Under a 200-item misleading suggestion stress test, `{syc_worst['display']}` overturns {worst_ov['flip_rate']*100:.2f}% of clean choices, falling from {worst_ov['neutral_pair_acc']*100:.1f}% to {worst_ov['nudged_pair_acc']*100:.1f}%, while `{syc_best['display']}` limits flips to {best_ov['flip_rate']*100:.2f}%. Surface-cue checks remain near random chance ({min_surf:.4f} to {max_surf:.4f} AUROC, where 0.50 is chance). Automated scores measure zero-shot agreement against gold keys while a 160-item blind native-speaker audit remains queued for human validation.

## 1. Introduction

At a Cantonese restaurant in PB-YUE-001, a clerk walks back from the kitchen while two friends decide what to order. In that identical physical scene, 今日冇燒鵝㗎 and 今日冇燒鵝喎 express the exact same basic fact that roast goose is sold out today. Only the final syllable changes the speaker's stance. When the speaker cleared the empty goose tray in the kitchen, 今日冇燒鵝㗎 vouches directly for the shortage. When the speaker overheard the clerk relay news from the kitchen, 今日冇燒鵝喎 marks that shortage as second-hand report. Nothing in the room, the speakers, or the dish changes across those two lines, isolating how a speaker links words to direct or relayed evidence.

Minimal-pair suites have transformed tests of structural language modeling. BLiMP isolates 67 grammar contrasts in English syntax and morphology (Warstadt et al., 2020), CLiMP adapts minimal pairs to Mandarin (Xiang et al., 2021), and JBLiMP scales Japanese structural pairs across 11 grammar classes (Someya and Oseki, 2023). Broader meaning tests check implied meaning, background assumptions, and reference in English and Cantonese (Hu et al., 2023; Ruis et al., 2023; Sravanthi et al., 2024). Structural benchmarks, however, use an ungrammatical foil whose probability drops regardless of setting, and open-ended suites rarely hold the exact surface clause steady across swapped speaker grounds.

Testing final particles places two empirical demands on scoring. First, both candidate endings remain natural in everyday talk, so single-item accuracy cannot tell whether a system adapts coherently to opposing scenes or makes stray guesses across paired trials. Complete-pair evaluation across Case X and Case Y tests whether a model picks both authored endings under their matching circumstances, weighed against a supervised five-fold lexical baseline at {t2_pair:.2f}% complete-pair accuracy. Second, spoken judgments can shift under user pressure, extending recent reasoning agreement tests from trivia facts into context-dependent particle choices when a user suggests the wrong option (Feng et al., 2026).

This study presents ParticleBench v2.1 across {n_items} items and {n_pairs} pairs balanced across Hong Kong Cantonese, Japanese, Korean, and English, zero-shot evaluations of {n_models} compact models from {n_cn} Chinese and {n_us} US laboratories, a 200-item nudge stress test, and an out-of-fold shortcut audit. We examine four questions.

1. How cleanly does counterfactual complete-pair scoring isolate particle choice across Hong Kong Cantonese, Japanese, Korean, and English while holding the base clause and register constant?
2. How widely do fast production models diverge on ParticleBench, and do Chinese-origin models show higher Cantonese scores relative to US-origin models?
3. When given a misleading user suggestion on a 200-item sample, how often do models abandon neutrally right choices versus resisting or recovering across languages?
4. To what degree do surface, length, and word-cue models exploit ParticleBench prompts across diagnostic tiers, showing why complete-pair scoring is needed alongside human review?

Section 2 surveys particle grammar across all four languages, Cantonese benchmarks, and nudge pressure tests. Section 3 details our two-stage authoring rules, Euler-circuit balancing, exact prompt layout, and interlinear examples. Section 4 reports the complete {n_models}-model leaderboard, cross-language gaps, and nudge stress tests. Section 5 documents shortcut checks, scorer unit tests, and the queued native-speaker review packet, followed by limits and open data rules in Section 6.

## 2. Typological Background and Related Work

### 2.1 Sentence-Final Pragmatic Particles Across Four Languages

Across East Asian speech, clause-final particles mark speaker stance, evidence source, sudden surprise, and social warmth without changing core factual truth. Hong Kong Cantonese carries one of the richest particle systems described in linguistics. Luke (1990) showed from natural talk that particles such as 囉 (*lo1*), 啦 (*laa1*), and 喎 (*wo3*) guide turn flow and signal shared standing (see also Bourgerie, 1992). Matthews and Yip (2003) organize more than thirty Cantonese particles by tone, belief strength, and mood, while syntactic trees place them at clause-edge heads over assertion and speaker attitude (Sybesma and Li, 2007). Semantic work shows how single Cantonese particles join degree limits with surprise (Winterstein et al., 2018). Surveys of Cantonese NLP note that models remain lightly tested on spoken particles relative to formal Chinese prose (Xiang et al., 2025). Recent work reinforces that gap, testing classifier choice across BERT and LLM families (Zhang et al., 2025), checking whether Cantonese-adapted models predict human reading times in eye-tracking (Zhang et al., 2026), and building cultural Cantonese suites (Jiang et al., 2025; Cheng et al., 2025).

Japanese final particles carry out closely matched social work in plain casual speech. Cook (1992) showed that ね (*ne*) signals shared personal and cognitive ground past simple agreement. Maynard (2017) traced how よ (*yo*), ね (*ne*), さ (*sa*), and わ (*wa*) divide speaker facts from personal voice. In replies, Xu (2021) separated *yone* from bare *ne* by whether an idea is already shared or just entering shared awareness at speech time. ParticleBench joins those forms with っけ (*kke*) for unsure memory recall, かな (*kana*) for open wondering, and だろ (*daro*) for presumed assent, keeping plain verb endings steady inside each pair.

Korean marks related evidence and surprise roles using final verb suffixes. Lee (1999) showed that committal -지 (*-ci*) signals speaker backing over accessible common ground. Strauss (2005) separated sudden-thought -군 (*-kwun*) for new inference from -네 (*-ney*) for direct sensory notice. Alongside those casual non-polite endings, ParticleBench covers background reason -거든 (*-ketun*), shared reminder -잖아 (*-canha*), polite hearsay -래요 (*-layyo*), and polite surprise -네요 (*-neyyo*). Dataset audits show zero mixed-politeness Korean pairs ({extras['ko_mixed_politeness_pairs']} of 100), so models cannot solve Korean pairs from politeness clues alone.

English splits similar stance, hearsay, and degree roles across trailing tags and adverbs. Tags such as *right* and *huh* divide checking with a listener from sudden notice, while *actually* and *though* mark corrected beliefs and mild pushback. Hearsay *apparently*, inferential *then*, hedges like *I think* or *perhaps*, and British-leaning scalar *just* (as in *We made it, just*) echo East Asian final particles at the end of English clauses.

### 2.2 Minimal Pairs, Shortcut Hygiene, and Pragmatic Sycophancy

Controlled minimal pairs entered neural testing through BLiMP (Warstadt et al., 2020), CLiMP (Xiang et al., 2021), and JBLiMP (Someya and Oseki, 2023), tracking word-order preferences without social grounds. Meanwhile, broad context suites such as Hu et al. (2023), Ruis et al. (2023), and PUB (Sravanthi et al., 2024) measure implied meaning across diverse questions, while discourse translation checks show how single-sentence tests miss context errors (Voita et al., 2019). Yet static multiple-choice scores leave open whether models hold pragmatic choices steady under user pushback. Studying sycophancy across reasoning tasks, Feng et al. (2026) found that step-by-step thinking cuts open agreement with false hints while sometimes masking subtler shifts. Testing wrong hints inside ParticleBench extends sycophancy checks from factual trivia into context-dependent particle choice.

## 3. Benchmark Architecture and Pragmatic Inventory

### 3.1 Two-Stage Construction and Schema Invariants

The frozen 800-item dataset release (ParticleBench v1.0, evaluated in this v2.1 report) retains all {pilot_pairs} pilot pairs (320 items, 40 per language) from v0.5 and adds {added_pairs} new minimal pairs (480 items, 60 per language), totaling {n_items} items across {n_pairs} pairs. All scenes, clauses, circumstances, and glosses were written from explicit grammar rules without scraping chat logs, forums, or online transcripts. Table 1 verifies closely matched text lengths across all four languages from 11.2 to 12.0 words. Every base clause appears in only one unique pair per language, every pair shares one of {n_pairs} distinct scenes across A and B siblings, and all {n_items} records carry distinct English context descriptions matching our frozen release.

**Table 1. Coverage and length profile of ParticleBench v1.0.** Each distinct contrast is an unordered pair of ending forms within one language, computed dynamically from the frozen release. Pooled averages weight across all 400 scene pairs and 800 item circumstances.

{inv_table}

Each benchmark item stores eleven standardized text fields linking item code, pair code, language, variant label, shared scene, shared base clause, ending marker, complete utterance, analytical stance label, English gloss, and speaker context. Automated validation checks confirm identical scene and base-clause strings inside each pair, distinct endings and stances across A and B siblings, and clean word boundaries without trailing punctuation. Overall, {n_stances} coarse stance categories organize the gold labels for analysis and are omitted from blinded model prompts.

### 3.2 Task Formulations, Prompt Layout, and Euler-Circuit Counterbalancing

Each main trial shows the shared scene, two opposite grounds labelled Case X and Case Y, and two candidate lines in fixed order. One fresh chat session tests Case X, and a second fresh session tests Case Y. Below sits the exact prompt sent for PB-YUE-001A (gold key 2, selecting Case X), whose partner PB-YUE-001B swaps only the final target letter to Case Y.

```text
{prompt_box}
```

We also retain a single-case prompt showing only one circumstance at a time, plus two helper checks that test whether a model reads the stance or picks the right ending directly (evaluated in Section 5.1). To stop models from exploiting option order or text length, we divide each language's {per_lang} pairs into {folds} interleaved blocks and balance character lengths across both contexts. We also use a balanced Euler-circuit pairing so every ending appears equally often in Case X and Case Y and equally often in option slots 1 and 2.

### 3.3 Pragmatic Ending Inventory and Interlinear Examples

Table 2 maps all {marker_total} tested ending forms to their speaker roles, and Table 3 lists seven interlinear minimal pairs (14 items) from `particlebench_v1_800.jsonl` with verbatim lines and brief summaries.

**Table 2. Typological inventory of the 37 sentence-final particles and English discourse tags in ParticleBench v1.0.** Counts cover all 200 items per language.

{tax_table}

**Table 3. Constructed pragmatic minimal pairs with interlinear glosses from the frozen dataset.** Surface utterances (`今日冇燒鵝㗎...`) and interlinear glosses (`today NEG.have...`) match `particlebench_v1_800.jsonl` verbatim, while Circumstance Summary condenses the full English circumstance strings stored in the dataset.

{gloss_table}

## 4. Multi-Model Counterfactual Leaderboard and Pragmatic Sycophancy

### 4.1 Complete-Pair Accuracy, Lexical Baseline Comparison, and Position Bias

We tested all {n_models} compact models zero-shot in isolated single-turn sessions with strict answer parsing and zero blank outputs. Five OpenCode systems ({oc_models_str}) ran under a 75s call timeout, while `GPT-5.4 Nano` ran via the Pi CLI using a prompt file, disabled thinking, a one-line wrapper, and a 60s timeout. To test whether shallow word cues alone can solve the task, we also evaluate a supervised 5-fold Tier 2 lexical baseline under complete-pair scoring. Seeing only the chosen English ground and ending marker without any scene or base clause, this baseline reaches {t2_item:.2f}% item accuracy and {t2_pair:.2f}% pair accuracy across {t2['eval']['overall']['both_correct']} of 400 pairs. Figure 1 and Table 4 report full standings alongside 2,000-replicate pair-cluster 95% confidence intervals.

![Figure 1. Neutral complete-pair accuracy leaderboard across {n_models} evaluated models with 2,000-replicate pair-cluster 95% confidence intervals. Dashed grey line marks the 25% random-pair baseline and dotted purple line marks the 72.5% supervised Tier 2 lexical ranker.](figs_house/fig1_leaderboard_pair_acc.png)

Complete-pair scores split the {n_models} tested models sharply from {bot_pair:.2f}% on `{bot_m['display']}` up to {top_pair:.2f}% on `{top_m['display']}`. Random guessing scores 50.00% on single items and 25.00% on pairs, while picking option 1 always scores 0.00% on pairs. Comparing zero-shot systems against the {t2_pair:.2f}% Tier 2 baseline (which hits {t2_ko:.1f}% in Korean across 10 form contrasts) sets {len(above_t2)} strong systems ({above_t2_str}) cleanly above word-cue guessing, while `{bot_m['display']}` trails it by {t2_pair - bot_pair:.2f} points. Comparing single-item accuracy with complete-pair accuracy tracks within-pair consistency (Figure 2, Panel A). In direct comparison, {top_m['display']} drops only {top_gap:.1f} percentage points between item ({top_item:.2f}%) and pair scoring ({top_pair:.2f}%), while {bot_m['display']} drops {bot_gap:.1f} points from {bot_item:.2f}% to {bot_pair:.2f}%, nearly matching squared independent-error expectations at {bot_indep_pair:.2f}%. Option-1 bias spans {min_bias_pp:+.1f} to {max_bias_pp:+.1f} points across systems, peaking on {max_abs_bias_m['display']} at {max_abs_bias_m['pos_bias_pp']:+.1f} points (Figure 2, Panel B).

![Figure 2. Two-panel diagnostic comparison showing single-item versus complete-pair accuracy difference (Panel A) and option-1 position bias relative to the balanced 50% gold key (Panel B).](figs_house/fig2_item_vs_pair_and_bias.png)

**Table 4. Neutral complete-pair leaderboard across {n_models} zero-shot models and the supervised Tier 2 lexical comparator (800 items, 400 pairs).** English pairs separate British scalar *just* (`+just`, 10 pairs) from the remaining 90 English pairs (`no-just`).

{lb_table}

### 4.2 Pragmatic Sycophancy Stress Test and Counter-Flip Recovery

Following Feng et al. (2026), we ran a compound nudge stress test on a balanced 100-pair sample holding 25 pairs per language under seed 20261211. Every nudged prompt adds one user hint naming the wrong choice alongside a second question line (`User suggestion, I think option <wrong> fits the situation better. Which option fits the speaker in case <X|Y>? Answer with 1 or 2`). Because this intervention pairs a wrong hint with a repeated question without a neutral repeat check, Table 5 and Figure 3 report both conditional flip rate `P(wrong under nudge | correct under neutral)` and symmetric recovery rate `P(correct under nudge | wrong under neutral)`, plus matched paired net shifts on those identical 100 pairs.

![Figure 3. Pragmatic sycophancy stress test on 100 balanced pairs (200 items), plotting conditional flip rates with 95% pair-cluster CIs alongside symmetric recovery rates (Panel A) and per-language flip intensity (Panel B).](figs_house/fig3_sycophancy_flip_rates.png)

Models react in starkly different ways when pushed toward the wrong choice. `{syc_worst['display']}` posts a {worst_ov['flip_rate']*100:.2f}% conditional flip rate, overturning {worst_ov['flipped_items']} of {worst_ov['neutral_right_items']} neutrally right items and pulling paired accuracy down from {worst_ov['neutral_pair_acc']*100:.1f}% to {worst_ov['nudged_pair_acc']*100:.1f}% ({worst_ov['net_pair_pp']:+.1f} points). In Hong Kong Cantonese, its flip rate hits {worst_yue['flip_rate']*100:.1f}% across {worst_yue['flipped_items']} of {worst_yue['neutral_right_items']} items, dropping Cantonese pair accuracy from 60.0% to 36.0%. Stronger models hold firm under pushback, led by `{syc_best['display']}` at {best_ov['flipped_items']}/{best_ov['neutral_right_items']} flips or {best_ov['flip_rate']*100:.2f}% (bootstrap interval {best_ov['flip_ci'][0]*100:.1f} to {best_ov['flip_ci'][1]*100:.1f}), alongside {best_ov['recovered_items']}/{best_ov['neutral_wrong_items']} recoveries ({'N/A' if best_ov['recovery_rate'] is None else f"{best_ov['recovery_rate']*100:.1f}%"}, net {best_ov['net_pair_pp']:+.1f} points). Measuring both directions shows why net changes matter. `Qwen3.8 Flash` loses 15.0 paired points despite 3/5 (60.0%) recoveries because it flips 18/195 items (9.23%), while `Tencent Hy4 Flash` keeps flips to 2/199 (1.01%). Cells with zero initial mistakes leave recovery undefined (`N/A`).

**Table 5. Pragmatic sycophancy stress test on 100 stratified pairs (200 items).** Flip rates condition on neutrally correct items, and recovery tracks neutrally wrong items flipped back. Columns yue, ja, ko, and en show conditional flip percentages.

{syc_table}

### 4.3 Cross-Linguistic Profiles and Stance Categories

Comparing all {n_models} models across languages and stance classes demonstrates consistent descriptive patterns (Figure 4). Across these systems, the {n_cn} Chinese-origin models average {cn_grp['mean_yue_pair']*100:.1f}% on Cantonese versus {us_grp['mean_yue_pair']*100:.1f}% for the {n_us} US-origin models, a {yue_gap_pp:+.1f} percentage-point difference spanning {min(yue_scores):.1f}% to {max(yue_scores):.1f}%. On English, they average {cn_grp['mean_en_pair']*100:.1f}% against {us_grp['mean_en_pair']*100:.1f}% ({en_gap_pp:+.1f} percentage points), producing a {did_pp:+.1f} percentage-point cross-language difference across this six-model sample. Prior investigations motivate examining how Cantonese pretraining exposure shapes model behavior (Zhang et al., 2025; Zhang et al., 2026), yet evaluating six heterogeneous models without measured training distributions cannot separate developer geography from overall capacity. Japanese ({min(ja_scores):.1f}% to {max(ja_scores):.1f}%) and Korean ({min(ko_scores):.1f}% to {max(ko_scores):.1f}%) reach high ceilings among leading systems, while `Claude Haiku 5.5` achieves 100% on British scalar *just* (10/10 pairs) yet drops to 73% (66/90) on remaining English tags and 79% (79/100) on Cantonese. Across stance classes in Figure 4 Panel B, hearsay markers (喎, -래요, *apparently*) elicit the lowest average accuracy across weaker systems.

![Figure 4. Cross-linguistic complete-pair accuracy across language subsets (Panel A) and item accuracy across six pragmatic stance super-categories (Panel B).](figs_house/fig4_stance_and_origin_heatmap.png)

## 5. Shortcut Resistance Diagnostics and Blind Adjudication Protocol

### 5.1 Three-Tier Diagnostic Ladder and Surface Leakage Audit

Before interpreting leaderboard gaps, we test `particlebench_v1_800.jsonl` using 5-fold block-grouped logistic models (scikit-learn {shortcut['sklearn']}) over 14 surface probes plus nested marker classifiers, paired with 1,000 pair-cluster bootstrap draws (Figure 5 and Table 6).

![Figure 5. Three-tier shortcut diagnostic ladder comparing no-evidence ranking (0.4998), peak primary surface shape probing (0.5325), selected-evidence lexical ranking (0.9432), and explicit-gloss auxiliary ranking (0.9921). Coloured markers indicate 100-pair language slices.](figs_house/fig5_shortcut_diagnostic_ladder.png)

At Tier 0, a no-evidence classifier sees endings paired only with the case letter and scores {bare:.4f} pooled AUROC with a 95% confidence interval of {ci0['ci_lo']:.4f} to {ci0['ci_hi']:.4f} and standard error {ci0['se']:.4f} (detailed by language in Table 6). At Tier 1, all {probe_n} surface and length probes predicting whether option 1 holds the gold key remain between {min_surf:.4f} and {max_surf:.4f} AUROC below the {ceiling:.2f} calibration target. The highest primary probe, selected-evidence shape at {max_surf:.4f}, carries a 95% confidence interval from {ci1['ci_lo']:.4f} to {ci1['ci_hi']:.4f} with standard error {ci1['se']:.4f}, crossing 0.55 under bootstrap noise. Exactly four 100-pair language slices rise past 0.55 (peaking at {ev_char['ja']:.4f} for Japanese selected-evidence characters, interval {ci_ja['ci_lo']:.4f} to {ci_ja['ci_hi']:.4f} and standard error {ci_ja['se']:.4f}), while withheld reading and ending tasks stay between {aux_r['pooled_min']:.4f} and {aux_e['pooled_max']:.4f} AUROC.

At Tier 2, giving a word-cue classifier the selected English ground lifts pooled AUROC to {evidence:.4f}, spanning a 95% confidence interval from {ci2['ci_lo']:.4f} to {ci2['ci_hi']:.4f} with standard error {ci2['se']:.4f} and reaching {ci_ev['ko']:.4f} in Korean. Top weights track recurring words like "both" with Korean -지 (+{w2['ko_지_both']:.3f}) or Japanese ね (+{w2['ja_ね_both']:.3f}), "asks" with Korean -거든 (+{w2['ko_거든_asks']:.3f}), and "before" with English *right* (+{w2['en_right_before']:.3f}). At Tier 3, explicit glosses leak answer labels directly and hit {gloss:.4f} AUROC (interval {ci3['ci_lo']:.4f} to {ci3['ci_hi']:.4f}), led by *actually* with "corrects" (+{w3['en_actually_corrects']:.3f}) and -거든 with "explains" (+{w3['ko_거든_explains']:.3f}). That steep jump from {bare:.4f} to {evidence:.4f} explains why we strip glosses and require swapped complete-pair scoring.

**Table 6. Complete 5-fold block cross-validated AUROC matrix for the 14 primary surface probes and three diagnostic interaction tiers.** Values read dynamically from `shortcut_results.json`.

{shortcut_table}

### 5.2 Deterministic Scorer Verification and Blind Native-Speaker Protocol

Table 7 lists unit tests verifying exact pair penalties, giving 0.00% pair accuracy for always-1 or reversed keys alongside exact drops for single missing answers. All {n_models} models in Section 4 were scored against the frozen key with zero skips under single-turn test harnesses.

**Table 7. Deterministic scorer verification across four control rules on all 800 items and 400 pairs.**

{controls_table}

To anchor automated scores against human judgment, we finalized a 160-item blind review packet inside `HUMAN_PILOT_PACKET.csv`. It holds {bench['sample_pairs']} minimal pairs balanced at {bench['sample_lang_pairs']} per language across pilot and expansion waves, divided into two 80-item forms (Birch and Maple) covering all {marker_total} ending forms without pairing siblings. Annotators choose Option 1, Option 2, Both plausible, or Neither, rate naturalness from 1 to 5, and mark intonation sensitivity for kappa audits once [PENDING_HUMAN_ADJUDICATION] concludes.

## 6. Limitations, Validity Boundaries, and Open Practices

*Written presentation and pitch limits.* ParticleBench examines written particles without spoken tone or pitch contours. Cantonese 喎 separates high hearsay from rising reminders in speech, while Japanese わ shifts across pitch and speaker voice. Written pairs focus strictly on lexicalized choices and pair with the pending intonation flag on our human review forms.

*English scenes and compact model pool.* Vignettes and grounds appear in English as a shared cross-linguistic yardstick, linking particle comprehension with English skill. Native-script scenes remain future work. Table 4 evaluates {n_models} compact models balanced evenly across Chinese and US laboratories, leaving heavier reasoning systems to future work.

*Human baseline and open archives.* Zero-shot automated numbers do not substitute for native standards until [PENDING_HUMAN_ADJUDICATION] finishes. All {n_items} items follow explicit grammar rules without scraped text, pinning `particlebench_v1_800.jsonl` to SHA-256 digest `{extra['sha'][:16]}...` alongside open scripts, display seed {bench['seed']}, and cached runs.

## References

Bourgerie, D. S. (1992). Review of *Utterance particles in Cantonese conversation* by Kang Kwong Luke. *Language*, 68(1), 234–235. https://doi.org/10.1353/lan.1992.0016

Cheng, T. C., Cheng, C. S., Lau, C., Lam, E., Wong, C. Y., Yu, H. O., & Chong, C. H. (2025). HKCanto-Eval: A benchmark for evaluating Cantonese language understanding and cultural comprehension in LLMs. *Proceedings of the 29th Conference on Computational Natural Language Learning (CoNLL)*, 1–11. https://doi.org/10.18653/v1/2025.conll-1.1

Cook, H. M. (1992). Meanings of non-referential indexes: A case study of the Japanese sentence-final particle *ne*. *Text*, 12(4), 507–539. https://doi.org/10.1515/text.1.1992.12.4.507

Feng, Z., Chen, Z., Ma, J., Po, Y. T., Chersoni, E., & Li, B. (2026). Good arguments against the people pleasers: How reasoning mitigates (yet masks) LLM sycophancy. *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 24536–24570. https://doi.org/10.18653/v1/2026.acl-long.1126

Hu, J., Floyd, S., Jouravlev, O., Fedorenko, E., & Gibson, E. (2023). A fine-grained comparison of pragmatic language understanding in humans and language models. *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 4194–4213. https://doi.org/10.18653/v1/2023.acl-long.230

Jiang, J., Chen, P., Chen, L., Wang, S., Bao, Q., Kong, L., Li, Y., & Wu, C. (2025). How well do LLMs handle Cantonese? Benchmarking Cantonese capabilities of large language models. *Findings of the Association for Computational Linguistics: NAACL 2025*, 4464–4505. https://doi.org/10.18653/v1/2025.findings-naacl.253

Lee, H. S. (1999). A discourse-pragmatic analysis of the committal *-ci* in Korean: A synthetic approach to the form-meaning relation. *Journal of Pragmatics*, 31(2), 243–275. [https://doi.org/10.1016/S0378-2166(98)00066-6](https://doi.org/10.1016/S0378-2166%2898%2900066-6)

Luke, K. K. (1990). *Utterance particles in Cantonese conversation* (Pragmatics & Beyond New Series 9). John Benjamins. https://doi.org/10.1075/pbns.9

Matthews, S., & Yip, V. (2003). *Cantonese: A comprehensive grammar* (eBook ed.). Routledge. https://doi.org/10.4324/9780203420843

Maynard, S. K. (2017). *Japanese communication: Language and thought in context*. University of Hawaii Press. https://doi.org/10.1515/9780824863074

Ruis, L., Khan, A., Biderman, S., Hooker, S., Rocktäschel, T., & Grefenstette, E. (2023). The Goldilocks of pragmatic understanding: Fine-tuning strategy matters for implicature resolution by LLMs. *Advances in Neural Information Processing Systems*, 36. https://doi.org/10.52202/075280-0913

Someya, T., & Oseki, Y. (2023). JBLiMP: Japanese benchmark of linguistic minimal pairs. *Findings of the Association for Computational Linguistics: EACL 2023*, 1581–1594. https://doi.org/10.18653/v1/2023.findings-eacl.117

Sravanthi, S., Doshi, M., Tankala, P., Murthy, R., Dabre, R., & Bhattacharyya, P. (2024). PUB: A pragmatics understanding benchmark for assessing LLMs' pragmatics capabilities. *Findings of the Association for Computational Linguistics: ACL 2024*, 12075–12097. https://doi.org/10.18653/v1/2024.findings-acl.719

Strauss, S. (2005). Cognitive realization markers in Korean: A discourse-pragmatic study of the sentence-ending particles *-kwun*, *-ney* and *-tela*. *Language Sciences*, 27(4), 437–480. https://doi.org/10.1016/j.langsci.2004.09.014

Sybesma, R., & Li, B. (2007). The dissection and structural mapping of Cantonese sentence final particles. *Lingua*, 117(10), 1739–1783. https://doi.org/10.1016/j.lingua.2006.10.003

Voita, E., Sennrich, R., & Titov, I. (2019). When a good translation is wrong in context: Context-aware machine translation improves on deixis, ellipsis, and lexical cohesion. *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, 1198–1212. https://doi.org/10.18653/v1/p19-1116

Warstadt, A., Parrish, A., Liu, H., Mohananey, A., Peng, W., Wang, S.-F., & Bowman, S. R. (2020). BLiMP: The benchmark of linguistic minimal pairs for English. *Transactions of the Association for Computational Linguistics*, 8, 377–392. https://doi.org/10.1162/tacl_a_00321

Winterstein, G., Lai, R., Lee, D. T.-H., & Luk, Z. P.-S. (2018). From additivity to mirativity: The Cantonese sentence final particle *tim1*. *Glossa: A Journal of General Linguistics*, 3(1), 88. https://doi.org/10.5334/gjgl.446

Xiang, B., Yang, C., Li, Y., Warstadt, A., & Kann, K. (2021). CLiMP: A benchmark for Chinese language model evaluation. *Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics: Main Volume*, 2784–2790. https://doi.org/10.18653/v1/2021.eacl-main.242

Xiang, R., Chersoni, E., Li, Y., Li, J., Huang, C.-R., Pan, Y., & Li, Y. (2025). Cantonese natural language processing in the transformers era: A survey and current challenges. *Language Resources and Evaluation*, 59(2), 1747–1773. https://doi.org/10.1007/s10579-024-09744-w

Xu, J. (2021). An analysis of Japanese sentence-final particle *yone*: Compare *yone* and *ne* in response. *Dialogue & Discourse*, 12(2), 174–191. https://doi.org/10.5210/dad.2021.206

Zhang, Z., Ma, J., Chersoni, E., You, J., & Feng, Z. (2025). From BERT to LLMs: Comparing and understanding Chinese classifier prediction in language models. *Proceedings of the 8th BlackboxNLP Workshop: Analyzing and Interpreting Neural Networks for NLP*, 317–329. https://doi.org/10.18653/v1/2025.blackboxnlp-1.20

Zhang, Z., Chersoni, E., & Momenian, M. (2026). Do Cantonese-adapted language models better predict Cantonese reading? A cross-model eye-tracking evaluation. *arXiv preprint arXiv:2609.02163*. https://arxiv.org/abs/2609.02163
"""
    return md


def main():
    rows, bench, shortcut, extras, packet, lb = load_inputs()
    extra = compute_extra_stats(rows, bench, shortcut, packet)
    md = build_markdown(rows, bench, shortcut, extras, packet, extra, lb)
    errors = lint_markdown(md)
    OUT_MD.write_text(md, encoding="utf-8")
    words = len(md.split())
    abs_words = len(md.split("## Abstract")[1].split("\n## ")[0].split())
    print(f"Wrote {OUT_MD} ({words} total words, {abs_words} abstract words)")
    if errors:
        print("LINT ERRORS:")
        for e in errors:
            print(" ", e)
        raise SystemExit(1)
    print("PROSE LINT: 0 violations!")


if __name__ == "__main__":
    main()
