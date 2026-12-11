"""Read-only diagnostic verification for ParticleBench v2.0 peer review & revision."""
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

V2_ROOT = Path(__file__).resolve().parent
P_ROOT = V2_ROOT.parent
sys.path.insert(0, str(P_ROOT))

import shortcut_audit_particlebench as sc
from validate_and_harness import DATA, read_jsonl, trials


def bootstrap_pair_auroc(y_true, scores, pair_ids, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    by_pair = defaultdict(list)
    for idx, pid in enumerate(pair_ids):
        by_pair[pid].append(idx)
    pids = sorted(by_pair)
    n_p = len(pids)
    vals = []
    for _ in range(n_boot):
        samp = rng.integers(0, n_p, size=n_p)
        idxs = [i for k in samp for i in by_pair[pids[k]]]
        yt = y_true[idxs]
        if len(set(yt)) < 2:
            continue
        vals.append(roc_auc_score(yt, scores[idxs]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "auroc": float(roc_auc_score(y_true, scores)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "se": float(np.std(vals)),
        "n_boot": n_boot,
    }


def top_lexical_weights(docs, labels, top_n=12):
    pipe = make_pipeline(
        TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+\b",
            sublinear_tf=True,
        ),
        LogisticRegression(solver="liblinear", random_state=0),
    )
    pipe.fit(docs, np.array(labels))
    vocab = pipe.named_steps["tfidfvectorizer"].get_feature_names_out()
    coef = pipe.named_steps["logisticregression"].coef_[0]
    return [
        {"feature": str(vocab[i]), "weight": float(coef[i])}
        for i in np.argsort(coef)[-top_n:][::-1]
    ]


def main():
    rows = read_jsonl(DATA)
    allocation = sc.folds(rows)
    by_pair = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_id"]][r["variant"]] = r

    ko_polite = {"래요", "네요"}
    ko_mixed = [
        pid
        for pid, p in by_pair.items()
        if p["A"]["language"] == "ko"
        and (p["A"]["marker"] in ko_polite) != (p["B"]["marker"] in ko_polite)
    ]

    audit = json.loads((P_ROOT / "shortcut_results.json").read_text(encoding="utf-8"))
    aux_bounds = {}
    for task in ("case", "reading", "ending"):
        all_vals = [v["all"] for v in audit["surface"][task].values()]
        slice_vals = [
            {"probe": p, "lang": l, "auroc": v[l]}
            for p, v in audit["surface"][task].items()
            for l in ("yue", "ja", "ko", "en")
        ]
        aux_bounds[task] = {
            "pooled_min": float(min(all_vals)),
            "pooled_max": float(max(all_vals)),
            "slice_min": min(slice_vals, key=lambda x: x["auroc"]),
            "slice_max": max(slice_vals, key=lambda x: x["auroc"]),
        }

    case_test = trials(rows, sc.SEED, False, "case")
    y_case = np.array([t.gold == 1 for t in case_test])
    g_case = np.array([allocation[t.item["pair_id"]] for t in case_test])
    pids_case = [t.item["pair_id"] for t in case_test]
    langs_case = np.array([t.item["language"] for t in case_test])

    s_shape = sc.probe([sc.measures(t.item["circumstance"]) for t in case_test], y_case, g_case, "shape")
    ci_tier1_peak = bootstrap_pair_auroc(y_case, s_shape, pids_case)

    s_ev_char = sc.probe([t.item["circumstance"] for t in case_test], y_case, g_case, "char")
    ja_mask = langs_case == "ja"
    ci_ja_char = bootstrap_pair_auroc(
        y_case[ja_mask],
        s_ev_char[ja_mask],
        [p for p, m in zip(pids_case, ja_mask) if m],
    )

    tier_cis = {}
    tier2_top_weights = []
    for view in ("no_case_evidence", "with_selected_evidence"):
        docs, labels, groups = [], [], []
        for t in case_test:
            for idx, cand in enumerate(t.options, 1):
                marker = cand[len(t.item["base_clause"]):].lstrip(", ")
                cue = t.selected if view == "no_case_evidence" else t.item["circumstance"]
                prefix = t.item["language"] + "_" + marker.replace(" ", "_") + "_"
                docs.append(" ".join(prefix + w for w in re.findall(r"\w+", cue.lower())))
                labels.append(idx == t.gold)
                groups.append(allocation[t.item["pair_id"]])
        s = sc.probe(docs, np.array(labels), np.array(groups), "word").reshape(-1, 2)
        tier_cis[view] = bootstrap_pair_auroc(y_case, s[:, 0] - s[:, 1], pids_case)
        if view == "with_selected_evidence":
            tier2_top_weights = top_lexical_weights(docs, labels, top_n=12)

    read_test = trials(rows, sc.SEED, False, "reading")
    y_read = np.array([t.gold == 1 for t in read_test])
    pids_read = [t.item["pair_id"] for t in read_test]
    docs, labels, groups = [], [], []
    for t in read_test:
        for index, reading in enumerate(t.options, 1):
            prefix = t.item["language"] + "_" + t.item["marker"].replace(" ", "_") + "_"
            docs.append(" ".join(prefix + word for word in re.findall(r"\w+", reading.lower())))
            labels.append(index == t.gold)
            groups.append(allocation[t.item["pair_id"]])
    s_read = sc.probe(docs, np.array(labels), np.array(groups), "word").reshape(-1, 2)
    ci_tier3 = bootstrap_pair_auroc(y_read, s_read[:, 0] - s_read[:, 1], pids_read)
    tier3_top_weights = top_lexical_weights(docs, labels, top_n=12)

    sample_prompt = ""
    for t in case_test:
        if t.item["id"] == "PB-YUE-001A":
            sample_prompt = t.prompt("full")
            break

    out = {
        "ko_mixed_politeness_pairs": len(ko_mixed),
        "aux_bounds": aux_bounds,
        "bootstrap_cis": {
            "tier0_no_evidence": tier_cis["no_case_evidence"],
            "tier1_peak_shape": ci_tier1_peak,
            "tier1_ja_ev_chars": ci_ja_char,
            "tier2_selected_evidence": tier_cis["with_selected_evidence"],
            "tier3_explicit_gloss": ci_tier3,
        },
        "tier2_top_weights": tier2_top_weights,
        "tier3_top_weights": tier3_top_weights,
        "sample_prompt_pb_yue_001a": sample_prompt,
    }
    (V2_ROOT / "v2_diagnostic_extras.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Saved v2_diagnostic_extras.json cleanly.")
    print("Tier 3 top weights:", tier3_top_weights[:8])


if __name__ == "__main__":
    main()
