"""Audit displayed answer position with held-out pairs and a marker/gloss diagnostic."""
from hashlib import sha256
import json
import re
import unicodedata

from validate_and_harness import DATA, read_jsonl, trials, validate
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = DATA.parent
SEED, K, LIMIT = 5, 5, 0.55


def folds(rows):
    # Five interleaved construction blocks within each language, formed by ID
    # before either copyediting or prompt layout. Keep each complete block out.
    return {r["pair_id"]: (int(r["pair_id"][-3:]) - 1) % K for r in rows}


def measures(value):
    return [len(value), len(value.split()), sum(unicodedata.category(c).startswith("P") for c in value),
            len(set(value)), *[value.count(c) for c in ".,?!'’、，"]]


def probe(features, y, groups, kind):
    data = np.asarray(features)
    if kind == "shape":
        transform = StandardScaler()
    else:
        transform = TfidfVectorizer(analyzer=kind, ngram_range=(1, 2) if kind == "word" else (1, 5),
                                    token_pattern=r"(?u)\b\w+\b" if kind == "word" else None,
                                    sublinear_tf=True)
    scores = np.zeros(len(y))
    for fold in range(K):
        train = groups != fold
        model = make_pipeline(transform, LogisticRegression(solver="liblinear", random_state=0))
        model.fit(data[train], y[train])
        scores[~train] = model.decision_function(data[~train])
    return scores


def summary(y, scores, langs):
    return {l: float(roc_auc_score(y[m], scores[m])) for l, m in
            [("all", np.ones(len(y), dtype=bool)), *[(l, langs == l) for l in sorted(set(langs))]]}


def run(rows):
    allocation = folds(rows)
    results = {}
    for task in ("case", "reading", "ending"):
        test = trials(rows, SEED, False, task)
        y = np.array([t.gold == 1 for t in test])
        group = np.array([allocation[t.item["pair_id"]] for t in test])
        langs = np.array([t.item["language"] for t in test])
        prompts = [t.prompt("full") for t in test]
        scenes = [t.item["context"] for t in test]
        focus = ([t.selected for t in test] if task == "case" else
                 [t.item["sentence" if task == "reading" else "reading"] for t in test])
        features = [
            ("Scene words", scenes, "word"),
            ("Cue removed", [t.prompt("base") for t in test], "char"),
            ("Target words", focus, "word"),
            ("Target characters", focus, "char"),
            ("Whole prompt words", prompts, "word"),
            ("Whole prompt characters", prompts, "char"),
            ("Length and punctuation", [[v for s in [sc, f, *t.options] for v in measures(s)]
                                        for sc, f, t in zip(scenes, focus, test)], "shape"),
        ]
        if task == "case":
            features.extend([
                ("No evidence cards", [t.prompt("marker") for t in test], "char"),
                ("Selected evidence words", [t.item["circumstance"] for t in test], "word"),
                ("Selected evidence characters", [t.item["circumstance"] for t in test], "char"),
                ("Selected evidence shape", [measures(t.item["circumstance"]) for t in test], "shape"),
                ("Single case words", [t.prompt("single") for t in test], "word"),
                ("Single case characters", [t.prompt("single") for t in test], "char"),
            ])
        results[task] = {}
        for name, ft, kind in features:
            results[task][name] = summary(y, probe(ft, y, group, kind), langs)

    test = trials(rows, SEED, False, "reading")
    docs, labels, groups = [], [], []
    for t in test:
        for index, reading in enumerate(t.options, 1):
            prefix = t.item["language"] + "_" + t.item["marker"].replace(" ", "_") + "_"
            docs.append(" ".join(prefix + word for word in re.findall(r"\w+", reading.lower())))
            labels.append(index == t.gold)
            groups.append(allocation[t.item["pair_id"]])
    scores = probe(docs, np.array(labels), np.array(groups), "word").reshape(-1, 2)
    diagnostic = summary(np.array([t.gold == 1 for t in test]), scores[:, 0] - scores[:, 1],
                         np.array([t.item["language"] for t in test]))
    # Contrast a candidate-conditioned lexical ranker with and without the critical evidence.
    case_test = trials(rows, SEED, False, "case")
    case_diagnostic = {}
    for view in ("no_case_evidence", "with_selected_evidence"):
        docs, labels, groups = [], [], []
        for t in case_test:
            for idx, candidate in enumerate(t.options, 1):
                marker = candidate[len(t.item["base_clause"]):].lstrip(", ")
                cue = t.selected if view == "no_case_evidence" else t.item["circumstance"]
                prefix = t.item["language"] + "_" + marker.replace(" ", "_") + "_"
                docs.append(" ".join(prefix + w for w in re.findall(r"\w+", cue.lower())))
                labels.append(idx == t.gold)
                groups.append(allocation[t.item["pair_id"]])
        s = probe(docs, np.array(labels), np.array(groups), "word").reshape(-1, 2)
        case_diagnostic[view] = summary(np.array([t.gold == 1 for t in case_test]), s[:, 0]-s[:, 1],
                                        np.array([t.item["language"] for t in case_test]))
    forms = sorted({(r["language"], r["marker"]) for r in rows})
    shape, labels, groups = [], [], []
    for t in case_test:
        for idx, candidate in enumerate(t.options, 1):
            marker = candidate[len(t.item["base_clause"]):].lstrip(", ")
            vec = np.zeros((len(forms), len(measures(""))))
            vec[forms.index((t.item["language"], marker))] = measures(t.item["circumstance"])
            shape.append(vec.ravel())
            labels.append(idx == t.gold)
            groups.append(allocation[t.item["pair_id"]])
    s = probe(shape, np.array(labels), np.array(groups), "shape").reshape(-1, 2)
    results["case"]["Ending by evidence shape"] = summary(np.array([t.gold == 1 for t in case_test]),
            s[:, 0] - s[:, 1], np.array([t.item["language"] for t in case_test]))
    return dict(case_interaction=case_diagnostic, seed=SEED, folds=K, ceiling=LIMIT, dataset_sha256=sha256(DATA.read_bytes()).hexdigest(),
                sklearn=sklearn.__version__, items=len(rows), pairs=len(allocation),
                surface=results, marker_reading_interaction=diagnostic)


def report(d):
    out = ["# ParticleBench v1.0 shortcut audit", "",
           f"The label is whether the first displayed option is keyed. Both options occur in the same order within a pair. Each language contributes equally. Seed {SEED} fixes display order. The {K} folds hold out whole pairs, in interleaved construction blocks defined by pair ordinal modulo the fold count. Each block contains every language and both vintages. Copyedit selection balances per-ending feature means across the release and inside blocks. Case letters and answer slots are counterbalanced inside each block. Vectorizers and scaling are fitted inside each training fold. Results use pooled out-of-fold scores. The primary case task changes only the selected case. The ending and reading tasks expose the authored glosses and are auxiliary. Identifiers, stance labels and A/B designations are withheld from the classifiers.", "",
           "Word models use TF-IDF unigrams and bigrams. Character models use one through five characters. The shape model counts code points, words, distinct characters and punctuation separately for the scene, target and displayed options. The ending-by-shape ranker also interacts these measurements of the selected evidence with the candidate marker identity. It compares the two candidate scores. Each fit uses logistic regression. The audit informed revisions and provides an internal check on the frozen set. In the case task the target is the case letter. In the ending task the target is the intention cue. In the reading task it is the marked utterance.", "",
           "| Task | Features | Pooled AUROC | Cantonese | Japanese | Korean | English |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for task, records in d["surface"].items():
        for name, scores in records.items():
            out.append(f"| {task} | {name} | " + " | ".join(f"{scores[k]:.4f}" for k in ("all","yue","ja","ko","en")) + " |")
    peak = max(s["all"] for task in d["surface"].values() for s in task.values())
    out += ["", f"The largest pooled surface AUROC is {peak:.4f}. The specified pooled ceiling is {LIMIT:.2f}. Language columns describe smaller slices. The scene and cue-removed inputs are identical within each pair, so any deterministic score on those inputs ties within pairs. Whole prompts and their length vectors can differ.", "",
            "## How much of the task survives without a scene?", "",
            f"A second reading probe binds each gloss word to the observed marker, fits candidate correctness on training pairs and compares candidate scores on held-out pairs. Pooled AUROC is {d['marker_reading_interaction']['all']:.4f}. This probe sees the licensed contrast and can learn recurrent annotation wording. It shows how far a marker and an English gloss can take a reader without the proposition or scene. The surface ceiling alone cannot establish context dependence or general shortcut immunity.", "",
            f"For the primary case task the candidate-conditioned ranker receives each ending and the selected case letter. Without the evidence its pooled AUROC is {d['case_interaction']['no_case_evidence']['all']:.4f}. Giving the ranker the selected English evidence changes AUROC to {d['case_interaction']['with_selected_evidence']['all']:.4f}. The latter is a context-informed lexical baseline. It can learn associations between particular evidence words and endings. High scores on this benchmark alone cannot establish general pragmatic reasoning.", "",
            f"Reproduce with python -B shortcut_audit_particlebench.py. scikit-learn {d['sklearn']}. Input SHA-256 {d['dataset_sha256']}."]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    rows = read_jsonl(DATA)
    if errors := validate(rows, "1.0"):
        raise SystemExit(errors)
    d = run(rows)
    (ROOT / "shortcut_results.json").write_text(json.dumps(d, indent=2) + "\n", encoding="utf8")
    output = report(d)
    (ROOT / "SHORTCUT_AUDIT_PARTICLEBENCH_v1.md").write_text(output, encoding="utf8")
    print(output)
    assert d["case_interaction"]["no_case_evidence"]["all"] <= LIMIT
    raise SystemExit(int(any(s["all"] > LIMIT for v in d["surface"].values() for s in v.values())))

