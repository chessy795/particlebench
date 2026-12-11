"""Validate ParticleBench v1.0 or its v0.5 pilot, emit blind two-choice prompts, or score predictions."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

DATA = Path(__file__).with_name("particlebench_v1_800.jsonl")
MARKERS = {
    "yue": set("喎啫囉㗎咩嘛啦啩"),
    "ja": {"よ", "ね", "よね", "っけ", "さ", "わ"},
    "ko": {"네", "거든", "잖아", "지", "군"},
    "en": {"though", "huh", "right", "just", "actually"},
}
V1_MARKERS = {
    "yue": MARKERS["yue"] | set("呀吖"),
    "ja": MARKERS["ja"] | {"かな", "だろ"},
    "ko": MARKERS["ko"] | {"래요", "네요"},
    "en": MARKERS["en"] | {"then", "apparently", "perhaps", "at least", "I suppose",
                           "you know", "I think"},
}
FIELDS = set("id pair_id language variant context base_clause marker sentence stance reading".split())
STANCES = set(
    "relay assert challenge downplay shared guess urge settle concede limit correct notice "
    "volunteer confirm recall_check reassure personal_assessment recollect remind explain "
    "counterpoint qualify".split()
)


class InputError(ValueError):
    """An invalid record or submission."""


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise InputError("repeated JSON key")
    return result


def read_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            try:
                row = json.loads(line, object_pairs_hook=unique_object)
            except (ValueError, RecursionError):
                raise InputError(f"line {line_no}: invalid JSON or repeated key") from None
            if not isinstance(row, dict):
                raise InputError(f"line {line_no}: expected an object")
            records.append(row)
    return records


def validate(rows, version=None):
    if version is None:
        version = "0.5" if len(rows) == 320 else "1.0"
    pairs_per_language = 40 if version == "0.5" else 100
    inventory = MARKERS if version == "0.5" else V1_MARKERS
    expected_count = pairs_per_language * len(inventory) * 2
    seen_contexts = set()
    errors = []
    groups = defaultdict(dict)
    seen_bases = set()
    coverage = defaultdict(set)
    for line, row in enumerate(rows, 1):
        expected_fields = FIELDS if version == "0.5" else FIELDS | {"circumstance"}
        if set(row) != expected_fields or any(
            not isinstance(s, str) or not s or s.strip() != s or not s.isprintable()
            or not unicodedata.is_normalized("NFC", s) for s in row.values()
        ):
            errors.append(f"line {line}: expected schema with nonblank NFC string fields with clean boundaries")
            continue
        lang, pid, side = row["language"], row["pair_id"], row["variant"]
        if (lang not in inventory or not re.fullmatch(rf"PB-{lang.upper()}-[0-9]{{3}}", pid)
                or not 1 <= int(pid[-3:]) <= pairs_per_language):
            errors.append(f"line {line}: invalid language or pair ID")
            continue
        if side not in {"A", "B"} or row["id"] != pid + side or side in groups[pid]:
            errors.append(f"line {line}: invalid or duplicate item ID")
            continue
        groups[pid][side] = row
        marker = row["marker"]
        base = row["base_clause"]
        if marker not in inventory[lang] or row["stance"] not in STANCES:
            errors.append(f"line {line}: unknown marker or stance")
        coverage[lang].add(marker)
        joiner = ", " if lang == "en" else ""
        if row["sentence"] != base + joiner + marker or base.endswith(tuple(".,?!。？！、，…")):
            errors.append(f"line {line}: surface reconstruction or base boundary failed")

    if len(rows) != expected_count:
        errors.append(f"expected {expected_count} records, found {len(rows)}")
    for lang in MARKERS:
        for index in range(1, pairs_per_language + 1):
            pid = f"PB-{lang.upper()}-{index:03d}"
            pair = groups.get(pid, {})
            if pair.keys() != {"A", "B"}:
                errors.append(f"{pid}: expected exactly A and B")
                continue
            a, b = pair["A"], pair["B"]
            if any(a[k] != b[k] for k in ("base_clause", "context")):
                errors.append(f"{pid}: base or context differs")
            if any(a[k] == b[k] for k in ("marker", "sentence", "stance", "reading")):
                errors.append(f"{pid}: missing contrast")
            if version == "1.0" and a["circumstance"] == b["circumstance"]:
                errors.append(f"{pid}: context cue must change")
            key = (lang, a["base_clause"])
            if key in seen_bases:
                errors.append(f"{pid}: reused base")
            seen_bases.add(key)
            if a["context"] in seen_contexts:
                errors.append(f"{pid}: reused scene")
            seen_contexts.add(a["context"])
        if coverage[lang] != inventory[lang]:
            errors.append(f"{lang}: marker inventory mismatch")
    return errors


@dataclass(frozen=True)
class Trial:
    token: str
    item: dict
    options: tuple
    gold: int

    task: str = "reading"

    cases: tuple = ()
    selected: str = ""

    def prompt(self, view):
        if self.task == "case":
            if view == "single":
                framing = self.item["context"] + " " + self.item["circumstance"]
                question = "Which line better fits the speaker here?"
            else:
                framing = self.item["context"]
                if view != "marker":
                    framing += f"\nCase X: {self.cases[0]}\nCase Y: {self.cases[1]}"
                question = ("Which line better fits the speaker?" if view == "base"
                            else f"Which line better fits the speaker in case {self.selected}?")
            return (f"Scene: {framing}\n{question}\n1. {self.options[0]}\n"
                    f"2. {self.options[1]}\nAnswer with 1 or 2.")
        if view == "single":
            raise InputError("single view requires the case task")
        if self.task == "ending":
            cue = "" if view == "base" else f"Speaker intention: {self.item['reading']}\n"
            choices = self.options
            if view == "marker":
                offset = len(self.item["base_clause"]) + (2 if self.item["language"] == "en" else 0)
                choices = tuple(sentence[offset:] for sentence in choices)
            return (f"Scene: {self.item['context']}\n{cue}Which ending better fits the speaker here?\n"
                    f"1. {choices[0]}\n2. {choices[1]}\nAnswer with 1 or 2.")
        field = {"full": "sentence", "base": "base_clause", "marker": "marker"}[view]
        return (
            f"Scene: {self.item['context']}\nUtterance: {self.item[field]}\n"
            f"Which reading better fits the speaker here?\n"
            f"1. {self.options[0]}\n2. {self.options[1]}\nAnswer with 1 or 2."
        )


def case_layout(groups, digest):
    """Balance X/Y across endings, then balance displayed slots within each block."""
    blocks = defaultdict(list)
    for pid, group in groups.items():
        blocks[(group[0]["language"], (int(pid[-3:]) - 1) % 5)].append(pid)
    first_case, x_first = {}, set()
    for key, pairs in blocks.items():
        edges = defaultdict(list)
        for pid in pairs:
            a, b = sorted(r["marker"] for r in groups[pid])
            edges[a].append((pid,b))
            edges[b].append((pid,a))
        # Join odd vertices to a dummy vertex so every component has an Euler
        # circuit. Removing dummy edges leaves each form balanced to one count.
        odd = [v for v in edges if len(edges[v]) % 2]
        for vertex in odd:
            edge = "__" + vertex
            edges[vertex].append((edge,""))
            edges[""].append((edge,vertex))
        for vertex in edges:
            edges[vertex].sort(key=lambda e: digest("edge/" + e[0]))
        used = set()
        for vertex in sorted(edges,key=lambda v: digest("start/" + str(key) + v)):
            stack = [vertex]
            while stack:
                here = stack[-1]
                if not edges[here]:
                    stack.pop()
                    continue
                edge, dest = edges[here].pop()
                if edge in used:
                    continue
                used.add(edge)
                if edge in groups:
                    first_case[edge] = next(r for r in groups[edge] if r["marker"] == here)
                stack.append(dest)
        def signed_gap(pid):
            x = first_case[pid]
            other = next(r for r in groups[pid] if r is not x)
            return len(x["circumstance"]) - len(other["circumstance"]), digest("tie/" + pid)
        ordered = sorted(pairs, key=signed_gap)
        for i in range(0,len(ordered),2):
            x_first.add(min(ordered[i:i+2], key=lambda p: digest("slot/" + p)))
    return first_case, x_first


def trials(rows, seed, swap, task=None):
    task = task or ("reading" if len(rows) == 320 else "case")
    if task == "case" and any("circumstance" not in r for r in rows):
        raise InputError("case task requires v1.0 circumstances")
    namespace = "v0.5" if len(rows) == 320 else "v1.0"
    if task != "reading":
        namespace += "/" + task
    def digest(key):
        return sha256(f"ParticleBench-{namespace}/{seed}/{key}".encode("utf-8")).hexdigest()

    groups = defaultdict(list)
    for row in rows:
        groups[row["pair_id"]].append(row)
    result = []
    first_case, x_first = case_layout(groups, digest) if task == "case" else ({}, set())
    for pid, group in groups.items():
        a, b = sorted(group, key=lambda row: row["variant"])
        target = "reading" if task == "reading" else "sentence"
        options = (a[target], b[target])
        cards = ()
        if task == "case":
            x = first_case[pid]
            y = b if x is a else a
            cards = (x["circumstance"], y["circumstance"])
            options = (x[target], y[target])
            reverse = pid not in x_first
        else:
            reverse = bool(int(digest(pid)[0], 16) % 2)
        if reverse != swap:
            options = options[::-1]
        for item in (a, b):
            token = digest(f"{int(swap)}/{item['id']}")[:24]
            result.append(Trial(token, item, options, 1 + options.index(item[target]), task, cards,
                                ("XY"[cards.index(item["circumstance"])] if cards else "")))
    return sorted(result, key=lambda t: t.token)


def evaluate(test, predictions):
    answers = {}
    expected = {t.token for t in test}
    for line, row in enumerate(predictions, 1):
        if set(row) != {"qid", "choice"} or not isinstance(row["qid"], str):
            raise InputError(f"prediction line {line}: expected qid and choice")
        token, choice = row["qid"], row["choice"]
        if token not in expected or token in answers:
            raise InputError(f"prediction line {line}: unknown or duplicate qid")
        if choice is not None and (type(choice) is not int or choice not in (1, 2)):
            raise InputError(f"prediction line {line}: choice must be 1, 2 or null")
        answers[token] = choice
    if answers.keys() != expected:
        raise InputError(f"missing {len(expected - answers.keys())} predictions")

    buckets = defaultdict(list)
    just_pairs = {t.item["pair_id"] for t in test if t.item["marker"] == "just"}
    for t in test:
        buckets["overall"].append(t)
        buckets[t.item["language"]].append(t)
        if t.item["language"] == "en":
            subset = "en_with_just" if t.item["pair_id"] in just_pairs else "en_without_just"
            buckets[subset].append(t)
    report = {}
    for name, subset in buckets.items():
        pair_hits = Counter()
        for t in subset:
            pair_hits[t.item["pair_id"]] += int(answers[t.token] == t.gold)
        correct = sum(pair_hits.values())
        both = sum(n == 2 for n in pair_hits.values())
        report[name] = dict(items=len(subset), correct=correct, item_accuracy=correct / len(subset),
                            abstained=sum(answers[t.token] is None for t in subset),
                            pairs=len(pair_hits), both_correct=both, pair_accuracy=both / len(pair_hits))
    return report


def require(result, message):
    if not result:
        raise RuntimeError("self-test failed: " + message)


def self_test(rows, seed, task=None):
    n = len(rows)
    test = trials(rows, seed, False, task)
    gold = [{"qid": t.token, "choice": t.gold} for t in test]
    results = {}
    for name, choices, expected in (
        ("oracle", gold[::-1], (n, n // 2)),
        ("inverted", [dict(qid=t.token, choice=3 - t.gold) for t in test], (0, 0)),
        ("constant_1", [dict(qid=t.token, choice=1) for t in test], (n // 2, 0)),
        ("one_abstention", [dict(gold[0], choice=None), *gold[1:]], (n - 1, n // 2 - 1)),
    ):
        summary = evaluate(test, choices)["overall"]
        require((summary["correct"], summary["both_correct"]) == expected, name)
        results[name] = summary
    swapped = {t.item["id"]: t for t in trials(rows[::-1], seed, True, task)}
    for t in test:
        other = swapped[t.item["id"]]
        require(t.options == other.options[::-1] and t.gold + other.gold == 3 and t.cases == other.cases and t.selected == other.selected, "option reversal")
    for bad in (gold[:-1], [*gold, gold[0]], [dict(gold[0], choice=True), *gold[1:]]):
        try:
            evaluate(test, bad)
        except InputError:
            continue
        raise RuntimeError("self-test accepted malformed predictions")
    for changes in ({"base_clause": "different", "sentence": "different" +
                     (", " if rows[0]["language"] == "en" else "") + rows[0]["marker"]},
                    {"sentence": rows[0]["sentence"] + "?"}, {"context": "Another scene."}):
        require(validate([dict(rows[0], **changes), *rows[1:]]), "accepted a broken pair")
    require(validate(rows[:-1]) and validate([*rows, rows[0]]), "accepted missing or duplicate item")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--self-test", action="store_true")
    modes.add_argument("--prompts", action="store_true", help="emit blind JSONL to stdout")
    modes.add_argument("--score", type=Path, metavar="PREDICTIONS")
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--swap", action="store_true", help="reverse both options in every trial")
    parser.add_argument("--view", choices=("full", "base", "marker", "single"), default="full")
    parser.add_argument("--task", choices=("case", "reading", "ending"))
    parser.add_argument("--version", choices=("0.5", "1.0"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        rows = read_jsonl(args.data)
        version = args.version or {"particlebench_v05_320.jsonl": "0.5", DATA.name: "1.0"}.get(args.data.name)
        errors = validate(rows, version)
        if errors:
            print(json.dumps(dict(errors=len(errors), details=errors)), file=sys.stderr)
            return 1
        test = trials(rows, args.seed, args.swap, args.task)
        if args.prompts:
            for t in test:
                print(json.dumps(dict(qid=t.token, prompt=t.prompt(args.view)), ensure_ascii=False))
            return 0
        counts = Counter(row["language"] for row in rows)
        result = dict(errors=0, items=len(rows), pairs=len({row["pair_id"] for row in rows}),
                      languages={k: dict(items=n, pairs=n // 2) for k, n in sorted(counts.items())})
        if args.score:
            result["scores"] = evaluate(test, read_jsonl(args.score))
        if args.self_test:
            result["self_test"] = self_test(rows, args.seed, args.task)
        print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError) as err:
        print(f"Input error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
