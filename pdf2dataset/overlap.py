"""Keep training questions away from the locked test: find pairs that ask the same thing.

Splitting by passage is not enough. Two passages (or two articles) can cover the same fact, so
the same question can land on both sides and the trained agent would score too high.

A training pair is removed if, compared with ANY test pair,
  - the question is the same after dropping case and punctuation, or
  - the questions are similar (question_similarity), or
  - the answers are similar (answer_similarity): the same fact asked in other words.
Similarity is the TF-IDF cosine of the words: 0 = nothing shared, 1 = same words. Rare words
(hyperkalemia) count more than common ones (patient). It compares words, not meaning, so a
paraphrase that shares few words with the original can still get through.

The TRAINING copy is removed, never the test one, so the locked test stays the same size.

Check any two files, e.g. a mixed training file or the open-answer test:
    python -m pdf2dataset.overlap --train train.jsonl --test open_test.jsonl --out train_clean.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict

from .common import read_jsonl, write_jsonl
from .validate import STOP, WORD

DEFAULTS = {"question_similarity": 0.7, "answer_similarity": 0.8}


def _terms(text: str) -> Counter:
    # light plural folding, so "kidneys" matches "kidney" ("diagnosis" and "loss" stay as they are)
    return Counter(re.sub(r"(?<=[a-z]{3}[^siu])s$", "", w) for w in WORD.findall(text.lower()) if w not in STOP)


def _best_matches(train: list[str], test: list[str], threshold: float) -> dict[int, tuple[int, float]]:
    """{train index: (most similar test index, cosine)} for every cosine >= threshold."""
    tr, te = [_terms(t) for t in train], [_terms(t) for t in test]
    df = Counter(w for t in tr + te for w in t)
    n = len(tr) + len(te)

    def unit(t: Counter) -> dict[str, float]:
        v = {w: (1 + math.log(c)) * math.log(1 + n / df[w]) for w, c in t.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    te_vec, index = [unit(t) for t in te], defaultdict(list)
    for j, v in enumerate(te_vec):
        for w in v:
            index[w].append(j)
    out = {}
    for i, t in enumerate(tr):
        v = unit(t)
        # Words are tried rarest first. Once the words left are too light to reach the threshold
        # by themselves, a test pair not seen yet cannot match, so the long lists are skipped.
        cand, left = set(), 1.0
        for w in sorted(v, key=lambda w: df[w]):
            if left < threshold ** 2 - 1e-9:
                break
            cand.update(index.get(w, ()))
            left -= v[w] ** 2
        best = max(((sum(x * te_vec[j].get(w, 0.0) for w, x in v.items()), -j) for j in cand), default=(0, 0))
        if best[0] >= threshold:
            out[i] = (-best[1], round(best[0], 3))
    return out


def remove_overlap(train: list[dict], test: list[dict], settings: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Return (training records to keep, report of removed ones with the test pair each matched)."""
    s = {**DEFAULTS, **(settings or {})}
    if not train or not test:
        return train, []

    def key(r):
        return " ".join(WORD.findall(r["instruction"].lower()))
    exact = {key(r): j for j, r in reversed(list(enumerate(test)))}
    hits = {i: ("same_question", exact[key(r)], 1.0) for i, r in enumerate(train) if key(r) in exact}
    for why, field in (("similar_question", "instruction"), ("similar_answer", "response")):
        found = _best_matches([r[field] for r in train], [r[field] for r in test],
                              float(s[why.replace("similar_", "") + "_similarity"]))
        for i, (j, sim) in found.items():
            hits.setdefault(i, (why, j, sim))
    report = [{"why": why, "similarity": sim,
               "train_id": train[i].get("pair_id"), "train_question": train[i]["instruction"],
               "test_id": test[j].get("pair_id") or test[j].get("id"), "test_question": test[j]["instruction"]}
              for i, (why, j, sim) in sorted(hits.items())]
    return [r for i, r in enumerate(train) if i not in hits], report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True, nargs="+")
    ap.add_argument("--out", help="write the cleaned training file here (default: only report)")
    ap.add_argument("--report", help="write the removed pairs here; it quotes test questions, keep it locked")
    ap.add_argument("--question-similarity", type=float, default=DEFAULTS["question_similarity"])
    ap.add_argument("--answer-similarity", type=float, default=DEFAULTS["answer_similarity"])
    a = ap.parse_args()
    train = list(read_jsonl(a.train))
    test = [r for p in a.test for r in read_jsonl(p)]
    kept, report = remove_overlap(train, test, {"question_similarity": a.question_similarity,
                                                "answer_similarity": a.answer_similarity})
    if a.out:
        write_jsonl(a.out, kept)
    if a.report:
        write_jsonl(a.report, report)
    print(json.dumps({"train": len(train), "test": len(test), "overlapping": len(report),
                      "reasons": Counter(r["why"] for r in report), "kept": len(kept)}))


if __name__ == "__main__":
    main()
