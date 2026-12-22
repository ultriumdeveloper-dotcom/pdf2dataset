"""Turn a multiple-choice question bank (MedMCQA layout) into training records for train_lora.py.

    python tools/build_mcq.py --train train.parquet --exclude dev.json --out mcq_train.jsonl \
        --subjects Pathology --other 3000

Each record: system / instruction (question + options A-D) / response ("Answer: B. <option>"
plus the bank's short explanation when it has one). The prompt is the same one
tools/baseline_mcq.py scores with, so the model practises the exact test format.

Every test file given with --exclude (MedMCQA dev, MedQA test, PubMedQA test, ...) is kept out:
  1. any bank question whose normalised text appears in a test file is dropped (whole bank, fast);
  2. the questions picked are then compared with every test item by pdf2dataset/overlap.py
     (similar wording, same question with the options shuffled, ...): matches are dropped too.
So the model never studies a test question, even a reworded one. The dropped rows are listed
in <out>.removed.jsonl (it quotes test questions: keep it with the tests).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pdf2dataset.overlap import load_test, remove_overlap_all  # noqa: E402

SYSTEM = "Answer the medical multiple-choice question with the letter of the best option."


def norm(q: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(q).lower()).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="question bank (.parquet or .json lines)")
    ap.add_argument("--exclude", nargs="*", default=[], help="test files whose questions must not be used")
    ap.add_argument("--out", required=True)
    ap.add_argument("--subjects", nargs="*", default=[], help="keep all questions of these subjects")
    ap.add_argument("--keywords", default="", help="regex: also keep questions whose text or topic matches it")
    ap.add_argument("--max-keep", type=int, default=0, help="cap on subject/keyword matches (0 = all)")
    ap.add_argument("--other", type=int, default=0, help="plus this many random questions from other subjects")
    ap.add_argument("--max-exp-words", type=int, default=120)
    ap.add_argument("--source-id", default="medmcqa_train")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_parquet(a.train) if a.train.endswith(".parquet") else pd.read_json(a.train, lines=True)
    tests = {Path(f).stem: load_test(f) for f in a.exclude}
    banned = {norm(r["question"]) for rows in tests.values() for r in rows}

    zero_based = df["cop"].min() == 0               # HF copy numbers answers 0-3, the GitHub release 1-4
    rows, dropped = [], 0
    for r in df.to_dict("records"):
        if norm(r["question"]) in banned:
            dropped += 1
            continue
        k = int(r["cop"]) - (0 if zero_based else 1)
        if not 0 <= k <= 3:
            continue
        rows.append((r, k))

    rnd = random.Random(a.seed)
    kw = re.compile(a.keywords, re.I) if a.keywords else None

    def match(r):
        return (r.get("subject_name") in a.subjects or
                bool(kw and kw.search(f"{r['question']} {r.get('topic_name') or ''}")))
    picked = bool(a.subjects or kw)
    keep = [x for x in rows if match(x[0])] if picked else rows
    if a.max_keep and len(keep) > a.max_keep:
        keep = rnd.sample(keep, a.max_keep)
    if picked and a.other:
        rest = [x for x in rows if not match(x[0])]
        keep += rnd.sample(rest, min(a.other, len(rest)))
    rnd.shuffle(keep)

    records = []
    for r, k in keep:
        opts = [r["opa"], r["opb"], r["opc"], r["opd"]]
        L = "ABCD"[k]
        resp = f"Answer: {L}. {opts[k]}"
        exp = " ".join(str(r.get("exp") or "").split()[: a.max_exp_words])
        if exp:
            resp += f"\nExplanation: {exp}"
        records.append({
            "system": SYSTEM, "id": str(r.get("id", "")),
            "instruction": f"{r['question']}\n" + "\n".join(f"{x}. {o}" for x, o in zip("ABCD", opts)),
            "response": resp, "type": "mcq", "source": a.source_id, "rights": "open",
            "subject": r.get("subject_name", ""),
        })
    records, removed, summary = remove_overlap_all(records, tests) if tests else (records, [], {})
    with open(a.out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(a.out + ".removed.jsonl", "w", encoding="utf-8") as f:
        for rec in removed:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({"written": len(records), "dropped_as_test_overlap": dropped,
                      "dropped_as_similar_to_test": len(removed), "by_test": summary.get("removed_by_test", {}),
                      "subjects": a.subjects, "keywords": a.keywords, "other": a.other, "out": a.out}))


if __name__ == "__main__":
    main()
