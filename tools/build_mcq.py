"""Turn a multiple-choice question bank (MedMCQA layout) into training records for train_lora.py.

    python tools/build_mcq.py --train train.parquet --exclude dev.json --out mcq_train.jsonl \
        --subjects Pathology --other 3000

Each record: system / instruction (question + options A-D) / response ("Answer: B. <option>"
plus the bank's short explanation when it has one). The prompt is the same one
tools/baseline_mcq.py scores with, so the model practises the exact test format.

Any question whose normalised text also appears in an --exclude file (the scored dev set)
is dropped, so the model never studies a test question.
"""
from __future__ import annotations

import argparse
import json
import random
import re

import pandas as pd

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
    banned = set()
    for f in a.exclude:
        for line in open(f, encoding="utf-8"):
            if line.strip():
                banned.add(norm(json.loads(line)["question"]))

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

    with open(a.out, "w", encoding="utf-8") as f:
        for r, k in keep:
            opts = [r["opa"], r["opb"], r["opc"], r["opd"]]
            L = "ABCD"[k]
            resp = f"Answer: {L}. {opts[k]}"
            exp = " ".join(str(r.get("exp") or "").split()[: a.max_exp_words])
            if exp:
                resp += f"\nExplanation: {exp}"
            f.write(json.dumps({
                "system": SYSTEM,
                "instruction": f"{r['question']}\n" + "\n".join(f"{x}. {o}" for x, o in zip("ABCD", opts)),
                "response": resp, "type": "mcq", "source": a.source_id, "rights": "open",
                "subject": r.get("subject_name", ""),
            }, ensure_ascii=False) + "\n")
    print(json.dumps({"written": len(keep), "dropped_as_test_overlap": dropped,
                      "subjects": a.subjects, "keywords": a.keywords, "other": a.other, "out": a.out}))


if __name__ == "__main__":
    main()
