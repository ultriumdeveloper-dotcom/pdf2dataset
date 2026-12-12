"""Turn PubMedQA's automatically labelled training set (pqa_artificial) into training records
for train_lora.py, in the same prompt tools/baseline_mcq.py --words scores with.

    python tools/build_pubmedqa.py --train pqa_artificial.parquet --exclude pqa_labeled.parquet \
        --out pubmedqa_train.jsonl --per-class 7000

Balanced: the same number of "yes" and "no" items (the raw set is ~93% yes, which would teach
the model to always answer yes). Any article in an --exclude file (the scored test set) is dropped.
"""
from __future__ import annotations

import argparse
import json
import random

import pandas as pd

SYSTEM = "Read the abstract and answer the research question with yes, no or maybe."


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=7000)
    ap.add_argument("--max-exp-words", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_parquet(a.train)
    banned_ids, banned_q = set(), set()
    for f in a.exclude:
        t = pd.read_parquet(f)
        banned_ids |= set(t["pubid"].astype(str))
        banned_q |= set(t["question"].str.lower().str.strip())
    before = len(df)
    df = df[~df["pubid"].astype(str).isin(banned_ids) & ~df["question"].str.lower().str.strip().isin(banned_q)]
    dropped = before - len(df)

    rnd = random.Random(a.seed)
    rows = []
    for label in sorted(df["final_decision"].unique()):
        part = df[df["final_decision"] == label].to_dict("records")
        rows += rnd.sample(part, min(a.per_class, len(part)))
    rnd.shuffle(rows)

    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            q = "Abstract: " + " ".join(r["context"]["contexts"]) + "\n\nQuestion: " + r["question"]
            exp = " ".join(str(r.get("long_answer") or "").split()[: a.max_exp_words])
            resp = f"Answer: {r['final_decision']}" + (f"\nExplanation: {exp}" if exp else "")
            f.write(json.dumps({"system": SYSTEM,
                                "instruction": q + "\nAnswer with one word: yes, no, maybe.",
                                "response": resp, "type": "yesno", "source": "pubmedqa_artificial",
                                "rights": "open"}, ensure_ascii=False) + "\n")
    print(json.dumps({"written": len(rows), "dropped_as_test_overlap": dropped, "out": a.out}))


if __name__ == "__main__":
    main()
