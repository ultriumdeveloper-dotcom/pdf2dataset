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

The bank lost the letters "rt" inside words (hypeension, hea, aery) in 23% of its questions; they are put back
(pdf2dataset/spelling.py). A long explanation ends at the end of a sentence, not in the middle of one.

Two options for the RL loop (tools/rl_collect.py, tools/train_grpo.py), both off by default:
  --skip <mix>            leaves out every question the agent was already fine-tuned on
  --explain-first 0.5     half of the questions that have an explanation get it BEFORE the letter. RL can only
                          teach reasoning that comes before the answer; in the usual format the letter comes first.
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
from pdf2dataset.spelling import repair  # noqa: E402

SYSTEM = "Answer the medical multiple-choice question with the letter of the best option."
SYSTEM_EXPLAIN = "Explain the medical multiple-choice question in a few sentences, then give the letter of the best option."
# "Ans. is 'a' i.e., Pentoxifylline", "(b) Tin (Ref: ...)": an explanation that opens by giving the answer away.
GIVES_AWAY = re.compile(r"^\s*(?:(?:ans(?:wer)?\b[\s.:\-]*(?:is\b)?[\s:\-]*(?:option\s+)?[(\['\"`]*[a-d](?![a-z])|[(\['\"`]+[a-d](?![a-z]))"
                        r"[)\]'\"`\s.,:\-]*(?:i\.?\s?e\.?[,\s]*)?|[a-d]\s+i\.\s?e\.?[,\s]*)", re.I)


def norm(q: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(q).lower()).strip()


def shorten(text: str, max_words: int) -> str:
    """At most max_words, and then back to the last end of a sentence if that keeps at least a third."""
    words = text.split()
    if len(words) <= max_words:
        return " ".join(words)
    cut = " ".join(words[:max_words])
    ends = [m.end() for m in re.finditer(r"[a-z0-9)][.!?](?=\s|[A-Z*]|$)", cut)]
    return cut[: ends[-1]] if ends and ends[-1] >= len(cut) / 3 else cut


def without_answer(explanation: str, option: str) -> str:
    """The explanation without an opening that names the letter and repeats the option."""
    text = GIVES_AWAY.sub("", explanation, count=1)
    if text != explanation and text.lower().startswith(option.lower().strip(" .")):
        text = text[len(option.strip(" .")):]
    return text.lstrip(" .,:;-*o\n") if text != explanation else explanation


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
    ap.add_argument("--skip", nargs="*", default=[], help="training files whose exam questions must not be used again")
    ap.add_argument("--explain-first", type=float, default=0.0, metavar="SHARE",
                    help="share (0-1) of the questions with an explanation whose answer explains first and gives the letter last")
    a = ap.parse_args()

    df = pd.read_parquet(a.train) if a.train.endswith(".parquet") else pd.read_json(a.train, lines=True)
    tests = {Path(f).stem: load_test(f) for f in a.exclude}
    banned = {norm(r["question"]) for rows in tests.values() for r in rows}
    used = {norm(repair(re.split(r"\nA\. ", r["instruction"])[0])) for f in a.skip
            for r in map(json.loads, open(f, encoding="utf-8")) if r.get("type") == "mcq"}
    skipped = 0

    zero_based = df["cop"].min() == 0               # HF copy numbers answers 0-3, the GitHub release 1-4
    rows, dropped = [], 0
    for r in df.to_dict("records"):
        if norm(r["question"]) in banned:
            dropped += 1
            continue
        if used and norm(repair(r["question"])) in used:
            skipped += 1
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

    records, rnd_format = [], random.Random(a.seed + 1)
    for r, k in keep:
        opts = [r["opa"], r["opb"], r["opc"], r["opd"]]
        L = "ABCD"[k]
        letter, system = f"Answer: {L}. {opts[k]}", SYSTEM
        exp, resp = shorten(str(r.get("exp") or ""), a.max_exp_words), letter
        if exp:
            resp = f"{letter}\nExplanation: {exp}"
            first = without_answer(exp, str(opts[k]))
            if rnd_format.random() < a.explain_first and len(first.split()) >= 8:
                resp, system = f"Explanation: {first}\n{letter}", SYSTEM_EXPLAIN
        records.append({
            "system": system, "id": str(r.get("id", "")),
            "instruction": f"{r['question']}\n" + "\n".join(f"{x}. {o}" for x, o in zip("ABCD", opts)),
            "response": resp, "type": "mcq", "source": a.source_id, "rights": "open",
            "subject": r.get("subject_name", ""),
        })
    records, removed, summary = remove_overlap_all(records, tests) if tests else (records, [], {})
    repaired = 0
    for rec in records:                             # after the comparison: the test files have the same broken words
        fixed = {f: repair(rec[f]) for f in ("instruction", "response")}
        repaired += fixed["instruction"] != rec["instruction"] or fixed["response"] != rec["response"]
        rec.update(fixed)
    with open(a.out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(a.out + ".removed.jsonl", "w", encoding="utf-8") as f:
        for rec in removed:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({"written": len(records), "dropped_as_test_overlap": dropped,
                      "dropped_as_similar_to_test": len(removed), "by_test": summary.get("removed_by_test", {}),
                      "already_used": skipped, "broken_words_repaired_in": repaired,
                      "explain_first": sum(rec["system"] == SYSTEM_EXPLAIN for rec in records),
                      "subjects": a.subjects, "keywords": a.keywords, "other": a.other, "out": a.out}))


if __name__ == "__main__":
    main()
