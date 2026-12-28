"""Preference pairs (chosen vs rejected answer to the same prompt) for DPO training.

From the scored candidates of rl_collect.py: for every prompt, the best-scoring answer is "chosen" and
the worst is "rejected". A pair is kept only when the gap is clear (--margin) and the chosen answer is
good in itself (--min-chosen): the right letter with a sound explanation, or an open answer without a
mistake. The best of four bad answers is still a bad example. Answers the coach could not mark are left
out. When several answers tie, the two of most similar length are taken, so the agent learns the medicine
and not the length. Every pair records who judged it: rater="rule" (only the exam key and the rules) or
rater="ai" (the coach marked one of the two answers).

Doctor-rated pairs (blueprint 9.6.2, 15.4: "edit and approve" keeps the original and the edited
text, the most valuable training signal) are merged with --clinician <file>, one JSON per line:
    {"system": ..., "instruction": ..., "chosen": <edited/approved>, "rejected": <original>, "reviewer": <id>}
They are labelled rater="clinician" and no reviewer may supply more than --max-per-reviewer of the
round (blueprint 17.5: no single reviewer dominates a cycle).

    python tools/build_pref_pairs.py --scored round/scored.jsonl --out round/pairs.jsonl [--clinician c.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scored", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=0.4)
    ap.add_argument("--min-chosen", type=float, default=0.75, help="lowest reward of a chosen answer")
    ap.add_argument("--clinician")
    ap.add_argument("--max-per-reviewer", type=float, default=0.25, help="share of the clinician pairs")
    a = ap.parse_args()

    pairs, why = [], Counter()
    for line in open(os.path.expanduser(a.scored), encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        cands = sorted((c for c in r["candidates"] if c["total"] is not None), key=lambda c: c["total"], reverse=True)
        if len(cands) < 2:
            why["fewer than 2 marked answers"] += 1
            continue
        best, worst = min(((b, w) for b in cands if b["total"] == cands[0]["total"]
                           for w in cands if w["total"] == cands[-1]["total"]),
                          key=lambda t: abs(len(t[0]["text"]) - len(t[1]["text"])))
        p = best["parts"]
        if best["total"] - worst["total"] < a.margin:
            why["no clear winner"] += 1
            continue
        if p.get("safety", 0) < 0 or p.get("language", 0) < 0 or p.get("form", 0) < 0:
            why["best answer not acceptable"] += 1
            continue
        if r["kind"] == "mcq" and p.get("mcq", 0) < 1:
            why["no answer got the letter right"] += 1
            continue
        if best["total"] < a.min_chosen:
            why["best answer still has a mistake"] += 1
            continue
        by_rule = r["kind"] == "mcq" and not best.get("grade") and not worst.get("grade")
        pairs.append({"system": r["system"], "instruction": r["instruction"], "chosen": best["text"],
                      "rejected": worst["text"], "kind": r["kind"], "lang": r.get("want_lang", "en"),
                      "rater": "rule" if by_rule else "ai",
                      "reward_chosen": best["total"], "reward_rejected": worst["total"]})

    if a.clinician:
        rows = [json.loads(l) for l in open(os.path.expanduser(a.clinician), encoding="utf-8") if l.strip()]
        cap = max(1, int(len(rows) * a.max_per_reviewer))
        per = Counter()
        for c in rows:
            if per[c["reviewer"]] >= cap:
                why["clinician pair over the per-reviewer cap"] += 1
                continue
            per[c["reviewer"]] += 1
            pairs.append({"system": c.get("system", ""), "instruction": c["instruction"], "chosen": c["chosen"],
                          "rejected": c["rejected"], "kind": "open", "lang": c.get("lang", "en"),
                          "rater": "clinician", "reviewer": c["reviewer"]})

    Path(os.path.expanduser(a.out)).parent.mkdir(parents=True, exist_ok=True)
    with open(os.path.expanduser(a.out), "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(json.dumps({"pairs": len(pairs), "by_rater": Counter(p["rater"] for p in pairs),
                      "by_kind": Counter(p["kind"] for p in pairs), "skipped": dict(why),
                      "mean_words": {k: round(sum(len(p[k].split()) for p in pairs) / max(1, len(pairs)), 1) for k in ("chosen", "rejected")}}))


if __name__ == "__main__":
    main()
