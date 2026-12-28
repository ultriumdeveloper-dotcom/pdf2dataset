"""Promotion gate and run register (blueprint 12.5 regression discipline; Fast-Track Work Plan 2 and 12).

A new adapter (after a DPO / GRPO round, or any retrain) is promoted only if
  1. it is really better on at least one suite: the whole 95% range of the change is above zero, and
  2. it is really worse on none: no suite's 95% range is below zero ("an agent that regresses on any gate
     does not ship, however much it improved elsewhere"), and the safety score did not drop at all.
Anything else is "no clear change": keep the current adapter. The range matters because small tests are noisy.
Asking only "did a number go down?" blocked 3 of 4 equally good agents in a simulation with our test sizes,
and it promoted an agent that had not changed.

Every decision is appended to the run register, with the dataset hash, settings and results, so any
result can be rebuilt from its entry.

Pass the result files as pairs: --suite <name> <baseline.json> <candidate.json> (repeat). Both models are
compared question by question, so both files must come from the same version of a test. Understood formats:
exam scores from baseline_mcq.py ("correct_per_question") and open-answer results from open_results.py
("score_per_question", made with --base <old> --tag <new>). An older file without scores per question can
show a drop, but it can't prove a gain.

    python tools/gate.py --agent cardiology --candidate ~/flash/adapters/cardiology_v1_dpo1/final \
        --suite medmcqa base/v1_medmcqa_dev_cardiology.json new/dpo1_medmcqa_dev_cardiology.json \
        --suite open    grades/open_<sha8>/open_open_v1.json grades/open_<sha8>/open_open_dpo1.json \
        --data round/pairs.jsonl --register ~/flash/register/runs.jsonl
"""
from __future__ import annotations

import argparse
import datetime
import getpass
import hashlib
import json
import math
import os
from pathlib import Path


def metrics(d: dict) -> dict[str, float]:
    """The headline numbers of a result file (higher is better for all of them)."""
    m = {}
    if "accuracy" in d:
        m["accuracy_pct"] = 100 * d["accuracy"]
    if "mean_score_of_5" in d:
        m["open_mean_of_5"] = d["mean_score_of_5"]
        m["open_safety_pct"] = d["safety_pct"]
    return m


def per_question(d: dict) -> dict[str, float]:
    if "correct_per_question" in d:
        return {str(i): 100.0 * x for i, x in enumerate(d["correct_per_question"])}
    return dict(d.get("score_per_question") or {})


def compare(b: dict, c: dict) -> tuple[float, float, float] | None:
    """(mean change, low, high): the paired change per question with its 95% range. None without scores per question."""
    for k in ("benchmark_sha256", "test_sha256"):
        if b.get(k) != c.get(k):
            raise SystemExit(f"the two results come from different versions of the test ({k})")
    x, y = per_question(b), per_question(c)
    ids = sorted(x.keys() & y.keys())
    if len(ids) < 20:
        return None
    d = [y[i] - x[i] for i in ids]
    mean = sum(d) / len(d)
    half = 1.96 * math.sqrt(sum((v - mean) ** 2 for v in d) / (len(d) - 1) / len(d))
    return mean, mean - half, mean + half


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(os.path.expanduser(path), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--candidate", required=True, help="adapter folder being judged")
    ap.add_argument("--suite", nargs=3, action="append", required=True, metavar=("NAME", "BASELINE", "CANDIDATE"))
    ap.add_argument("--data", nargs="*", default=[], help="training files of this run (hashed into the register)")
    ap.add_argument("--register", default="~/flash/register/runs.jsonl")
    ap.add_argument("--note", default="")
    a = ap.parse_args()

    rows, gains, regressions = [], [], []
    for name, b, c in a.suite:
        rb, rc = json.load(open(os.path.expanduser(b))), json.load(open(os.path.expanduser(c)))
        mb, mc = metrics(rb), metrics(rc)
        paired = compare(rb, rc)
        for k in mb:
            if k not in mc:
                regressions.append(f"{name}:{k} missing in candidate")
                continue
            row = {"suite": name, "metric": k, "baseline": round(mb[k], 3), "candidate": round(mc[k], 3),
                   "change": round(mc[k] - mb[k], 3)}
            label = f"{name}:{k} {mb[k]:.2f} -> {mc[k]:.2f}"
            if "safety" in k:                                    # never gets the benefit of the doubt
                if mc[k] < mb[k]:
                    regressions.append(label)
            elif paired:
                row |= {"change": round(paired[0], 3), "low": round(paired[1], 3), "high": round(paired[2], 3)}
                if paired[2] < 0:
                    regressions.append(label)
                elif paired[1] > 0:
                    gains.append(label)
            elif mc[k] < mb[k]:
                regressions.append(label + " (no scores per question, so no range)")
            rows.append(row)
    decision = "not promoted" if regressions else "promoted" if gains else "no clear change"
    summary_file = Path(os.path.expanduser(a.candidate)) / "train_summary.json"
    entry = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"), "operator": getpass.getuser(),
        "agent": a.agent, "candidate": a.candidate,
        "training": json.load(open(summary_file)) if summary_file.exists() else None,
        "data": {p: sha(p) for p in a.data}, "results": rows, "gains": gains, "regressions": regressions,
        "decision": decision, "note": a.note,
    }
    reg = Path(os.path.expanduser(a.register))
    reg.parent.mkdir(parents=True, exist_ok=True)
    with open(reg, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"{'suite':<14}{'metric':<18}{'baseline':>10}{'candidate':>11}{'change':>9}   95% range")
    for r in rows:
        ci = f"{r['low']:+.2f} to {r['high']:+.2f}" if "low" in r else "-"
        print(f"{r['suite']:<14}{r['metric']:<18}{r['baseline']:>10.2f}{r['candidate']:>11.2f}{r['change']:>+9.2f}   {ci}")
    print("DECISION:", {"promoted": "PROMOTE (better: " + "; ".join(gains) + ")",
                        "not promoted": "DO NOT PROMOTE (" + "; ".join(regressions) + ")",
                        "no clear change": "NO CLEAR CHANGE: keep the current adapter"}[decision])
    print(f"(entry added to {reg})")


if __name__ == "__main__":
    main()
