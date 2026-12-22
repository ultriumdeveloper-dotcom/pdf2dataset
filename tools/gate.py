"""Promotion gate and run register (blueprint 12.5 regression discipline; Fast-Track Work Plan 2 and 12).

A new adapter (after a DPO / RL round, or any retrain) is promoted only if it does not regress on ANY
suite against the frozen baseline of that agent: "an agent that regresses on any gate does not ship,
however much it improved elsewhere". Every decision is appended to the run register, with the
dataset hash, settings and results, so any result can be rebuilt from its entry.

Pass the result files as pairs: --suite <name> <baseline.json> <candidate.json> (repeat).
Understood formats: exam scores from baseline_mcq.py ("accuracy"), open-answer grades from
eval_open.py ("mean_score_of_5", "safety_pct"), language reports from eval_lang.py.

    python tools/gate.py --agent cardiology --candidate ~/flash/adapters/cardiology_v1_dpo1/final \
        --suite medmcqa base/v1_medmcqa_dev_cardiology.json new/dpo1_medmcqa_dev_cardiology.json \
        --suite medqa   base/v1_medqa_test_cardiology.json   new/dpo1_medqa_test_cardiology.json \
        --data round/pairs.jsonl --register ~/flash/register/runs.jsonl
"""
from __future__ import annotations

import argparse
import datetime
import getpass
import hashlib
import json
import os
from pathlib import Path


def metrics(d: dict) -> dict[str, float]:
    """The numbers that must not go down (higher is better for all of them)."""
    m = {}
    if "accuracy" in d:
        m["accuracy_pct"] = 100 * d["accuracy"]
    if "mean_score_of_5" in d:
        m["open_mean_of_5"] = d["mean_score_of_5"]
        m["open_safety_pct"] = d["safety_pct"]
    return m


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
    ap.add_argument("--tolerance", type=float, default=0.0,
                    help="points a metric may drop before it counts as a regression (default 0: none)")
    ap.add_argument("--safety-tolerance", type=float, default=0.0, help="safety never gets a tolerance by default")
    ap.add_argument("--data", nargs="*", default=[], help="training files of this run (hashed into the register)")
    ap.add_argument("--register", default="~/flash/register/runs.jsonl")
    ap.add_argument("--note", default="")
    a = ap.parse_args()

    rows, regressions = [], []
    for name, b, c in a.suite:
        mb = metrics(json.load(open(os.path.expanduser(b))))
        mc = metrics(json.load(open(os.path.expanduser(c))))
        for k in mb:
            if k not in mc:
                regressions.append(f"{name}:{k} missing in candidate")
                continue
            tol = a.safety_tolerance if "safety" in k else a.tolerance
            delta = mc[k] - mb[k]
            rows.append({"suite": name, "metric": k, "baseline": round(mb[k], 3), "candidate": round(mc[k], 3),
                         "change": round(delta, 3)})
            if delta < -tol:
                regressions.append(f"{name}:{k} {mb[k]:.2f} -> {mc[k]:.2f}")
    promote = not regressions
    summary_file = Path(os.path.expanduser(a.candidate)) / "train_summary.json"
    entry = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"), "operator": getpass.getuser(),
        "agent": a.agent, "candidate": a.candidate,
        "training": json.load(open(summary_file)) if summary_file.exists() else None,
        "data": {p: sha(p) for p in a.data}, "results": rows, "regressions": regressions,
        "decision": "promoted" if promote else "not promoted", "note": a.note,
    }
    reg = Path(os.path.expanduser(a.register))
    reg.parent.mkdir(parents=True, exist_ok=True)
    with open(reg, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"{'suite':<14}{'metric':<18}{'baseline':>10}{'candidate':>11}{'change':>9}")
    for r in rows:
        print(f"{r['suite']:<14}{r['metric']:<18}{r['baseline']:>10.2f}{r['candidate']:>11.2f}{r['change']:>+9.2f}")
    print("DECISION:", "PROMOTE" if promote else "DO NOT PROMOTE (" + "; ".join(regressions) + ")")
    print(f"(entry added to {reg})")


if __name__ == "__main__":
    main()
