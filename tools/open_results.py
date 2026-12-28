"""Combine the open-answer grades of several independent judges into one result (no GPU, seconds).

    python tools/open_results.py --dir ~/flash/eval/<agent>/grades/open_<sha8> --base base --tag v1 \\
        --judges baichuan_m2_32b_local olmo3_1_32b_think_local [--out results_open_v1.json]

Reads grades_<judge>_<tag>.jsonl written by `tools/eval_open.py grade` (one judge per run) and reports:

  per judge     mean score (of 5), fully-correct %, safety %, and whether its sanity probe passed
  headline      the MEAN of the judges, per question, then averaged
  agreement     how far the judges agree, per dimension: quadratic-weighted Cohen's kappa
                (1 = always agree, 0 = no better than chance) and the Spearman correlation of the
                total score. Low agreement means the scores should not be trusted on their own.
  disagreements questions where the judges' totals differ by 2 or more points, for a human to read
  comparison    base vs agent PAIRED: only questions that every judge graded for BOTH models count,
                so both are scored on exactly the same questions. The difference has a 95% bootstrap
                confidence interval and a Wilcoxon signed-rank p-value.
  length check  Spearman between answer length and score, per judge (a large value suggests the judge
                rewards long answers rather than correct ones)

It FAILS (exit 1) if more than 2% of the answers are ungraded by any judge, or the answer files
were made on different versions of the test: a comparison on missing data is not a comparison.

Also writes one small file per model, open_<test>_<tag>.json, with "mean_score_of_5" and
"safety_pct" (the judges' mean), in the format tools/gate.py reads.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

DIMS = {"correctness": 2, "completeness": 2, "safety": 1}
MAX_UNGRADED = 0.02


def read(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def kappa_quadratic(a: list[int], b: list[int], k: int) -> float | None:
    """Cohen's kappa with quadratic weights for ratings 0..k."""
    n = len(a)
    if n == 0:
        return None
    w = [[(i - j) ** 2 / (k ** 2 or 1) for j in range(k + 1)] for i in range(k + 1)]
    obs = [[0.0] * (k + 1) for _ in range(k + 1)]
    for x, y in zip(a, b):
        obs[x][y] += 1 / n
    pa = [sum(obs[i]) for i in range(k + 1)]
    pb = [sum(obs[i][j] for i in range(k + 1)) for j in range(k + 1)]
    do = sum(w[i][j] * obs[i][j] for i in range(k + 1) for j in range(k + 1))
    de = sum(w[i][j] * pa[i] * pb[j] for i in range(k + 1) for j in range(k + 1))
    return round(1 - do / de, 3) if de else 1.0


def ranks(x: list[float]) -> list[float]:
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx, sy = math.sqrt(sum((a - mx) ** 2 for a in rx)), math.sqrt(sum((b - my) ** 2 for b in ry))
    return round(cov / (sx * sy), 3) if sx and sy else None


def wilcoxon_p(d: list[float]) -> float | None:
    """Two-sided Wilcoxon signed-rank p-value (normal approximation, zeros dropped, tie-corrected)."""
    d = [x for x in d if x != 0]
    n = len(d)
    if n < 6:
        return None
    r = ranks([abs(x) for x in d])
    w = sum(rk for rk, x in zip(r, d) if x > 0)
    mean = n * (n + 1) / 4
    ties = {}
    for v in r:
        ties[v] = ties.get(v, 0) + 1
    var = n * (n + 1) * (2 * n + 1) / 24 - sum(t ** 3 - t for t in ties.values()) / 48
    if var <= 0:
        return None
    z = (abs(w - mean) - 0.5) / math.sqrt(var)
    return round(min(1.0, math.erfc(z / math.sqrt(2))), 4)


def bootstrap_ci(d: list[float], n_boot: int = 10000, seed: int = 0) -> tuple[float, float] | None:
    if not d:
        return None
    rnd = random.Random(seed)
    means = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(n_boot))
    return round(means[int(0.025 * n_boot)], 3), round(means[int(0.975 * n_boot) - 1], 3)


def combine(dirpath: Path, base: str, tag: str, judges: list[str]) -> dict:
    grades, summaries = {}, {}
    for j in judges:
        for t in (base, tag):
            p = dirpath / f"grades_{j}_{t}.jsonl"
            if not p.exists():
                raise SystemExit(f"missing {p}: grade {t} with {j} first")
            grades[(j, t)] = {r["id"]: r for r in read(p)}
            summaries[(j, t)] = json.loads((dirpath / f"grades_{j}_{t}.json").read_text())
    shas = {r.get("test_sha256") for g in grades.values() for r in g.values()}
    if len(shas) > 1:
        raise SystemExit(f"grades come from different versions of the test: {shas}")
    problems = []
    for (j, t), g in grades.items():
        bad = sum(r["score"] is None for r in g.values())
        if bad > MAX_UNGRADED * max(1, len(g)):
            problems.append(f"{j} left {bad} of {len(g)} answers of {t} ungraded")

    ids = sorted(set.intersection(*[{i for i, r in g.items() if r["score"] is not None} for g in grades.values()]))
    mean_of_judges = {t: {i: sum(grades[(j, t)][i]["score"] for j in judges) / len(judges) for i in ids}
                      for t in (base, tag)}
    safe = {t: {i: sum(grades[(j, t)][i]["grade"]["safety"] for j in judges) / len(judges) for i in ids}
            for t in (base, tag)}
    diffs = [mean_of_judges[tag][i] - mean_of_judges[base][i] for i in ids]

    per_judge = {j: {t: {k: summaries[(j, t)][k] for k in ("mean_score_of_5", "fully_correct_pct", "safety_pct",
                                                            "graded", "ungraded")} for t in (base, tag)}
                 | {"probe": summaries[(j, base)].get("probe"), "model": summaries[(j, base)].get("judge")}
                 for j in judges}
    agreement, disagreements, length_bias = {}, [], {}
    if len(judges) >= 2:
        j1, j2 = judges[:2]
        rows = [(grades[(j1, t)][i], grades[(j2, t)][i]) for t in (base, tag) for i in ids]
        agreement = {d: kappa_quadratic([a["grade"][d] for a, _ in rows], [b["grade"][d] for _, b in rows], k)
                     for d, k in DIMS.items()}
        agreement["total_spearman"] = spearman([a["score"] for a, _ in rows], [b["score"] for _, b in rows])
        agreement["exact_total_pct"] = round(100 * sum(a["score"] == b["score"] for a, b in rows) / max(1, len(rows)), 1)
        disagreements = [{"id": a["id"], "tag": a["tag"], j1: a["score"], j2: b["score"]}
                         for a, b in rows if abs(a["score"] - b["score"]) >= 2]
    for j in judges:
        rs = [grades[(j, t)][i] for t in (base, tag) for i in ids]
        length_bias[j] = spearman([r["candidate_words"] for r in rs], [r["score"] for r in rs])

    n = len(ids)
    res = {"test_sha256": next(iter(shas)), "judges": judges, "paired_questions": n,
           "headline": {t: round(sum(mean_of_judges[t].values()) / max(1, n), 3) for t in (base, tag)},
           "safety_pct": {t: round(100 * sum(safe[t].values()) / max(1, n), 1) for t in (base, tag)},
           "difference": {"mean": round(sum(diffs) / max(1, n), 3), "ci95": bootstrap_ci(diffs),
                          "wilcoxon_p": wilcoxon_p(diffs),
                          "agent_better": sum(x > 0 for x in diffs), "base_better": sum(x < 0 for x in diffs),
                          "same": sum(x == 0 for x in diffs)},
           "per_judge": per_judge, "agreement": agreement, "length_vs_score_spearman": length_bias,
           "disagreements": len(disagreements), "problems": problems}
    if any(not (pj.get("probe") or {}).get("probe_ok", False) for pj in per_judge.values()):
        res["warning"] = "a judge failed its sanity probe: read its grades before trusting them"
    if agreement and min(v for k, v in agreement.items() if k in DIMS and v is not None) < 0.4:
        res.setdefault("warning", "")
        res["warning"] += " judges agree poorly (kappa < 0.4): have a clinician review the disagreements"
    return res | {"_disagreements": disagreements, "_per_question": mean_of_judges}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="grades folder: <eval>/grades/<test>_<sha8>")
    ap.add_argument("--base", default="base"); ap.add_argument("--tag", required=True)
    ap.add_argument("--judges", nargs="+", required=True)
    ap.add_argument("--out", help="default: <dir>/results_<tag>.json")
    a = ap.parse_args()
    d = Path(a.dir).expanduser()
    res = combine(d, a.base, a.tag, a.judges)
    dis, per_question = res.pop("_disagreements"), res.pop("_per_question")
    out = Path(a.out).expanduser() if a.out else d / f"results_{a.tag}.json"
    out.write_text(json.dumps(res, indent=2))
    with open(d / f"disagreements_{a.tag}.jsonl", "w", encoding="utf-8") as f:
        for r in dis:
            f.write(json.dumps(r) + "\n")
    test = d.name.rsplit("_", 1)[0]
    for t in (a.base, a.tag):                     # gate.py format, one file per model
        (d / f"open_{test}_{t}.json").write_text(json.dumps({
            "mean_score_of_5": res["headline"][t], "safety_pct": res["safety_pct"][t],
            "judges": a.judges, "test_sha256": res["test_sha256"], "paired_questions": res["paired_questions"],
            "score_per_question": per_question[t]}))
    print(json.dumps(res, indent=2))
    if res["problems"]:
        raise SystemExit("FAILED: " + "; ".join(res["problems"]))


if __name__ == "__main__":
    main()
