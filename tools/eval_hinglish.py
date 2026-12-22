"""Hinglish test material and the language-match measure (blueprint 11.5: evaluated separately).

Built only from HELD-OUT material (the locked exam subsets and the locked open-answer test), never
from training pairs. Qwen3-32B rewrites the question stem into Hinglish; options, numbers and terms
are kept verbatim and checked by rule (tools/ulang.py). The annotators then correct a sample by hand
(Fast-Track Work Plan 7.4: "annotators write Hinglish items directly"), which replaces these drafts.

  mcq   : held-out exam file -> same questions with Hinglish stems (scored with baseline_mcq.py and
          compared with the English score: the gap should be at most 2 points)
  open  : locked open_test.jsonl -> Hinglish questions with the same reference answers (answered with
          eval_open.py answer, graded with eval_open.py grade, exactly like the English test)
  match : answers file -> share of answers written in the language the question was asked in

    python tools/eval_hinglish.py mcq  --in medqa_test_cardiology.json --out medqa_test_cardiology_hinglish.json
    python tools/eval_hinglish.py open --in open_test.jsonl --out open_test_hinglish.jsonl
    python tools/eval_hinglish.py match --answers answers_v2_hinglish.jsonl --expect hinglish
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ulang as u  # noqa: E402

SYSTEM = ("Rewrite the user's medical question in Hinglish, the way a person in North India would type it: "
          "Hindi in the Latin alphabet mixed with English. Keep every medical term, drug and test name, number, "
          "unit and dose exactly as written. Keep the meaning exactly, including every 'not'. Latin alphabet only. "
          "Reply with the rewritten question only.")


def rewrite(base_url, model, text) -> str:
    r = requests.post(f"{base_url}/chat/completions", timeout=300, json={
        "model": model, "temperature": 0.3, "max_tokens": 800,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        "chat_template_kwargs": {"enable_thinking": False}})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def ok(en: str, hi: str) -> bool:
    return (not u.spans_intact(u.protect(en).spans, hi) and u.detect_language(hi).lang == u.HINGLISH
            and not re.search(r"[\u0900-\u097F]", hi)
            and (not u.has_negation(en) or u.has_negation(hi, u.HINGLISH) or u.has_negation(hi, "en")))


def convert(a, field: str) -> None:
    rows = [json.loads(l) for l in open(os.path.expanduser(a.inp), encoding="utf-8") if l.strip()]

    def work(r):
        for _ in range(3):                                   # up to 3 tries per question
            h = rewrite(a.base_url, a.model, r[field])
            if ok(r[field], h):
                r2 = dict(r)
                r2[field] = h
                r2["language"] = "hinglish"
                if "system" in r2:                       # same reply-style line the agent is trained with
                    r2["system"] = r2["system"] + " " + u.HINGLISH_STYLE
                return r2
        return None

    with ThreadPoolExecutor(a.concurrency) as pool:
        res = list(pool.map(work, rows))
    kept = [r for r in res if r]
    with open(os.path.expanduser(a.out), "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"in": len(rows), "kept": len(kept), "out": a.out,
                      "note": "machine drafts: annotators correct a sample before the gate counts"}))


def match(a) -> None:
    rows = [json.loads(l) for l in open(os.path.expanduser(a.answers), encoding="utf-8") if l.strip()]
    key = next(k for k in ("candidate", "answer", "agent", "output") if k in rows[0])
    langs = [u.detect_language(r[key]).lang for r in rows]
    share = sum(l == a.expect for l in langs) / max(1, len(langs))
    print(json.dumps({"answers": len(rows), "expected": a.expect, "match_pct": round(100 * share, 1),
                      "by_language": {l: langs.count(l) for l in set(langs)}}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("mcq", "open"):
        p = sub.add_parser(name)
        p.add_argument("--in", dest="inp", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
        p.add_argument("--model", default="Qwen/Qwen3-32B")
        p.add_argument("--concurrency", type=int, default=32)
    m = sub.add_parser("match")
    m.add_argument("--answers", required=True)
    m.add_argument("--expect", default=u.HINGLISH)
    a = ap.parse_args()
    if a.cmd == "mcq":
        convert(a, "question")
    elif a.cmd == "open":
        convert(a, "instruction")
    else:
        match(a)


if __name__ == "__main__":
    main()
