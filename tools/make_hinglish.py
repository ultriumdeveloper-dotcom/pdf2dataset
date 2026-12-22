"""Hinglish training pairs (blueprint 11.5: Hinglish is a fine-tuning problem, not a translation one).

Takes an agent's English training pairs and has Qwen3-32B (local, on Pragya) rewrite each one the
way Indian users actually type: romanised Hindi mixed with English, medical terms left in English.
Then every rewrite is checked by rule, and dropped if any check fails:
  * every protected span of the English pair (numbers, doses, units, drug and test names) appears
    verbatim in the Hinglish pair (a dose survives or it does not)
  * the question and the answer are detected as Hinglish, not English and not Devanagari
  * negation kept: if the English answer contains a negation, the Hinglish answer contains one
  * the answer is not much shorter than the English one (nothing silently left out)
Kept pairs carry provenance: source pair id, generator model, prompt version, date.

The Fast-Track Work Plan asks for about 15% of questions in romanised Hindi or Hinglish, so by default
15% of the pairs are rewritten. Only training pairs are used, never the locked test files.

    python tools/make_hinglish.py --train ~/flash/datasets/nephrology/combined/train.jsonl \
        --out ~/flash/datasets/nephrology/_hinglish/hinglish_pairs.jsonl \
        --base-url http://127.0.0.1:30000/v1 [--share 0.15]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ulang as u  # noqa: E402

PROMPT_VERSION = "hinglish-v1"
SYSTEM = (
    "You rewrite medical question-and-answer pairs into Hinglish, the way people in North India type on "
    "WhatsApp: Hindi written in the Latin alphabet, mixed naturally with English. Rules:\n"
    "1. Keep every medical term, drug name, test name, number, unit, range and dose EXACTLY as in the "
    "English, character for character (for example '6.5 %', 'HbA1c', '140/90 mmHg', 'metformin').\n"
    "2. Do not add or remove any medical fact. Keep every 'not', 'no' and 'never' (as nahi, mat, bina...).\n"
    "3. Use the Latin alphabet only, no Devanagari. Sound natural, not like a word-for-word translation.\n"
    "4. The question should sound like a real person asking; the answer like a doctor explaining in Hinglish.\n"
    "Reply with JSON only: {\"question\": \"...\", \"answer\": \"...\"}")


def ask(base_url, model, q, a) -> dict:
    r = requests.post(f"{base_url}/chat/completions", timeout=300, json={
        "model": model, "temperature": 0.7, "max_tokens": 1500,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": json.dumps({"question": q, "answer": a}, ensure_ascii=False)}],
        "chat_template_kwargs": {"enable_thinking": False}})
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}


def check(en_q: str, en_a: str, hq: str, ha: str) -> list[str]:
    """Reasons to reject (empty = keep)."""
    bad = []
    spans = u.protect(en_q).spans + u.protect(en_a).spans
    lost = u.spans_intact(spans, hq + "\n" + ha)
    if lost:
        bad.append(f"spans_lost:{lost[:3]}")
    if re.search(r"[\u0900-\u097F]", hq + ha):
        bad.append("devanagari")
    for name, text in (("question", hq), ("answer", ha)):
        if u.detect_language(text).lang != u.HINGLISH:
            bad.append(f"{name}_not_hinglish")
    if u.has_negation(en_a) and not (u.has_negation(ha, u.HINGLISH) or u.has_negation(ha, "en")):
        bad.append("negation_lost")
    if len(ha.split()) < 0.6 * len(en_a.split()):
        bad.append("answer_too_short")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--share", type=float, default=0.15)
    ap.add_argument("--max", type=int, default=0, help="cap on pairs to rewrite (0 = share only)")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.expanduser(a.train), encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("instruction") and r.get("response")]
    # open questions only: exam-question records (options A-D) stay English
    rows = [r for r in rows if not re.search(r"\nA\. .*\nB\. ", r["instruction"])]
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    n = int(len(rows) * a.share)
    if a.max:
        n = min(n, a.max)
    todo = rows[:n]
    out_path = Path(os.path.expanduser(a.out))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_name(out_path.stem + "_log.jsonl")
    done = set()
    if log_path.exists():                                   # resume: skip pairs already tried
        done = {json.loads(l)["src_id"] for l in open(log_path, encoding="utf-8") if l.strip()}
    today = datetime.date.today().isoformat()

    def work(r):
        src_id = hashlib.sha256((r["instruction"] + r["response"]).encode()).hexdigest()[:16]
        if src_id in done:
            return None
        try:
            h = ask(a.base_url, a.model, r["instruction"], r["response"])
            hq, ha = str(h.get("question", "")).strip(), str(h.get("answer", "")).strip()
            why = check(r["instruction"], r["response"], hq, ha) if hq and ha else ["empty"]
        except Exception as e:                              # a failed call is logged, not fatal
            hq = ha = ""
            why = [f"error:{type(e).__name__}"]
        rec = None
        if not why:
            rec = {"system": (r.get("system", "") + " " + u.HINGLISH_STYLE).strip(), "instruction": hq, "response": ha, "language": "hinglish",
                   "provenance": {"src_id": src_id, "generator": a.model, "prompt_version": PROMPT_VERSION,
                                  "date": today, "source": r.get("source", r.get("provenance"))}}
        return src_id, why, rec

    kept = tried = 0
    with ThreadPoolExecutor(a.concurrency) as pool, open(out_path, "a", encoding="utf-8") as out, \
            open(log_path, "a", encoding="utf-8") as log:
        for res in pool.map(work, todo):
            if res is None:
                continue
            src_id, why, rec = res
            tried += 1
            log.write(json.dumps({"src_id": src_id, "rejected": why}) + "\n")
            if rec:
                kept += 1
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps({"pairs_in_train": len(rows), "selected": n, "tried_now": tried, "kept_now": kept,
                      "out": str(out_path)}))


if __name__ == "__main__":
    main()
