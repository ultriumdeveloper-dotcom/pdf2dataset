"""Build an open-answer test from held-out articles (never used in training), with a local model.

    python tools/make_open_test.py --articles <dir of .txt> --out open_test.jsonl \
        --base-url http://127.0.0.1:30000/v1 --model Qwen/Qwen3-32B --per-article 2 \
        --system "<the agent's system prompt>"

For each article it takes up to two text windows (skipping the abstract's study details where it
can), asks the model for questions a specialist should be able to answer from general knowledge
(not about the article itself), with full reference answers. Every item then goes through the same
two-pass check as the training pairs (pdf2dataset/judge.py); only items both passes approve are kept.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pdf2dataset.judge import PASSES, verdict  # noqa: E402

TYPES = {
    "explanation": "what a concept, condition or finding is or means",
    "mechanism": "how or why a kidney disease process or physiological change happens",
    "clinical_vignette": "a short realistic patient case (age, history, key findings and lab values) asking "
                         "what is most likely going on and why",
    "lab_interpretation": "a set of lab values (creatinine, eGFR, urine findings, electrolytes, blood gas or "
                          "proteinuria) asking what they indicate",
    "comparison": "how two related conditions, findings or mechanisms differ",
}

WRITER = ("You write exam questions for nephrology trainees. From the text below, write {n} questions of these "
          "types: {types}. Each question must test established nephrology knowledge that a specialist would "
          "know without the text. It must stand alone: never mention the text, the study, the article, its "
          "authors, its patients or its statistics. Write a complete, accurate reference answer (60-200 words) "
          "for each. Never give a treatment, drug dose or diagnosis addressed to a patient. Reply with JSON "
          "only: [{{\"type\": \"...\", \"question\": \"...\", \"answer\": \"...\"}}].\n\nTEXT:\n{text}")

BAN = re.compile(r"\b(the|this) (passage|text|study|article|paper|review|authors?|trial|cohort)\b", re.I)


def chat(base_url, model, system, user, max_tokens):
    r = requests.post(f"{base_url}/chat/completions", timeout=600, json={
        "model": model, "temperature": 0.3, "max_tokens": max_tokens,
        "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}],
        "chat_template_kwargs": {"enable_thinking": False}})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def windows(text: str, n: int, size: int = 700) -> list[str]:
    words = text.split()
    start = min(len(words) // 6, 400)                      # skip most of the abstract
    body = words[start:] if len(words) - start > size else words
    if len(body) <= size:
        return [" ".join(body)]
    step = max(size, (len(body) - size) // max(1, n - 1))
    return [" ".join(body[i:i + size]) for i in range(0, len(body) - size + 1, step)][:n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--articles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--per-article", type=int, default=2)
    ap.add_argument("--system", required=True, help="system prompt the agent is asked with")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rnd = random.Random(a.seed)
    files = sorted(Path(a.articles).expanduser().glob("*.txt"))
    jobs = []
    for f in files:
        for k, w in enumerate(windows(f.read_text(encoding="utf-8", errors="ignore"), a.per_article)):
            jobs.append((f.stem, k, w, rnd.sample(sorted(TYPES), 1)[0]))

    def write(job):
        art, k, text, t = job
        user = WRITER.format(n=1, types=f"{t} ({TYPES[t]})", text=text)
        try:
            reply = chat(a.base_url, a.model, "", user, 900)
            m = re.search(r"\[.*\]", reply, re.S)
            items = json.loads(m.group(0)) if m else []
        except Exception:
            items = []
        out = []
        for i, it in enumerate(items[:1]):
            q, ans = str(it.get("question", "")).strip(), str(it.get("answer", "")).strip()
            if len(q.split()) >= 5 and len(ans.split()) >= 20 and not BAN.search(q):
                out.append({"id": f"{art}-{k}-{i}", "article": art, "type": it.get("type") or t,
                            "instruction": q, "response": ans, "context": text})
        return out

    with ThreadPoolExecutor(32) as ex:
        items = [x for r in ex.map(write, jobs) for x in r]

    def check(it):
        user = f"PASSAGE:\n{it['context']}\n\nQUESTION:\n{it['instruction']}\n\nANSWER:\n{it['response']}"
        for p in PASSES:
            try:
                reply = chat(a.base_url, a.model, PASSES[p], user, 200)
                v = json.loads(re.search(r"\{.*\}", reply, re.S).group(0))
            except Exception:
                return None
            if not verdict(p, v):
                return None
        return it

    with ThreadPoolExecutor(32) as ex:
        kept = [x for x in ex.map(check, items) if x]

    with open(Path(a.out).expanduser(), "w", encoding="utf-8") as f:
        for it in kept:
            it = {k: v for k, v in it.items() if k != "context"}
            it["system"] = a.system
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    types = {}
    for it in kept:
        types[it["type"]] = types.get(it["type"], 0) + 1
    print(json.dumps({"articles": len(files), "windows": len(jobs), "written": len(items),
                      "kept_after_check": len(kept), "by_type": types, "out": a.out}))


if __name__ == "__main__":
    main()
