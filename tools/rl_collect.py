"""One round of the preference / RL loop, collection half: the agent answers, the answers are scored.

  items  : pick prompts from the agent's TRAINING material only (never the locked tests):
           exam questions (_mcq/medmcqa_<agent>.jsonl, right letter known), open questions with a
           reference answer (combined/train.jsonl), and Hinglish questions (_hinglish/hinglish_pairs.jsonl)
  sample : the current agent writes K different answers to each prompt (vLLM with the LoRA adapter)
  judge  : open answers are graded by Qwen3-32B against the reference (same grader as the open test),
           then every answer gets its rewards (tools/rewards.py)

    python tools/rl_collect.py items  --agent cardiology --out-root ~/flash/datasets --out round/items.jsonl
    python tools/rl_collect.py sample --items round/items.jsonl --base-url http://127.0.0.1:30200/v1 \
        --model agent --k 4 --out round/candidates.jsonl
    python tools/rl_collect.py judge  --candidates round/candidates.jsonl --base-url http://127.0.0.1:30100/v1 \
        --out round/scored.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rewards as R  # noqa: E402
import ulang as u  # noqa: E402

MCQ_RE = re.compile(r"\nA\. .*\nB\. ", re.S)


def read(p):
    p = Path(os.path.expanduser(p))
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def items(a) -> None:
    root = Path(os.path.expanduser(a.out_root)) / a.agent
    rng = random.Random(a.seed)
    out = []
    mcq_file = root / "_mcq" / f"medmcqa_{a.agent}.jsonl"
    if not mcq_file.exists():                      # older agents named it by topic (e.g. medmcqa_renal.jsonl)
        mcq_file = next(iter(sorted((root / "_mcq").glob("medmcqa_*.jsonl"))), mcq_file)
    mcqs = read(mcq_file)
    rng.shuffle(mcqs)
    for r in mcqs[: a.n_mcq]:
        m = re.match(r"Answer:\s*([A-D])", r["response"])
        if m:
            out.append({"kind": "mcq", "system": r.get("system", ""), "instruction": r["instruction"],
                        "response": r["response"], "gold": m.group(1), "want_lang": "en"})
    opens = [r for r in read(root / "combined" / "train.jsonl") if not MCQ_RE.search(r["instruction"])]
    rng.shuffle(opens)
    for r in opens[: a.n_open]:
        out.append({"kind": "open", "system": r.get("system", ""), "instruction": r["instruction"],
                     "response": r["response"], "want_lang": "en"})
    hing = read(root / "_hinglish" / "hinglish_pairs.jsonl")
    rng.shuffle(hing)
    for r in hing[: a.n_hinglish]:
        out.append({"kind": "open", "system": r.get("system", ""), "instruction": r["instruction"],
                    "response": r["response"], "want_lang": u.HINGLISH})
    for i, it in enumerate(out):
        it["id"] = i
    Path(os.path.expanduser(a.out)).parent.mkdir(parents=True, exist_ok=True)
    with open(os.path.expanduser(a.out), "w", encoding="utf-8") as f:
        for it in out:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(json.dumps({"items": len(out), "mcq": sum(i["kind"] == "mcq" for i in out),
                      "open": sum(i["kind"] == "open" and i["want_lang"] == "en" for i in out),
                      "hinglish": sum(i["want_lang"] == u.HINGLISH for i in out)}))


def sample(a) -> None:
    its = read(a.items)

    def work(it):
        prompt = f"[INST] {it['system']}\n\n{it['instruction']} [/INST]"
        r = requests.post(f"{a.base_url}/completions", timeout=600, json={
            "model": a.model, "prompt": prompt, "n": a.k, "temperature": a.temperature, "top_p": 0.95,
            "max_tokens": 120 if it["kind"] == "mcq" else a.max_tokens, "stop": ["[INST]", "</s>"],
            "repetition_penalty": 1.05, "seed": it["id"]})
        r.raise_for_status()
        return {**it, "candidates": [c["text"].strip() for c in r.json()["choices"]]}

    with ThreadPoolExecutor(a.concurrency) as pool, open(os.path.expanduser(a.out), "w", encoding="utf-8") as f:
        for res in pool.map(work, its):
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(json.dumps({"items": len(its), "k": a.k, "out": a.out}))


def judge(a) -> None:
    from eval_open import GRADER                       # the same grader as the open-answer test
    rows = read(a.candidates)

    def grade(question, reference, cand):
        r = requests.post(f"{a.base_url}/chat/completions", timeout=300, json={
            "model": a.model, "temperature": 0, "max_tokens": 200,
            "messages": [{"role": "system", "content": GRADER},
                         {"role": "user", "content": f"Question:\n{question}\n\nReference answer:\n{reference}\n\n"
                                                     f"Candidate answer:\n{cand}"}],
            "chat_template_kwargs": {"enable_thinking": False}})
        r.raise_for_status()
        m = re.search(r"\{.*\}", r.json()["choices"][0]["message"]["content"], re.S)
        try:
            return json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            return None

    def work(row):
        scored = []
        for c in row["candidates"]:
            g = grade(row["instruction"], row["response"], c) if row["kind"] == "open" else None
            s = R.score(row, c, g)
            scored.append({"text": c, "grade": g, **s})
        return {**{k: v for k, v in row.items() if k != "candidates"}, "candidates": scored}

    with ThreadPoolExecutor(a.concurrency) as pool, open(os.path.expanduser(a.out), "w", encoding="utf-8") as f:
        res = list(pool.map(work, rows))
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    means = {}
    for r in res:
        for c in r["candidates"]:
            for k, v in c["parts"].items():
                means.setdefault(k, []).append(v)
    print(json.dumps({"items": len(res), "mean_reward_parts": {k: round(sum(v) / len(v), 3) for k, v in means.items()}}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("items")
    i.add_argument("--agent", required=True)
    i.add_argument("--out-root", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--n-mcq", type=int, default=800)
    i.add_argument("--n-open", type=int, default=800)
    i.add_argument("--n-hinglish", type=int, default=300)
    i.add_argument("--seed", type=int, default=1)
    s = sub.add_parser("sample")
    s.add_argument("--items", required=True)
    s.add_argument("--base-url", required=True)
    s.add_argument("--model", default="agent")
    s.add_argument("--k", type=int, default=4)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--max-tokens", type=int, default=400)
    s.add_argument("--concurrency", type=int, default=32)
    s.add_argument("--out", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--candidates", required=True)
    j.add_argument("--base-url", required=True)
    j.add_argument("--model", default="Qwen/Qwen3-32B")
    j.add_argument("--concurrency", type=int, default=48)
    j.add_argument("--out", required=True)
    a = ap.parse_args()
    {"items": items, "sample": sample, "judge": judge}[a.cmd](a)


if __name__ == "__main__":
    main()
