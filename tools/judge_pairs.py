"""Double accuracy check of validated pairs by a local model (Qwen3-32B on Pragya), no human needed.

Each pair is judged twice, by two differently worded prompts. A pair is kept only if BOTH
passes say it is correct, supported by its passage, self-contained and useful.

    python tools/judge_pairs.py --agent nephrology --out-root ~/flash/datasets \
        --base-url http://127.0.0.1:30000/v1 --model Qwen/Qwen3-32B [--shard 0/4]

For every source folder <out-root>/<agent>/<doc>/ it reads pairs.jsonl (from the validate
stage) and passages.jsonl, and writes:
  judged_pairs.jsonl   the pairs both passes accepted  (the split stage then uses this file)
  judge_log.jsonl      every verdict, cached: re-running only judges new pairs
Then it swaps judged_pairs.jsonl in as pairs.jsonl (the original is kept as pairs_unjudged.jsonl).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

PASSES = {
    "a": ("You are a strict medical fact-checker. Judge one question-and-answer pair written from a "
          "source passage. Reply with JSON only: {\"correct\": true|false, \"supported\": true|false, "
          "\"standalone\": true|false, \"useful\": true|false, \"reason\": \"<short>\"}.\n"
          "correct = the answer is medically accurate. supported = the passage backs the answer's key facts "
          "(general medical knowledge that is clearly true also counts). standalone = the question makes sense "
          "without seeing the passage. useful = it teaches something a specialist should know."),
    "b": ("You are a senior specialist reviewing teaching material for junior doctors. Read the passage, "
          "then the question and answer. Would you approve this item for teaching, exactly as written? "
          "Reject it if anything is wrong, misleading, vague, unsupported, or if the question depends on "
          "the passage to make sense. Reply with JSON only: {\"approve\": true|false, \"reason\": \"<short>\"}."),
}


def ask(base_url: str, model: str, system: str, user: str) -> dict:
    r = requests.post(f"{base_url}/chat/completions", timeout=300, json={
        "model": model, "temperature": 0, "max_tokens": 200,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "chat_template_kwargs": {"enable_thinking": False}})
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}


def verdict(p: str, v: dict) -> bool:
    if p == "a":
        return all(v.get(k) is True for k in ("correct", "supported", "standalone", "useful"))
    return v.get("approve") is True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--only", nargs="*", help="only these source folders (doc ids)")
    a = ap.parse_args()

    i, n = (int(x) for x in a.shard.split("/"))
    root = Path(os.path.expanduser(a.out_root)) / a.agent
    docs = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith(("_", "combined"))
                  and ((d / "pairs.jsonl").exists() or (d / "pairs_unjudged.jsonl").exists()))
    if a.only:
        docs = [d for d in docs if d.name in set(a.only)]
    docs = [d for k, d in enumerate(docs) if k % n == i]
    total = {"pairs": 0, "kept": 0}
    lock = threading.Lock()
    work_items, per_doc = [], []
    for d in docs:
        raw, cur = d / "pairs_unjudged.jsonl", d / "pairs.jsonl"
        # a fresh validate run rewrites pairs.jsonl: then it is the input again, not the old copy
        src = raw if raw.exists() and (not cur.exists() or raw.stat().st_mtime >= cur.stat().st_mtime) else cur
        pairs = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
        passages = {}
        for l in open(d / "passages.jsonl", encoding="utf-8"):
            r = json.loads(l)
            passages[r["passage_id"]] = r["text"]
        log_path = d / "judge_log.jsonl"
        done = {}
        if log_path.exists():
            for l in open(log_path, encoding="utf-8"):
                r = json.loads(l)
                done[(r["pair_id"], r["pass"])] = r
        per_doc.append((d, src, pairs, done))
        for pr in pairs:
            for p in PASSES:
                if (pr["pair_id"], p) not in done or "error" in done[(pr["pair_id"], p)]:
                    work_items.append((pr, p, passages, done, log_path))
    print(f"{len(docs)} sources, {len(work_items)} checks to run", flush=True)

    def work(job):
        pair, p, passages, done, log_path = job
        q = pair.get("instruction") or pair.get("question", "")
        ans = pair.get("response") or pair.get("answer", "")
        user = f"PASSAGE:\n{passages.get(pair['passage_id'], '')}\n\nQUESTION:\n{q}\n\nANSWER:\n{ans}"
        rec = {"pair_id": pair["pair_id"], "pass": p}
        try:
            v = ask(a.base_url, a.model, PASSES[p], user)
            rec.update(v=v, ok=verdict(p, v))
        except Exception as e:
            rec.update(error=str(e)[:200], ok=False)
        with lock:
            done[(pair["pair_id"], p)] = rec
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(a.concurrency) as ex:
        for k, _ in enumerate(ex.map(work, work_items), 1):
            if k % 2000 == 0:
                print(f"checked {k}/{len(work_items)}", flush=True)

    errors = 0
    for d, src, pairs, done in per_doc:
        errors += sum(1 for pr in pairs for p in PASSES if "error" in done.get((pr["pair_id"], p), {}))
        kept = [pr for pr in pairs if all(done.get((pr["pair_id"], p), {}).get("ok") for p in PASSES)]
        if src.name == "pairs.jsonl":
            os.replace(src, d / "pairs_unjudged.jsonl")
        with open(d / "pairs.jsonl", "w", encoding="utf-8") as f:
            for pr in kept:
                f.write(json.dumps(pr, ensure_ascii=False) + "\n")
        os.utime(d / "pairs_unjudged.jsonl")             # mark the unjudged copy as the current input
        total["pairs"] += len(pairs)
        total["kept"] += len(kept)
    total["check_errors"] = errors                       # >0: re-run to retry just those
    print("JUDGE_DONE", json.dumps(total), flush=True)


if __name__ == "__main__":
    main()
