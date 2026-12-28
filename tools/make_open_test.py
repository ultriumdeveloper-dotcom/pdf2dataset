"""Build the open-answer test from held-out articles (never used in training), in three steps.

Who does what (independent models, each from a different family):
  write     the TEST WRITER (default gpt-oss-120b) writes questions + reference answers.
            It must not be the model that wrote the training pairs (Qwen), or the agent would be
            tested in the style it was trained on.
  check     EACH judge (default Baichuan-M2-32B, then OLMo-3.1-32B-Think) runs the same two-pass
            check as the training pairs (pdf2dataset/judge.py), in its own GPU job. A judge may not
            be the writer.
  finalize  only items that EVERY judge approved are kept. The test is written read-only, with a
            manifest (sha256, writer, judges, counts). No GPU.
            It also writes <out>_review.csv for a clinician: each question and reference answer next to
            the text it came from, with empty columns. The project plan wants a clinician to write
            or verify every reference answer; two models agreeing is not that.

    python tools/make_open_test.py write --agent cardiology --articles <dir of .txt> --work <dir> \\
        --writer gpt_oss_120b_local --base-url http://127.0.0.1:30100/v1 [--per-article 2]
    python tools/make_open_test.py check --work <dir> --judge baichuan_m2_32b_local --base-url ...
    python tools/make_open_test.py check --work <dir> --judge olmo3_1_32b_think_local --base-url ...
    python tools/make_open_test.py finalize --work <dir> --out open_test.jsonl \\
        --judges baichuan_m2_32b_local olmo3_1_32b_think_local

The domain, the question types and the system prompt come from the agent profile
(configs/agents/<agent>.yaml), so every agent gets questions about its own field.

For each article it takes up to --per-article text windows (skipping most of the abstract), and
asks for one question a specialist should answer from general knowledge (not about the article).
Writer replies and judge verdicts are cached in --work, so a job stopped by its time limit
continues where it was. Nothing fails silently: every window the writer could not answer, and
every item a judge could not judge, is counted in the summary; a missing verdict stops finalize.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pdf2dataset import facts  # noqa: E402
from pdf2dataset.common import _read_yaml, read_jsonl, sha256_text, write_jsonl  # noqa: E402
from pdf2dataset.judge import refuse_same_model, verdict, verdicts  # noqa: E402
from pdf2dataset.llm import LLMClient, LLMConfig, extract_json  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# Pair types that make good open questions (verdict/abstain items test a format, not knowledge).
SKIP_TYPES = {"verdict", "abstain"}
# A note in the folder (a README.txt) is not an article: the writer would make up a question "from" it.
MIN_ARTICLE_WORDS = 300
WRITER = ("WRITE TEST ITEMS\nYou write exam questions for {domain} trainees. From the text below, write ONE "
          "question of this type: TYPE {t} ({how}). The question must test established {domain} knowledge "
          "that a specialist would know without the text. It must stand alone: never mention the text, the "
          "study, the article, its authors, its patients or its statistics. Write a complete, accurate "
          "reference answer (60-200 words). Never give a treatment, drug dose or diagnosis addressed to a "
          "patient. Reply with JSON only: [{{\"type\": \"{t}\", \"question\": \"...\", \"answer\": \"...\"}}]."
          "\n\nTEXT:\n{text}")
BAN = re.compile(r"\b(the|this) (passage|text|study|article|paper|review|authors?|trial|cohort)\b", re.I)


def profile(name: str, base_url: str | None) -> LLMConfig:
    cfg = _read_yaml(ROOT / "configs" / "llm" / f"{name}.yaml")["llm"]
    if base_url:
        cfg["base_url"] = base_url
    return LLMConfig.from_dict(cfg)


def windows(text: str, n: int, size: int = 700) -> list[str]:
    words = text.split()
    start = min(len(words) // 6, 400)                      # skip most of the abstract
    body = words[start:] if len(words) - start > size else words
    if len(body) <= size:
        return [" ".join(body)]
    step = max(size, (len(body) - size) // max(1, n - 1))
    return [" ".join(body[i:i + size]) for i in range(0, len(body) - size + 1, step)][:n]


def write(a) -> None:
    agent = _read_yaml(ROOT / "configs" / "agents" / f"{a.agent}.yaml")
    domain = agent["generate"].get("domain", a.agent.replace("_", " "))
    types = {k: v for k, v in agent["generate"]["pair_types"].items() if k not in SKIP_TYPES}
    banned_q = [re.compile(p, re.I) for p in agent.get("validate", {}).get("banned_question_patterns", [])]
    system = agent["output"]["system_prompt"]
    llm = profile(a.writer, a.base_url)
    if a.train_writer and llm.model == profile(a.train_writer, None).model:
        raise SystemExit(f"the test writer {llm.model} also wrote the training pairs: choose another model")
    client = LLMClient(llm)

    work = Path(a.work).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(a.seed)
    jobs = []
    too_short = []
    for f in sorted(Path(a.articles).expanduser().glob("*.txt")):
        text = f.read_text(encoding="utf-8", errors="ignore")
        if len(text.split()) < MIN_ARTICLE_WORDS:
            too_short.append(f.name)
            continue
        for k, w in enumerate(windows(text, a.per_article)):
            jobs.append((f.stem, k, w, rnd.choice(sorted(types))))

    cache_path = work / "write_cache.jsonl"
    cache = {c["key"]: c for c in read_jsonl(cache_path)} if cache_path.exists() else {}

    def ask(job):
        art, k, text, t = job
        user = WRITER.format(domain=domain, t=t, how=types[t], text=text)
        key = sha256_text("\0".join((llm.model, user)))
        if key not in cache or not cache[key]["ok"]:
            entry = {"key": key, "id": f"{art}-{k}", "ok": False, "reply": "", "error": ""}
            for _ in range(2):                              # the client already retries network errors
                try:
                    entry["reply"] = client.chat("", user)
                    extract_json(entry["reply"])
                    entry["ok"] = True
                    break
                except Exception as e:
                    entry["error"] = str(e)[:200]
            with open(cache_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            cache[key] = entry
        return job, cache[key]

    with ThreadPoolExecutor(a.concurrency) as ex:
        done = list(ex.map(ask, jobs))

    items, failed, dropped = [], 0, 0
    for (art, k, text, t), entry in done:
        if not entry["ok"]:
            failed += 1
            continue
        got = extract_json(entry["reply"])
        got = got if isinstance(got, list) else [got]
        it = got[0] if got and isinstance(got[0], dict) else {}
        q, ans = str(it.get("question", "")).strip(), str(it.get("answer", "")).strip()
        if (len(q.split()) < 5 or len(ans.split()) < 20 or BAN.search(q) or any(b.search(q) for b in banned_q)
                or facts.check(q, ans)):
            dropped += 1
            continue
        items.append({"id": f"{art}-{k}", "article": art, "type": t, "instruction": q, "response": ans,
                      "system": system, "context": text, "writer": llm.model})
    write_jsonl(work / "candidates.jsonl", items)
    summary = {"articles": len({j[0] for j in jobs}), "skipped_too_short": too_short, "windows": len(jobs), "writer_failed": failed,
               "dropped_by_rules": dropped, "candidates": len(items), "writer": llm.model}
    (work / "write_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    if failed > 0.05 * max(1, len(jobs)):
        raise SystemExit(f"the writer failed on {failed} of {len(jobs)} windows: see write_cache.jsonl; "
                         "re-run write (answered windows are cached)")


def check(a) -> None:
    work = Path(a.work).expanduser()
    items = list(read_jsonl(work / "candidates.jsonl"))
    llm = profile(a.judge, a.base_url)
    refuse_same_model(llm.model, {it["writer"] for it in items}, "the test items")
    slug = a.judge
    vs = verdicts([{"pair_id": it["id"], "question": it["instruction"], "answer": it["response"],
                    "context": it["context"]} for it in items],
                  lambda it: it["context"], llm, work / f"check_cache_{slug}.jsonl", a.concurrency,
                  label=f"check by {slug}")
    approved = {i: all(verdict(p, v) for p, v in d.items()) for i, d in vs.items()}
    out = {"judge": llm.model, "profile": slug, "checked": len(approved), "approved": sum(approved.values()),
           "verdicts": {i: {"approved": ok, "passes": vs[i]} for i, ok in approved.items()}}
    (work / f"check_{slug}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "verdicts"}))


def finalize(a) -> None:
    work = Path(a.work).expanduser()
    items = list(read_jsonl(work / "candidates.jsonl"))
    checks = {}
    for j in a.judges:
        p = work / f"check_{j}.json"
        if not p.exists():
            raise SystemExit(f"no check by {j} yet ({p}): run the check step for every judge first")
        checks[j] = json.loads(p.read_text())
    missing = [(j, it["id"]) for j in a.judges for it in items if it["id"] not in checks[j]["verdicts"]]
    if missing:
        raise SystemExit(f"{len(missing)} items have no verdict (e.g. {missing[0]}): re-run that check")
    kept = [it for it in items if all(checks[j]["verdicts"][it["id"]]["approved"] for j in a.judges)]
    out = Path(a.out).expanduser()
    if out.exists():
        out.chmod(0o644)
    write_jsonl(out, [{k: v for k, v in it.items() if k != "context"} for it in kept])
    out.chmod(0o444)
    with open(out.with_name(out.stem + "_review.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)                              # opens in Excel; the last three columns are the clinician's
        w.writerow(["id", "type", "question", "reference_answer", "article", "source_text",
                    "correct_yes_no", "corrected_answer", "reviewer"])
        for it in kept:
            w.writerow([it["id"], it["type"], it["instruction"], it["response"], it["article"], it["context"], "", "", ""])
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    by_type = {}
    for it in kept:
        by_type[it["type"]] = by_type.get(it["type"], 0) + 1
    manifest = {"test": str(out), "sha256": sha, "items": len(kept), "candidates": len(items),
                "writer": items[0]["writer"] if items else "", "judges": {j: checks[j]["judge"] for j in a.judges},
                "approved_by_judge": {j: checks[j]["approved"] for j in a.judges}, "by_type": by_type,
                "write_summary": json.loads((work / "write_summary.json").read_text()),
                "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    man = out.with_name(out.stem + ".manifest.json")
    if man.exists():
        man.chmod(0o644)
    man.write_text(json.dumps(manifest, indent=2))
    man.chmod(0o444)
    print(json.dumps({k: v for k, v in manifest.items() if k != "write_summary"}))
    if len(kept) < 100:
        print(f"WARNING: only {len(kept)} items: differences of a few points will not be meaningful")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--agent", required=True); w.add_argument("--articles", required=True)
    w.add_argument("--work", required=True); w.add_argument("--writer", default="gpt_oss_120b_local")
    w.add_argument("--train-writer", default="qwen3_32b_local", help="refused as test writer")
    w.add_argument("--base-url"); w.add_argument("--per-article", type=int, default=2)
    w.add_argument("--seed", type=int, default=0); w.add_argument("--concurrency", type=int, default=32)
    c = sub.add_parser("check")
    c.add_argument("--work", required=True); c.add_argument("--judge", required=True)
    c.add_argument("--base-url"); c.add_argument("--concurrency", type=int, default=16)
    f = sub.add_parser("finalize")
    f.add_argument("--work", required=True); f.add_argument("--out", required=True)
    f.add_argument("--judges", nargs="+", required=True)
    a = ap.parse_args()
    {"write": write, "check": check, "finalize": finalize}[a.cmd](a)


if __name__ == "__main__":
    os.umask(0o077)                    # the work folder holds test material: private
    main()
