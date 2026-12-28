"""One round of the preference / RL loop, collection half: the agent answers practice questions, the coach marks them.

  items  : pick practice questions. Only from training material, and every one is compared with every test
           again here, so the loop can't practise a test question:
             exam questions   from the mix the agent was fine-tuned on, or better from --exam, a file of exam
                              questions it has never seen (tools/build_mcq.py --skip <mix>)
             open questions   from the same mix, with their reference answers
             Hinglish         _hinglish/hinglish_pairs.jsonl
           Left out: exam questions with a broken key, and open questions about a text the agent can't see.
  sample : the current agent writes K different answers to each question (vLLM with the LoRA adapter)
  judge  : the coach is tested first (tools/coach.py), then every answer gets its rewards (tools/rewards.py)

    python tools/rl_collect.py items  --agent cardiology --mix <..>/_mcq/round1_mix_train.jsonl \\
        --tests <locked>/open_test.jsonl <locked>/combined/test.jsonl <benchmarks>/medmcqa/dev.json --out round/items.jsonl
    python tools/rl_collect.py sample --items round/items.jsonl --base-url http://127.0.0.1:30200/v1 \\
        --model agent --k 4 --out round/candidates.jsonl
    python tools/rl_collect.py judge  --candidates round/candidates.jsonl --coach gpt_oss_120b_local \\
        --base-url http://127.0.0.1:30100/v1 --out round/scored.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import rewards as R  # noqa: E402
import ulang as u  # noqa: E402
from pdf2dataset.common import _read_yaml  # noqa: E402
from pdf2dataset.overlap import load_test, remove_overlap_all  # noqa: E402
from pdf2dataset.spelling import repair  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OPTION = re.compile(r"^([A-D])\. (.*)$", re.M)
# Longest answers the agent was taught: 95% of the exam answers have at most 270 tokens. A shorter limit cuts good
# answers off, and the loop would then teach the agent to stop in mid-sentence.
MAX_TOKENS = {"mcq": 300, "open": 400}
# Questions about a text the agent never sees ("according to the study"). It can only answer them by making something up.
ABOUT_A_TEXT = re.compile(r"\b(according to|based on|in|from) (the|this) (\w+ )?(evidence|text|passage|study|literature|article|paper|"
                          r"review|trial|cohort|authors?)\b|\bevidence presented\b|\b(registry|vignette)\b", re.I)


def read(p) -> list[dict]:
    p = Path(p).expanduser()
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def write(p, rows) -> None:
    p = Path(p).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _plain(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


# How official explanations often open: "Ans. is 'c' i.e., Fibrinoid necrosis", "Answer- C. Amyloidosis", "(b) Tin (Ref: ...)"
LEAD = re.compile(r"\s*(?:ans(?:wer)?\b[\s.:\-]*(?:is\b)?[\s:\-]*(?:option\s+)?)?[(\['\"`\s]*([a-d])(?![a-z])[)\]'\"`\s.,:\-]*(?:i\.?\s?e\.?[,\s]*)?(.*)",
                  re.I | re.S)


SMALL = {"of", "the", "in", "and", "is", "a", "an", "to", "by", "with", "or", "on", "for", "are"}


def _found(words: list[str], said: list[str]) -> float:
    """Share of the words that the explanation opens with (a bullet glued to a word is fine: "necrosiso")."""
    return sum(any(x.startswith(w) for x in said) for w in words) / max(1, len(words))


def broken_key(question: str, response: str) -> str | None:
    """Why this exam question can't be trusted, or None. Two options are the same, or the official explanation opens
    with another option than the key: "Hypertrophy is: C. Decrease in cell number ... Ans. is 'c' i.e., Increase in cell size"."""
    m = re.match(r"Answer:\s*([A-D])", response)
    options = {k: _plain(v) for k, v in OPTION.findall(question)}
    if not m or len(options) < 4:
        return "no letter or fewer than 4 options"
    if len(set(options.values())) < len(options):
        return "two options are the same"
    lead = LEAD.match(R.explanation_of(response))
    if lead and not re.match(r"(all|none|both|any|a and|b and|a b|1|2|3|4)\b", options[m.group(1)]):      # "D. All": the text then lists A, B, C
        said, key = _plain(lead.group(2)[:200]).split(), options.pop(m.group(1)).split()
        for other in options.values():
            words = other.split()
            near = said[: max(len(words), len(key)) + 3]
            only_key = [w for w in key if w not in words and w not in SMALL]      # what sets the key apart from this option
            if len(other) > 3 and _found(words, near) >= 0.9 and only_key and _found(only_key, near) == 0:
                return "the explanation names another option"
    return None


def items(a) -> None:
    rng, why = random.Random(a.seed), Counter()
    mix = read(a.mix)
    if not mix:
        raise SystemExit(f"no training mix at {a.mix}: make it first (toolkit training.make_mix)")
    used = {_plain(r["instruction"]) for r in mix}
    exam = [r for r in read(a.exam) if _plain(r["instruction"]) not in used] if a.exam else [r for r in mix if r.get("type") == "mcq"]
    rng.shuffle(exam)
    out = []
    for r in exam:
        if len(out) >= a.n_mcq:
            break
        bad = broken_key(r["instruction"], r["response"])
        if bad:
            why[bad] += 1
            continue
        out.append({"kind": "mcq", "type": "mcq", "system": r.get("system", ""), "instruction": repair(r["instruction"]),
                    "response": repair(r["response"]), "gold": re.match(r"Answer:\s*([A-D])", r["response"]).group(1), "want_lang": "en"})
    profile = _read_yaml(ROOT / "configs" / "agents" / f"{a.agent}.yaml") if (ROOT / "configs" / "agents" / f"{a.agent}.yaml").exists() else {}
    banned = [re.compile(p, re.I) for p in (profile.get("validate") or {}).get("banned_question_patterns") or []]
    opens = [r for r in mix if r.get("type") != "mcq"]
    rng.shuffle(opens)
    n = 0
    for r in opens:
        if n >= a.n_open:
            break
        if ABOUT_A_TEXT.search(r["instruction"]) or any(p.search(r["instruction"]) for p in banned):
            why["about a text the agent can't see"] += 1
            continue
        out.append({"kind": "open", "type": r.get("type", "?"), "system": r.get("system", ""), "instruction": r["instruction"],
                    "response": r["response"], "want_lang": "en"})
        n += 1
    hing = read(Path(a.hinglish)) if a.hinglish else []
    rng.shuffle(hing)
    out += [{"kind": "open", "type": "hinglish", "system": r.get("system", ""), "instruction": r["instruction"],
             "response": r["response"], "want_lang": u.HINGLISH} for r in hing[: a.n_hinglish]]
    tests = {Path(t).parent.name + "/" + Path(t).name: load_test(str(Path(t).expanduser())) for t in a.tests}
    if not any(k.endswith("open_test.jsonl") for k in tests):
        raise SystemExit("--tests must include the agent's open_test.jsonl: practice questions are compared with every test")
    settings = _read_yaml(ROOT / "configs" / "defaults.yaml")["split"]["overlap"]
    out, _, overlap = remove_overlap_all(out, tests, settings)
    rng.shuffle(out)
    for i, it in enumerate(out):
        it["id"] = i
    watch, out = out[: a.watch], out[a.watch:]
    if a.watch:
        if not a.out_watch or len(out) < 2 * a.watch:
            raise SystemExit(f"{a.watch} watch questions need --out-watch and at least {3 * a.watch} questions in all")
        write(a.out_watch, watch)
    write(a.out, out)
    print(json.dumps({"items": len(out), "watch": len(watch), "mcq": sum(i["kind"] == "mcq" for i in out),
                      "mcq_new_to_the_agent": bool(a.exam),
                      "open": sum(i["kind"] == "open" and i["want_lang"] == "en" for i in out),
                      "hinglish": sum(i["want_lang"] == u.HINGLISH for i in out), "left_out": dict(why),
                      "removed_as_test_overlap": overlap["removed_by_test"]}))


def prompt_of(it: dict) -> str:
    return f"[INST] {it['system']}\n\n{it['instruction']} [/INST]"


def sample(a) -> None:
    import requests
    its = read(a.items)

    def work(it):
        body = {"model": a.model, "prompt": prompt_of(it), "n": a.k, "temperature": a.temperature, "top_p": 0.95,
                "max_tokens": MAX_TOKENS[it["kind"]], "stop": ["[INST]", "</s>"], "repetition_penalty": 1.05, "seed": it["id"]}
        for wait in (2, 10, 30):
            try:
                r = requests.post(f"{a.base_url}/completions", timeout=600, json=body)
                r.raise_for_status()
                return {**it, "candidates": [{"text": c["text"].strip(), "cut": c.get("finish_reason") == "length"}
                                             for c in r.json()["choices"]]}
            except requests.RequestException as e:
                print(f"question {it['id']}: {e}", file=sys.stderr)
                time.sleep(wait)
        return None                                                   # one failed question doesn't end the round

    with ThreadPoolExecutor(a.concurrency) as pool:
        res = [r for r in pool.map(work, its) if r]
    if len(res) < 0.95 * len(its):
        raise SystemExit(f"only {len(res)} of {len(its)} questions were answered: look at the server log")
    write(a.out, res)
    cut = [c["cut"] for r in res for c in r["candidates"]]
    print(json.dumps({"questions": len(its), "answered": len(res), "k": a.k, "answers_cut_off": sum(cut), "answers": len(cut), "out": a.out}))


def judge(a) -> None:
    from coach import Coach
    if a.coach in a.not_coach:
        raise SystemExit(f"REFUSED: {a.coach} writes the training answers or marks the final test, so it may not be the coach")
    rows = read(a.candidates)
    out = Path(a.out).expanduser()
    coach = Coach(a.coach, a.base_url, out.with_name("coach_cache.jsonl"), a.concurrency)
    probe = coach.probe(rows, n=a.probe)
    print("coach test:", json.dumps(probe), flush=True)
    out.with_name("coach_test.json").write_text(json.dumps(probe | {"coach": coach.llm.model}, indent=1))
    if probe["coach_ok"] is False and not a.force:
        raise SystemExit("STOPPED: this coach can't tell right explanations from wrong ones well enough (limits: coach.PROBE_LIMITS)")
    flat = [(r, c["text"], c["cut"]) for r in rows for c in r["candidates"]]
    scored = iter(coach.score_all(flat))
    res = [{**{k: v for k, v in r.items() if k != "candidates"},
            "candidates": [{"text": c["text"], "cut": c["cut"], **next(scored)} for c in r["candidates"]]} for r in rows]
    write(out, res)
    every = [(r["kind"], c) for r in res for c in r["candidates"]]
    kinds = {}
    for k in sorted({k for k, _ in every}):
        cs = [c for kk, c in every if kk == k]
        t = [c["total"] for c in cs if c["total"] is not None]
        kinds[k] = {"answers": len(cs), "not_marked": len(cs) - len(t), "mean_reward": round(sum(t) / max(1, len(t)), 3),
                    "points": {p: round(sum(c["parts"].get(p, 0) for c in cs) / len(cs), 3) for p in sorted({p for c in cs for p in c["parts"]})}}
    print(json.dumps({"questions": len(res), **kinds}))
    lost = sum(c["total"] is None for _, c in every)
    if lost > 0.05 * len(every):
        raise SystemExit(f"FAILED: the coach left {lost} of {len(every)} answers unmarked")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("items")
    i.add_argument("--agent", required=True)
    i.add_argument("--mix", required=True, help="the training file made by the toolkit (<name>_train.jsonl)")
    i.add_argument("--exam", help="exam questions the agent has not been fine-tuned on (build_mcq.py --skip <mix>)")
    i.add_argument("--hinglish", help="hinglish_pairs.jsonl")
    i.add_argument("--tests", nargs="+", required=True, help="every test this agent is scored on")
    i.add_argument("--out", required=True)
    i.add_argument("--n-mcq", type=int, default=800)
    i.add_argument("--n-open", type=int, default=800)
    i.add_argument("--n-hinglish", type=int, default=300)
    i.add_argument("--seed", type=int, default=1, help="another seed per round, so a second round gets other questions")
    i.add_argument("--watch", type=int, default=0, help="set this many questions aside to watch GRPO training (never trained on)")
    i.add_argument("--out-watch")
    s = sub.add_parser("sample")
    s.add_argument("--items", required=True)
    s.add_argument("--base-url", required=True)
    s.add_argument("--model", default="agent")
    s.add_argument("--k", type=int, default=4)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--concurrency", type=int, default=32)
    s.add_argument("--out", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--candidates", required=True)
    j.add_argument("--base-url", required=True)
    j.add_argument("--coach", default="gpt_oss_120b_local", help="profile in configs/llm/")
    j.add_argument("--not-coach", nargs="*", default=["qwen3_32b_local", "baichuan_m2_32b_local", "olmo3_1_32b_think_local"],
                   help="the writer of the training answers and the judges of the final test")
    j.add_argument("--probe", type=int, default=40, help="explanations used to test the coach first")
    j.add_argument("--force", action="store_true", help="go on even if the coach fails its test")
    j.add_argument("--concurrency", type=int, default=32)
    j.add_argument("--out", required=True)
    a = ap.parse_args()
    {"items": items, "sample": sample, "judge": judge}[a.cmd](a)


if __name__ == "__main__":
    main()
