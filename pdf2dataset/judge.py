"""Second half of stage 4 - judge: a model checks the pairs that passed the rule checks.

Runs when a judge is chosen with ``--judge-llm <profile in configs/llm/>``. Use a different
model from the one that wrote the pairs: a model tends to approve its own mistakes.

Each pair is judged twice, by two differently worded prompts, and kept only if BOTH passes
accept it. Verdicts are cached in ``judge_cache.jsonl``, keyed by judge model + prompt + pair
text, so a stopped job continues where it was, and changing the judge or the pair re-judges it.

pairs.jsonl is written only when every verdict is in: an unfinished run raises an error
instead of passing on a half-judged file.
"""
from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import log, read_jsonl, sha256_text, write_jsonl
from .llm import LLMClient, LLMConfig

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
KEYS = {"a": ("correct", "supported", "standalone", "useful"), "b": ("approve",)}
MAX_ERRORS_IN_A_ROW = 20          # the judge server is down: stop asking


def verdict(p: str, v: dict) -> bool:
    return all(v.get(k) is True for k in KEYS[p])


def parse_verdict(p: str, reply: str) -> dict:
    """Read the JSON verdict, ignoring any <think>...</think> reasoning before it.
    Raises ValueError if it is missing or incomplete, so it is retried, not counted as a 'no'."""
    m = re.search(r"\{.*\}", reply.rsplit("</think>", 1)[-1], re.S)
    v = json.loads(m.group(0)) if m else {}
    if not all(isinstance(v.get(k), bool) for k in KEYS[p]):
        raise ValueError(f"no complete verdict in the reply: {reply[-120:]!r}")
    return v


def judge(in_path, passages_path, out_path, rejected_path, cfg: dict) -> dict:
    llm_cfg = LLMConfig.from_dict(cfg["judge_llm"])
    client = LLMClient(llm_cfg)
    pairs = list(read_jsonl(in_path))
    passages = {p["passage_id"]: p["text"] for p in read_jsonl(passages_path)}
    writers = {p["generator"]["model"] for p in pairs}
    if llm_cfg.model in writers:
        log.warning("judge: %s also wrote these pairs; a different judge is more reliable", llm_cfg.model)

    cache_path = Path(out_path).with_name("judge_cache.jsonl")
    cache = {c["key"]: c["v"] for c in read_jsonl(cache_path)} if cache_path.exists() else {}
    lock, errors_in_a_row, last_error = threading.Lock(), 0, ""

    def request(pair: dict, p: str) -> tuple[str, str]:
        user = (f"PASSAGE:\n{passages[pair['passage_id']]}\n\nQUESTION:\n{pair['question']}"
                f"\n\nANSWER:\n{pair['answer']}")
        settings = json.dumps([llm_cfg.model, llm_cfg.temperature, llm_cfg.extra_body], sort_keys=True)
        return sha256_text("\0".join((settings, PASSES[p], user))), user

    def work(job):
        nonlocal errors_in_a_row, last_error
        pair, p = job
        key, user = request(pair, p)
        if key in cache or errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
            return
        try:
            v = parse_verdict(p, client.chat(PASSES[p], user))
        except Exception as e:
            with lock:
                errors_in_a_row, last_error = errors_in_a_row + 1, str(e)[:200]
            return
        with lock:
            errors_in_a_row = 0
            cache[key] = v
            with open(cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "pair_id": pair["pair_id"], "pass": p,
                                    "model": llm_cfg.model, "v": v}, ensure_ascii=False) + "\n")

    jobs = [(pair, p) for pair in pairs for p in PASSES]
    with ThreadPoolExecutor(int(cfg.get("validate", {}).get("judge_concurrency", 8))) as ex:
        list(ex.map(work, jobs))

    missing = sum(request(pair, p)[0] not in cache for pair, p in jobs)
    if missing:
        raise SystemExit(f"judge: {missing} of {len(jobs)} checks have no verdict (last error: {last_error}). "
                         "Finished verdicts are cached; run validate again to do the rest. pairs.jsonl not written.")

    kept, rejected = [], []
    for pair in pairs:
        vs = {p: cache[request(pair, p)[0]] for p in PASSES}
        if all(verdict(p, v) for p, v in vs.items()):
            kept.append({**pair, "judge": {"model": llm_cfg.model}})
        else:
            rejected.append({**pair, "rejected_because": "judge", "judge": {"model": llm_cfg.model, "verdicts": vs}})
    write_jsonl(rejected_path, list(read_jsonl(rejected_path)) + rejected)
    write_jsonl(out_path, kept)
    summary = {"judge_model": llm_cfg.model, "judged": len(pairs), "kept": len(kept), "rejected": len(rejected)}
    log.info("judge done: %s", summary)
    return summary
