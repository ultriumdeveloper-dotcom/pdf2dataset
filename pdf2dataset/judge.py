"""Second half of stage 4 - judge: a model checks the pairs that passed the rule checks.

Runs when a judge is chosen with ``--judge-llm <profile in configs/llm/>``. The judge must be a
different model from the one that wrote the pairs, because a model tends to approve its own
mistakes. A judge that is the same model as a writer is refused, not just warned about.
Default roles (see the README): Qwen3-32B writes, Baichuan-M2-32B judges.

Each pair is judged twice, by two differently worded prompts, and kept only if BOTH passes
accept it. Verdicts are cached in ``judge_cache.jsonl``, keyed by judge model + prompt + pair
text, so a stopped job continues where it was, and changing the judge or the pair re-judges it.

A reply that cannot be read (cut off, no JSON) is asked again, up to ASK_ATTEMPTS times; it is
never counted as a "no". pairs.jsonl is written only when every verdict is in: an unfinished
run raises an error instead of passing on a half-judged file.

The same two-pass check is used for the open-answer test items (tools/make_open_test.py):
``verdicts()`` takes any items with question / answer / context.
"""
from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from .common import log, read_jsonl, sha256_text, write_jsonl
from .llm import LLMClient, LLMConfig, final_text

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
ASK_ATTEMPTS = 3                  # an unreadable reply is asked again this many times in all


class NotChecked(SystemExit):
    """Some pairs have no verdict from the judge yet, so they may not be used."""


def verdict(p: str, v: dict) -> bool:
    return all(v.get(k) is True for k in KEYS[p])


def parse_verdict(p: str, reply: str) -> dict:
    """Read the JSON verdict, ignoring any <think>...</think> reasoning before it.
    Raises ValueError if it is missing or incomplete, so it is retried, not counted as a 'no'."""
    m = re.search(r"\{.*\}", final_text(reply), re.S)
    v = json.loads(m.group(0)) if m else {}
    if not all(isinstance(v.get(k), bool) for k in KEYS[p]):
        raise ValueError(f"no complete verdict in the reply: {reply[-120:]!r}")
    return v


def refuse_same_model(judge_model: str, writers: set[str], what: str = "these pairs") -> None:
    """A model may not check its own writing."""
    if judge_model in writers:
        raise SystemExit(f"judge {judge_model} also wrote {what}; choose a judge from another model family")


def verdicts(items: list[dict], context: Callable[[dict], str], llm_cfg: LLMConfig, cache_path: Path,
             concurrency: int = 8, label: str = "judge", cache_only: bool = False) -> dict[str, dict]:
    """Two-pass verdicts for items {"pair_id", "question", "answer"}; context(item) gives the source text.

    Returns {pair_id: {"a": verdict, "b": verdict}}. Raises NotChecked if any verdict is still
    missing after the retries (the finished ones stay cached for the next run).
    cache_only: use saved verdicts and ask nothing (the re-check on the login node, where no judge runs)."""
    client = LLMClient(llm_cfg)
    cache_path = Path(cache_path)
    cache = {c["key"]: c["v"] for c in read_jsonl(cache_path)} if cache_path.exists() else {}
    lock, errors_in_a_row, last_error = threading.Lock(), 0, ""

    def request(item: dict, p: str) -> tuple[str, str]:
        user = f"PASSAGE:\n{context(item)}\n\nQUESTION:\n{item['question']}\n\nANSWER:\n{item['answer']}"
        settings = json.dumps([llm_cfg.model, llm_cfg.temperature, llm_cfg.extra_body], sort_keys=True)
        return sha256_text("\0".join((settings, PASSES[p], user))), user

    def work(job):
        nonlocal errors_in_a_row, last_error
        item, p = job
        key, user = request(item, p)
        for _ in range(ASK_ATTEMPTS):
            if key in cache or errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
                return
            try:
                v = parse_verdict(p, client.chat(PASSES[p], user))
            except Exception as e:
                with lock:
                    errors_in_a_row, last_error = errors_in_a_row + 1, str(e)[:200]
                continue
            with lock:
                errors_in_a_row = 0
                cache[key] = v
                with open(cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "pair_id": item["pair_id"], "pass": p,
                                        "model": llm_cfg.model, "v": v}, ensure_ascii=False) + "\n")
            return

    jobs = [(item, p) for item in items for p in PASSES]
    if not cache_only:
        with ThreadPoolExecutor(concurrency) as ex:
            list(ex.map(work, jobs))

    missing = sum(request(item, p)[0] not in cache for item, p in jobs)
    if missing:
        why = f" (last error: {last_error})" if last_error else ""
        raise NotChecked(f"{label}: {missing} of {len(jobs)} checks have no verdict{why}. "
                         "Finished verdicts are cached; run again to do the rest. Nothing was written.")
    return {item["pair_id"]: {p: cache[request(item, p)[0]] for p in PASSES} for item in items}


def judge(in_path, passages_path, out_path, rejected_path, cfg: dict) -> dict:
    llm_cfg = LLMConfig.from_dict(cfg["judge_llm"])
    pairs = list(read_jsonl(in_path))
    passages = {p["passage_id"]: p["text"] for p in read_jsonl(passages_path)}
    refuse_same_model(llm_cfg.model, {p["generator"]["model"] for p in pairs})

    vs_all = verdicts(pairs, lambda pair: passages[pair["passage_id"]], llm_cfg,
                      Path(out_path).with_name("judge_cache.jsonl"),
                      int(cfg.get("validate", {}).get("judge_concurrency", 8)),
                      cache_only=bool(cfg.get("generate", {}).get("cache_only")))
    kept, rejected = [], []
    for pair in pairs:
        vs = vs_all[pair["pair_id"]]
        if all(verdict(p, v) for p, v in vs.items()):
            kept.append({**pair, "judge": {"model": llm_cfg.model}})
        else:
            rejected.append({**pair, "rejected_because": "judge", "judge": {"model": llm_cfg.model, "verdicts": vs}})
    write_jsonl(rejected_path, list(read_jsonl(rejected_path)) + rejected)
    write_jsonl(out_path, kept)
    summary = {"judge_model": llm_cfg.model, "judged": len(pairs), "kept": len(kept), "rejected": len(rejected)}
    log.info("judge done: %s", summary)
    return summary
