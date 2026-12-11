"""Stage 3 - generate: passages.jsonl -> raw_pairs.jsonl.

For every passage the LLM is asked for a few question-and-answer pairs that use ONLY
facts in that passage. Pair types and their instructions come from the config, and the
prompt wording from ``prompts/generate.txt``, so a new agent or a new domain needs no
code change.

Resumable: replies are cached in ``<out>.cache.jsonl`` keyed by passage id + prompt hash.
Re-running skips passages already done, so a job killed by a queue time limit loses
nothing. Changing the prompt or model invalidates only the affected cache entries.

Output record (one per pair):
    {"pair_id", "type", "question", "answer", "passage_id", "doc_id", "source_pdf",
     "pages", "section", "generator": {model, base_url, prompt_sha256, temperature}}
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .common import log, read_jsonl, sha256_text, write_jsonl
from .llm import LLMClient, LLMConfig, extract_json


def _prompt_parts(cfg: dict) -> tuple[str, str]:
    g = cfg["generate"]
    tpl = Path(g.get("prompt_file", Path(__file__).parent.parent / "prompts" / "generate.txt")).read_text(encoding="utf-8")
    system, _, user = tpl.partition("\n---USER---\n")
    return system.replace("{domain}", g.get("domain", "medicine")), user


def generate(passages_path: str, out_path: str, cfg: dict) -> dict:
    g = cfg["generate"]
    llm_cfg = LLMConfig.from_dict(cfg["llm"])
    client = LLMClient(llm_cfg)
    system, user_tpl = _prompt_parts(cfg)
    types = g["pair_types"]                         # {name: instruction}
    type_block = "\n".join(f"- {k}: {v}" for k, v in types.items())
    rules = "\n".join(f"- {r}" for r in g.get("extra_rules", []))
    prompt_hash = sha256_text(system + user_tpl + type_block + rules + llm_cfg.model)[:16]

    cache_path = Path(str(out_path) + ".cache.jsonl")
    cache = {}
    if cache_path.exists():
        cache = {c["key"]: c for c in read_jsonl(cache_path)}
    lock = threading.Lock()
    passages = list(read_jsonl(passages_path))
    if g.get("max_passages"):
        passages = passages[: int(g["max_passages"])]

    def work(p: dict):
        key = f"{p['passage_id']}:{prompt_hash}"
        if key in cache and cache[key]["ok"]:
            return cache[key]                         # failed replies are tried again on a re-run
        if g.get("cache_only"):                       # build pairs from what is written so far; no model calls
            return None
        user = (user_tpl.replace("{passage}", p["text"])
                .replace("{section}", p.get("section", ""))
                .replace("{pair_types}", type_block)
                .replace("{n_pairs}", str(g.get("pairs_per_passage", len(types))))
                .replace("{extra_rules}", rules))
        entry = {"key": key, "passage_id": p["passage_id"], "ok": False, "reply": "", "error": ""}
        try:
            entry["reply"] = client.chat(system, user)
            extract_json(entry["reply"])              # parse check only; parsed again below
            entry["ok"] = True
        except Exception as e:
            entry["error"] = str(e)[:300]
        with lock:
            with open(cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            cache[key] = entry
        return entry

    done = 0
    with ThreadPoolExecutor(max_workers=int(g.get("concurrency", 4))) as ex:
        futs = [ex.submit(work, p) for p in passages]
        for _ in as_completed(futs):
            done += 1
            if done % 25 == 0 or done == len(passages):
                log.info("generated %d/%d passages", done, len(passages))

    gen_meta = {"model": llm_cfg.model, "base_url": llm_cfg.base_url, "provider": llm_cfg.provider,
                "prompt_sha256": prompt_hash, "temperature": llm_cfg.temperature}
    failed = 0

    def rows():
        nonlocal failed
        for p in passages:
            entry = cache.get(f"{p['passage_id']}:{prompt_hash}")
            if not entry or not entry["ok"]:
                failed += 1
                continue
            items = extract_json(entry["reply"])
            items = items if isinstance(items, list) else items.get("pairs", [])
            for i, it in enumerate(items):
                if not isinstance(it, dict):
                    continue
                yield {"pair_id": f"{p['passage_id']}-{i}", "type": it.get("type", ""),
                       "question": str(it.get("question", "")).strip(),
                       "answer": str(it.get("answer", "")).strip(),
                       "passage_id": p["passage_id"], "doc_id": p["doc_id"],
                       "source_pdf": p["source_pdf"], "pages": p["pages"],
                       "section": p.get("section", ""), "generator": gen_meta}

    n = write_jsonl(out_path, rows())
    summary = {"passages": len(passages), "failed_passages": failed, "raw_pairs": n}
    log.info("generate done: %s", summary)
    return summary
