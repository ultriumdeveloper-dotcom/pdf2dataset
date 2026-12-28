"""Stage 5 - split: pairs.jsonl -> train.jsonl + test.jsonl + manifest.json.

The split is by PASSAGE, not by pair: all pairs from one passage go to the same side,
so the test set never asks about text the model was trained on. Training pairs that ask the
same thing as a test pair are then removed (see overlap.py). The split is
stratified by section, so every part of the book is represented in the test set.
The seed is fixed, so the same input always gives the same split.

An article gives only about 3 passages, and 5% of 3 rounds to zero. So a source that is too small to
share goes WHOLE to one side: about 5% of the articles become test articles. Without this rule an agent
that has no books gets an EMPTY in-domain test.

Each output record is ready for training:
    {"system", "instruction", "response", "type", ...provenance..., "licence"}

manifest.json records the input PDF hash, every stage's counts, the config used and the
sha256 of train.jsonl and test.jsonl, for the training register.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .common import log, read_jsonl, sha256_file, sha256_text, write_jsonl
from .overlap import remove_overlap


def small_source_test_ids(passage_ids: list[str], doc_id: str, seed: int, frac: float) -> set[str]:
    """Test passages of a source whose sections were all too short to give any.

    Under 10 passages (an article): all or none, decided by a hash of the document's id, so about
    `frac` of the articles are test articles and an article never changes side on a re-run.
    10 or more: `frac` of the passages, at least one."""
    ids = sorted(set(passage_ids))
    if len(ids) < 10:
        lucky = int(sha256_text(f"{seed}:{doc_id}")[:8], 16) / 0xFFFFFFFF < frac
        return set(ids) if lucky else set()
    return set(random.Random(seed).sample(ids, max(1, round(len(ids) * frac))))


def split(pairs_path: str, train_path: str, test_path: str, manifest_path: str,
          cfg: dict, stage_summaries: dict) -> dict:
    s = cfg.get("split", {})
    frac = float(s.get("test_fraction", 0.05))
    seed = int(s.get("seed", 20261210))
    rng = random.Random(seed)
    system = cfg.get("output", {}).get("system_prompt", "")
    licence = cfg.get("source", {}).get("licence", "UNSET - fill source.licence in the config")

    by_section = defaultdict(lambda: defaultdict(list))
    for p in read_jsonl(pairs_path):
        by_section[p.get("section", "")][p["passage_id"]].append(p)

    train, test = [], []
    for sec in sorted(by_section):
        ids = sorted(by_section[sec])
        rng.shuffle(ids)
        k = round(len(ids) * frac)
        if k == 0 and len(ids) >= 10:
            k = 1
        for i, pid in enumerate(ids):
            for p in by_section[sec][pid]:
                rec = {"system": system, "instruction": p["question"], "response": p["answer"],
                       "type": p["type"], "pair_id": p["pair_id"], "passage_id": pid,
                       "doc_id": p["doc_id"], "source_pdf": p["source_pdf"], "pages": p["pages"],
                       "section": sec, "licence": licence, "rights": cfg.get("source", {}).get("rights", ""),
                       "generator": p["generator"], "judge": p.get("judge")}
                (test if i < k else train).append(rec)

    if train and not test and frac > 0:                      # every section was too small to share
        pick = small_source_test_ids([r["passage_id"] for r in train], str(cfg.get("doc_id", "")), seed, frac)
        test = [r for r in train if r["passage_id"] in pick]
        train = [r for r in train if r["passage_id"] not in pick]

    train, removed = remove_overlap(train, test, s.get("overlap"))
    # The report quotes test questions, so it is kept beside the locked test.
    write_jsonl(Path(test_path).with_name("removed_from_train.jsonl"), removed)
    write_jsonl(train_path, train)
    write_jsonl(test_path, test)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": cfg.get("source", {}),
        "stages": stage_summaries,
        "train": {"path": str(train_path), "pairs": len(train), "sha256": sha256_file(train_path)},
        "test": {"path": str(test_path), "pairs": len(test), "sha256": sha256_file(test_path)},
        "removed_from_train_as_test_overlap": len(removed),
        "config": {k: {x: y for x, y in v.items() if x != "api_key"} if k in ("llm", "judge_llm") else v
                   for k, v in cfg.items()},
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    summary = {"train": len(train), "test": len(test), "removed_from_train": len(removed)}
    log.info("split done: %s", summary)
    return summary
