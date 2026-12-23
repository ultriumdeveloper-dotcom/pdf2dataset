"""Stage 4 - validate: raw_pairs.jsonl -> pairs.jsonl + rejected.jsonl.

Automatic checks, in this order. A pair is rejected at the first failed check, and the
reason is written to rejected.jsonl so a reviewer can see what was removed and why.

  schema      question and answer present; type is one of the configured pair types
  length      question and answer within the configured word limits
  grounded    every number in the answer appears in the source passage
              (the "zero unsourced values" rule: the model may not invent figures)
  fact        no mistake that a published table can prove, e.g. "eGFR 45 is stage 3b" (facts.py)
  overlap     enough of the answer's content words come from the passage
  copied      the answer must not copy a long run of words from the passage
              (Blueprint 10.4.3: teach the fact without reproducing the source's wording)
  banned      none of the configured banned phrases (e.g. dosing or prescribing language)
  duplicate   not an exact or near duplicate of an earlier question (word shingles)

With --judge-llm, a second model then checks the accuracy of what is left (judge.py).

These checks catch mechanical faults. They do not replace clinician review of a sample.
"""
from __future__ import annotations

import re

from . import facts
from .common import log, read_jsonl, write_jsonl

NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?")
WORD = re.compile(r"[a-z0-9]+")
STOP = set("""a an the of and or to in on for with by from as at is are was were be been it its this
that these those which who whom what when where why how not no can may might will would should
than then there their they them he she his her we you your our also into over under about most
more less very such other some any each both either neither""".split())


def _shingles(text: str, k: int = 5) -> set[tuple]:
    w = WORD.findall(text.lower())
    return {tuple(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def validate(raw_path: str, passages_path: str, out_path: str, rejected_path: str, cfg: dict) -> dict:
    v = cfg.get("validate", {})
    types = set(cfg["generate"]["pair_types"])
    q_min, q_max = v.get("question_words", [5, 250])
    a_min, a_max = v.get("answer_words", [5, 400])
    min_overlap = float(v.get("min_answer_overlap", 0.5))
    near_dup = float(v.get("near_duplicate_jaccard", 0.8))
    max_copy = int(v.get("max_copied_words", 12))
    banned = [re.compile(p, re.I) for p in v.get("banned_patterns", [])]
    # Questions about one paper's methods (its cohort, statistics, endpoints) teach no domain knowledge.
    banned_q = [re.compile(p, re.I) for p in v.get("banned_question_patterns", [])]
    passages = {p["passage_id"]: p for p in read_jsonl(passages_path)}

    kept, rejected, seen_exact, seen_sh = [], [], set(), []
    reasons: dict[str, int] = {}

    def reject(p, why):
        reasons[why] = reasons.get(why, 0) + 1
        rejected.append({**p, "rejected_because": why})

    for p in read_jsonl(raw_path):
        src = passages.get(p["passage_id"], {}).get("text", "")
        q, a = p["question"], p["answer"]
        if not q or not a or p["type"] not in types:
            reject(p, "schema"); continue
        if not (q_min <= len(q.split()) <= q_max and a_min <= len(a.split()) <= a_max):
            reject(p, "length"); continue
        # Values given in the question (a case's own lab results) are not invented by the answer.
        src_nums = {n.replace(",", "") for n in NUM.findall(src + " " + q)}
        if any(n.replace(",", "") not in src_nums for n in NUM.findall(a)):
            reject(p, "grounded"); continue
        # "verdict" pairs may quote a false claim on purpose, so the fact rules skip them.
        if p["type"] != "verdict" and facts.check(q, a):
            reject(p, "fact"); continue
        content = [w for w in WORD.findall(a.lower()) if w not in STOP and len(w) > 2]
        src_words = set(WORD.findall((src + " " + q).lower()))
        # An "I can't tell" answer names what is missing, so it cannot echo the passage.
        abstains = a.lstrip().lower().startswith("verdict: cannot_assess")
        if content and not abstains and sum(w in src_words for w in content) / len(content) < min_overlap:
            reject(p, "overlap"); continue
        if max_copy and _shingles(a, max_copy) & _shingles(src, max_copy) and len(a.split()) >= max_copy:
            reject(p, "copied"); continue
        if any(b.search(a) for b in banned):
            reject(p, "banned"); continue
        if any(b.search(q) for b in banned_q):
            reject(p, "study_method"); continue
        key = " ".join(WORD.findall(q.lower()))
        sh = _shingles(q)
        if key in seen_exact or any(len(sh & s) / max(1, len(sh | s)) >= near_dup for s in seen_sh[-2000:]):
            reject(p, "duplicate"); continue
        seen_exact.add(key)
        seen_sh.append(sh)
        kept.append(p)

    write_jsonl(out_path, kept)
    write_jsonl(rejected_path, rejected)
    summary = {"kept": len(kept), "rejected": len(rejected), "reasons": reasons}
    log.info("validate done: %s", summary)
    return summary
