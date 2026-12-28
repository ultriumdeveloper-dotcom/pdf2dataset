"""Keep training questions away from every test: find training rows that ask the same thing.

Splitting by passage is not enough. Two passages (or two articles, or a question bank and its
own dev set) can cover the same fact, so the same question can land on both sides and the
trained agent would score too high.

A training row is removed if, compared with ANY test item,
  - the question is the same after dropping case and punctuation (exact), or
  - the questions are similar (question_similarity), or
  - the answers are similar (answer_similarity): the same fact asked in other words. Only
    answers of at least min_answer_words content words are compared, because short answers
    ("Hyperkalemia", "Answer: B") match by chance, or
  - optional: the questions mean the same (semantic_similarity), by an embedding model.
Similarity is the TF-IDF cosine of the words: 0 = nothing shared, 1 = same words. Rare words
(hyperkalemia) count more than common ones (patient). The word check compares words, not
meaning, so a paraphrase with few shared words can still get through: turn on the semantic
check (an embedding model on disk, e.g. Snowflake/snowflake-arctic-embed-l-v2.0, Apache 2.0)
to catch those too.

Every record layout the pipeline uses is understood (see texts()):
  training / test pairs   instruction + response (or question + answer)
  MCQ training rows       instruction already holds the options; response "Answer: B. ..."
  MedMCQA files           question + opa..opd; the answer is option cop
  MedQA / PubMedQA files  question + options list; the answer is the gold letter's option

The TRAINING copy is removed, never the test one, so the tests stay the same size.

Check a training file against several tests at once (each test is reported by its name):
    python -m pdf2dataset.overlap --train mix.jsonl \\
        --test open=open_test.jsonl pairs=combined/test.jsonl medmcqa=dev.json \\
        --out mix_clean.jsonl --report removed.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict

from .common import read_jsonl, write_jsonl
from .spelling import repair
from .validate import STOP, WORD

DEFAULTS = {"question_similarity": 0.7, "answer_similarity": 0.8, "min_answer_words": 5,
            "semantic_model": "", "semantic_similarity": 0.9}
LETTERS = "ABCDE"


def texts(r: dict) -> tuple[str, str]:
    """(question text, answer text) of any record layout the pipeline uses, for comparing. The words that lost
    their "rt" are put back on both sides, so a repaired training question still matches a test question that isn't."""
    q, a = _texts(r)
    return repair(q), repair(a)


def _texts(r: dict) -> tuple[str, str]:
    if "opa" in r:                                                     # MedMCQA
        opts = [r.get(k, "") for k in ("opa", "opb", "opc", "opd")]
        q = f"{r['question']}\n" + "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, opts))
        # dev.json (GitHub release) numbers the answer 1-4; only the answer TEXT is read from it
        k = int(r["cop"]) - 1 if r.get("cop") is not None else -1
        return q, (f"{opts[k]} {r.get('exp') or ''}" if 0 <= k < 4 else str(r.get("exp") or ""))
    if isinstance(r.get("options"), (list, dict)):                    # MedQA / PubMedQA (generic layout)
        opts = r["options"] if isinstance(r["options"], list) else list(r["options"].values())
        q = f"{r['question']}\n" + "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, opts))
        g = str(r.get("gold", ""))
        a = opts[LETTERS.index(g)] if g in LETTERS[:len(opts)] else ""
        return q, str(a)
    q = r.get("instruction") or r.get("question") or ""
    a = r.get("response") or r.get("answer") or ""
    return str(q), str(a)


def _words(text: str) -> list[str]:
    # British and American spellings fold together: haemoglobin = hemoglobin, oedema = edema,
    # hyperkalaemia = hyperkalemia (applied to both sides, so other words are unaffected)
    return [w.replace("ae", "e").replace("oe", "e") for w in WORD.findall(text.lower())]


def _terms(text: str) -> Counter:
    # light plural folding, so "kidneys" matches "kidney" ("diagnosis" and "loss" stay as they are)
    return Counter(re.sub(r"(?<=[a-z]{3}[^siu])s$", "", w) for w in _words(text) if w not in STOP)


def _best_matches(train: list[str], test: list[str], threshold: float,
                  usable=lambda i, j: True) -> dict[int, tuple[int, float]]:
    """{train index: (most similar test index, cosine)} for every cosine >= threshold."""
    tr, te = [_terms(t) for t in train], [_terms(t) for t in test]
    df = Counter(w for t in tr + te for w in t)
    n = len(tr) + len(te)

    def unit(t: Counter) -> dict[str, float]:
        v = {w: (1 + math.log(c)) * math.log(1 + n / df[w]) for w, c in t.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    te_vec, index = [unit(t) for t in te], defaultdict(list)
    for j, v in enumerate(te_vec):
        for w in v:
            index[w].append(j)
    out = {}
    for i, t in enumerate(tr):
        if not t:
            continue
        v = unit(t)
        # Words are tried rarest first. Once the words left are too light to reach the threshold
        # by themselves, a test item not seen yet cannot match, so the long lists are skipped.
        cand, left = set(), 1.0
        for w in sorted(v, key=lambda w: df[w]):
            if left < threshold ** 2 - 1e-9:
                break
            cand.update(index.get(w, ()))
            left -= v[w] ** 2
        best = max(((sum(x * te_vec[j].get(w, 0.0) for w, x in v.items()), -j) for j in cand if usable(i, j)),
                   default=(0, 0))
        if best[0] >= threshold:
            out[i] = (-best[1], round(best[0], 3))
    return out


def _semantic_matches(train: list[str], test: list[str], model_dir: str, threshold: float,
                      batch: int = 64) -> dict[int, tuple[int, float]]:
    """Cosine of mean-pooled embeddings from a local model folder (GPU if there is one)."""
    import os

    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    path = os.path.expanduser(model_dir)
    tok, model = AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path).to(dev).eval()

    def embed(xs):
        out = []
        with torch.no_grad():
            for k in range(0, len(xs), batch):
                enc = tok(xs[k:k + batch], padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
                h = model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                out.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1))
        return torch.cat(out)
    te = embed(test)
    found = {}
    for k in range(0, len(train), 1024):
        sims = embed(train[k:k + 1024]) @ te.T
        best, j = sims.max(dim=1)
        for i in (best >= threshold).nonzero().flatten().tolist():
            found[k + i] = (int(j[i]), round(float(best[i]), 3))
    return found


def remove_overlap(train: list[dict], test: list[dict], settings: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Return (training records to keep, report of removed ones with the test item each matched).
    Test records may carry "_test_set" (a name); it is copied into the report."""
    s = {**DEFAULTS, **(settings or {})}
    if not train or not test:
        return train, []
    tr, te = [texts(r) for r in train], [texts(r) for r in test]

    def key(q):
        return " ".join(_words(q))
    exact = {key(q): j for j, (q, _) in reversed(list(enumerate(te)))}
    hits = {i: ("same_question", exact[key(q)], 1.0) for i, (q, _) in enumerate(tr) if key(q) and key(q) in exact}

    for i, (j, sim) in _best_matches([q for q, _ in tr], [q for q, _ in te],
                                     float(s["question_similarity"])).items():
        hits.setdefault(i, ("similar_question", j, sim))
    min_a = int(s["min_answer_words"])
    long_enough = [sum(1 for _ in _terms(a).elements()) >= min_a for _, a in tr]
    long_test = [sum(1 for _ in _terms(a).elements()) >= min_a for _, a in te]
    for i, (j, sim) in _best_matches([a for _, a in tr], [a for _, a in te], float(s["answer_similarity"]),
                                     usable=lambda i, j: long_enough[i] and long_test[j]).items():
        hits.setdefault(i, ("similar_answer", j, sim))
    if s.get("semantic_model"):
        for i, (j, sim) in _semantic_matches([q for q, _ in tr], [q for q, _ in te], s["semantic_model"],
                                             float(s["semantic_similarity"])).items():
            hits.setdefault(i, ("same_meaning", j, sim))

    report = [{"why": why, "similarity": sim, "test_set": test[j].get("_test_set", ""),
               "train_id": train[i].get("pair_id") or train[i].get("id"), "train_question": tr[i][0],
               "test_id": test[j].get("pair_id") or test[j].get("id"), "test_question": te[j][0]}
              for i, (why, j, sim) in sorted(hits.items())]
    return [r for i, r in enumerate(train) if i not in hits], report


def remove_overlap_all(train: list[dict], tests: dict[str, list[dict]], settings: dict | None = None
                       ) -> tuple[list[dict], list[dict], dict]:
    """remove_overlap against several named test sets together. Returns (kept, report, summary)."""
    pooled = [{**r, "_test_set": name} for name, rows in tests.items() for r in rows]
    kept, report = remove_overlap(train, pooled, settings)
    summary = {"train": len(train), "kept": len(kept), "removed": len(report),
               "tests": {name: len(rows) for name, rows in tests.items()},
               "removed_by_test": dict(Counter(r["test_set"] for r in report)),
               "removed_by_reason": dict(Counter(r["why"] for r in report))}
    return kept, report, summary


def load_test(path: str) -> list[dict]:
    """A test file: JSON lines, or one JSON list (some benchmark downloads)."""
    with open(path, encoding="utf-8") as f:
        head = f.read(1)
    if head == "[":
        return json.load(open(path, encoding="utf-8"))
    return list(read_jsonl(path))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True, nargs="+", help="test files, each as name=path (or just path)")
    ap.add_argument("--out", help="write the cleaned training file here (default: only report)")
    ap.add_argument("--report", help="write the removed rows here; it quotes test questions, keep it locked")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = ap.parse_args()
    tests = {}
    for t in a.test:
        name, _, path = t.rpartition("=") if "=" in t else ("", "", t)
        tests[name or path] = load_test(path)
    settings = {k: getattr(a, k) for k in DEFAULTS}
    kept, report, summary = remove_overlap_all(list(read_jsonl(a.train)), tests, settings)
    if a.out:
        write_jsonl(a.out, kept)
    if a.report:
        write_jsonl(a.report, report)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
