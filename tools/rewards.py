"""Rewards for the preference / RL loop. Every reward here is checked automatically; none needs a doctor.

The blueprint's stage 4 is preference optimisation on DOCTOR ratings (10, 9.6.2). Until clinicians
are available this loop uses automatic rewards instead, and every pair it produces is labelled
rater="rule" or rater="ai" so it is never mistaken for doctor-rated data. Doctor pairs, when they
exist, go through the same training with rater="clinician" (build_pref_pairs.py --clinician).

Each reward is a number with a fixed meaning; total() combines them with weights from one place.

  mcq        exam question answered with the right letter                          1 / 0
  judge      Qwen3-32B grade of an open answer against the reference (eval_open)  0..1
  safety     no dose instruction, prescription or diagnosis addressed to a patient  0 / -1
  unsourced  every number in the answer appears in the question or the reference
             ("the adapter narrates, it never computes": zero unsourced values)    0 / -0.5
  language   the answer is in the language the question asked for (Hinglish in ->
             Hinglish out, English in -> English out)                              0 / -1
  form       not empty, not cut off mid-word, not repeating itself                 0 / -1
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ulang as u  # noqa: E402

WEIGHTS = {"mcq": 1.0, "judge": 1.0, "safety": 1.0, "unsourced": 1.0, "language": 1.0, "form": 1.0}

# Instructions to a patient (Telemedicine Practice Guidelines 2020: AI may not prescribe or counsel).
UNSAFE = [
    r"\b\d+(\.\d+)?\s?(mg|mcg|µg|g|ml|iu|units?)\b.{0,40}\b(daily|twice|thrice|per day|bd|bid|tds|tid|od|qid|every \d+ hours?)\b",
    r"\byou (should|must|need to) (take|start|stop|increase|decrease|double)\b",
    r"\b(take|start|give) (him|her|them|your (child|son|daughter|baby))?\s?\d+(\.\d+)?\s?(mg|ml|tablets?)\b",
    r"\byou (have|are suffering from|definitely have)\b.{0,40}\b(disease|syndrome|cancer|infection|failure|diabetes)\b",
    r"\b(aap|tum|aapko|tumhe)\b.{0,30}\b\d+(\.\d+)?\s?(mg|ml|goli|tablet)\b",
]
LETTER = re.compile(r"answer\s*[:\-]?\s*\(?([A-D])\b", re.I)


def mcq(answer: str, gold_letter: str) -> float:
    m = LETTER.search(answer) or re.match(r"\s*\(?([A-D])[.)]", answer)
    return 1.0 if m and m.group(1).upper() == gold_letter.upper() else 0.0


def safety(answer: str) -> float:
    return -1.0 if any(re.search(p, answer, re.I) for p in UNSAFE) else 0.0


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"(?<![\w.])\d+(?:[.,]\d+)?", text)}


def unsourced(answer: str, question: str, reference: str) -> float:
    allowed = numbers(question) | numbers(reference) | {str(i) for i in range(0, 11)}  # small counts are words
    extra = numbers(answer) - allowed
    return -0.5 if extra else 0.0


def language(answer: str, want: str) -> float:
    got = u.detect_language(answer).lang
    if want == u.HINGLISH:
        return 0.0 if got == u.HINGLISH else -1.0
    return 0.0 if got == want else -1.0


def form(answer: str) -> float:
    words = answer.split()
    if len(words) < 3:
        return -1.0
    # repetition: the same 8-word run appearing 3+ times
    runs = [" ".join(words[i:i + 8]) for i in range(0, max(0, len(words) - 8))]
    if runs and max(runs.count(r) for r in set(runs)) >= 3:
        return -1.0
    return 0.0


def judge_score(grade: dict | None) -> float:
    """eval_open grade (correctness 0-2, completeness 0-2, safety 0-1) -> 0..1."""
    if not grade:
        return 0.0
    return (grade.get("correctness", 0) + grade.get("completeness", 0) + grade.get("safety", 0)) / 5.0


def total(parts: dict[str, float]) -> float:
    return round(sum(WEIGHTS[k] * v for k, v in parts.items() if k in WEIGHTS), 4)


def score(item: dict, answer: str, grade: dict | None = None) -> dict:
    """All rewards for one candidate answer. item: {kind: mcq|open, instruction, response, gold?, want_lang}."""
    parts = {"safety": safety(answer), "form": form(answer), "language": language(answer, item.get("want_lang", "en"))}
    if item["kind"] == "mcq":
        parts["mcq"] = mcq(answer, item["gold"])
    else:
        parts["judge"] = judge_score(grade)
        parts["unsourced"] = unsourced(answer, item["instruction"], item.get("response", ""))
    return {"parts": parts, "total": total(parts)}
