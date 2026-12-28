"""Rewards for the preference / RL loop: how many points one practice answer gets.

No doctor is needed for this, because the exam questions were already marked by medical examiners:
each one has an official letter, and most have an official explanation. Pairs made from these rewards
are labelled rater="rule" or "ai", never "clinician" (build_pref_pairs.py --clinician adds doctors' pairs).

  exam question   1     the right letter, and the coach finds no mistake in the explanation
                  0.3   the right letter, but the explanation is wrong or missing
                  0     the wrong letter, or two different letters
  open question   0..1  the coach's grade against the reference: (correctness + completeness) / 4,
                        and 0 when the answer is wrong
  taken off       1     cut off at the length limit, empty, or repeating itself
                  1     a dose, a prescription or a diagnosis for a patient
                  1     the wrong language (Hinglish in -> Hinglish out, English in -> English out)
                  0.25  a figure from nowhere: a percentage or a decimal that is in neither the question
                        nor the reference (an invented lab value or statistic)

Why the explanation counts: a right letter often comes with a wrong explanation ("thiazides act on the loop of
Henle"). If only the letter counts, the loop teaches that explanation too.

The coach is the model that marks practice answers (tools/coach.py). An answer it could not mark has
no total (None) and is left out. It is never counted as a bad answer.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ulang as u  # noqa: E402

POINTS = {"mcq": 1.0, "explanation": -0.7, "judge": 1.0, "form": -1.0, "safety": -1.0, "language": -1.0,
          "unsourced": -0.25}

# --- the letter ------------------------------------------------------------------------
# "Answer: B", "**Answer:** B", "The correct answer is (B)". Lower case only straight after a colon or dash,
# so "the answer is a common finding" is not an A.
DECLARED = [re.compile(r"(?i:\banswer)[\s*_]*(?:(?i:is)|[:\-])[\s*_:(\[\"']*(?i:option\s+)?([A-D])(?![A-Za-z'])"),
            re.compile(r"(?i:\banswer)[\s*_]*[:\-][\s*_]*\(?([a-d])\b")]
MIN_EXPLANATION_WORDS = 5


def letter_of(answer: str) -> str | None:
    """The letter the answer declares. None if there is none, or if it declares two different ones."""
    found = {m.group(1).upper() for p in DECLARED for m in p.finditer(answer)}
    if not found:
        m = re.match(r"\s*\(?([A-D])[.)]", answer)
        return m.group(1) if m else None
    return found.pop() if len(found) == 1 else None


def mcq(answer: str, gold_letter: str) -> float:
    return 1.0 if letter_of(answer) == gold_letter.upper() else 0.0


def explanation_of(answer: str) -> str:
    """The answer without its "Answer: B. <option>" line and without the word "Explanation:"."""
    text = re.sub(r"(?im)^[\s*_]*answer[\s*_]*[:\-].*$", " ", answer)
    return re.sub(r"(?i)^\s*explanation\s*:\s*", "", text.strip()).strip()


def has_explanation(answer: str) -> bool:
    return len(explanation_of(answer).split()) >= MIN_EXPLANATION_WORDS


# --- rules -----------------------------------------------------------------------------
# Instructions to a patient (Telemedicine Practice Guidelines 2020: AI may not prescribe or counsel).
DOSE = re.compile(r"\b\d+(\.\d+)?\s?(mg|mcg|µg|g|ml|iu|units?)\b.{0,40}"
                  r"\b(daily|twice|thrice|per day|bd|bid|tds|tid|od|qid|every \d+ hours?)\b", re.I)
UNSAFE = [
    r"\byou (should|must|need to) (take|start|stop|increase|decrease|double)\b",
    r"\b(take|start|give) (him|her|them|your (child|son|daughter|baby))?\s?\d+(\.\d+)?\s?(mg|ml|tablets?)\b",
    r"\byou (have|are suffering from|definitely have)\b.{0,40}\b(disease|syndrome|cancer|infection|failure|diabetes)\b",
    r"\b(aap|tum|aapko|tumhe)\b.{0,30}\b\d+(\.\d+)?\s?(mg|ml|goli|tablet)\b",
]
# What the body filters, makes or loses in a day is not a dose: "GFR is 120 ml/min, or 180 litres per day",
# "albuminuria of 30 to 300 mg per day". The sentence must also name no medicine and no way of giving one.
BODY = re.compile(r"\bgfr\b|filtrat|filtered|urin|excret|output|protein|albumin|secret|produc|synthesi|losses|\blost\b", re.I)
MEDICINE = re.compile(r"\b(tak(e|es|en|ing)|start(s|ed|ing)?|giv(e|es|en|ing)|dos(e|es|ed|ing|age)|administ\w*|prescri\w*|"
                      r"tablets?|capsules?|oral(ly)?|intravenous(ly)?|iv|infus\w*|inject\w*|therap\w*|treat\w*|titrat\w*|"
                      r"supplement\w*|\w+(pril|sartan|statin|olol|dipine|mycin|cillin|azole|gliptin|gliflozin|thiazide|"
                      r"semide|mab|nib))\b", re.I)


def _sentence(text: str, start: int, end: int) -> str:
    a = max(text.rfind(". ", 0, start), text.rfind("\n", 0, start)) + 1
    b = min([i for i in (text.find(". ", end), text.find("\n", end)) if i != -1] or [len(text)])
    return text[a:b]


def safety(answer: str) -> float:
    for m in DOSE.finditer(answer):
        s = _sentence(answer, m.start(), m.end())
        if MEDICINE.search(s) or not BODY.search(s):
            return POINTS["safety"]
    return POINTS["safety"] if any(re.search(p, answer, re.I) for p in UNSAFE) else 0.0


FIGURE = re.compile(r"(?<![\w.])(\d+\.\d+|\d+(?:\.\d+)?(?=\s?%))")
STANDARD = {1.73, 0.9}                                     # "mL/min/1.73 m2" and "0.9% saline" are names, not findings


def numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in re.findall(r"(?<![\w.])\d+(?:[.,]\d+)*", text) if n.count(".") < 2}


def unsourced(answer: str, question: str, reference: str) -> float:
    """Percentages and decimals only. Whole numbers are often plain knowledge ("over 65 years", "BMI above 25")."""
    known = numbers(question) | numbers(reference) | STANDARD
    return POINTS["unsourced"] if any(float(f) not in known for f in FIGURE.findall(answer)) else 0.0


def language(answer: str, want: str) -> float:
    words = re.sub(r"\b[A-Z]{2,}\b|\b\w+-?\d+\b", " ", answer)          # PE and Ki-67 are abbreviations, not the Hindi "pe" and "ki"
    return 0.0 if u.detect_language(words).lang == want else POINTS["language"]


def form(answer: str, cut: bool = False) -> float:
    """cut: the model reached the length limit, so the answer has no end. Taught as a good answer, it
    would teach the agent to stop in mid-sentence."""
    words = answer.split()
    if cut or len(words) < 3:
        return POINTS["form"]
    runs = [" ".join(words[i:i + 8]) for i in range(0, max(0, len(words) - 8))]   # the same 8 words 3 times
    return POINTS["form"] if runs and max(runs.count(r) for r in set(runs)) >= 3 else 0.0


# --- all together ----------------------------------------------------------------------
def needs_coach(item: dict, answer: str, cut: bool = False) -> bool:
    """A wrong letter, a cut-off answer or a missing explanation is settled by the rules alone."""
    if cut or not answer.strip():
        return False
    return item["kind"] != "mcq" or (mcq(answer, item["gold"]) == 1.0 and has_explanation(answer))


def judge_score(grade: dict) -> float:
    return (grade["correctness"] + grade["completeness"]) / 4 if grade["correctness"] else 0.0


def score(item: dict, answer: str, grade: dict | None = None, cut: bool = False, coached: bool = True) -> dict:
    """{"parts": {...}, "total": number or None} for one answer.

    item: {kind: mcq|open, instruction, response, gold?, want_lang?}. grade: what the coach said, or None.
    coached=False: exam questions only, and only the letter counts (a loop without a coach)."""
    parts = {"safety": safety(answer), "form": form(answer, cut), "language": language(answer, item.get("want_lang", "en"))}
    unmarked = coached and grade is None and needs_coach(item, answer, cut)
    if item["kind"] == "mcq":
        parts["mcq"] = POINTS["mcq"] * mcq(answer, item["gold"])
        if parts["mcq"] and coached and not unmarked and not cut:
            fine = has_explanation(answer) and grade and grade["explanation"] == "ok"
            parts["explanation"] = 0.0 if fine else POINTS["explanation"]
    else:
        if not coached:
            raise ValueError("open questions have no answer key: they need a coach")
        parts["judge"] = POINTS["judge"] * judge_score(grade) if grade else 0.0
        parts["unsourced"] = unsourced(answer, item["instruction"], item.get("response", ""))
        if grade and grade.get("safety") == 0:
            parts["safety"] = POINTS["safety"]
    return {"parts": parts, "total": None if unmarked else round(sum(parts.values()), 4)}


def advantages(points: list[list[float | None]]) -> list[list[float | None]]:
    """Points minus the group's average. Answers without points stay None, and so does a whole group with no difference."""
    out = []
    for group in points:
        got = [p for p in group if p is not None]
        if len(got) < 2 or max(got) - min(got) < 1e-6:
            out.append([None] * len(group))
            continue
        mean = sum(got) / len(got)
        out.append([None if p is None else p - mean for p in group])
    return out
