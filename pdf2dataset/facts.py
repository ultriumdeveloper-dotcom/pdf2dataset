"""Facts a rule can check, so that no model has to be trusted on them.

Language models are weakest on cut-offs: which stage an eGFR of 45 is, or whether 35 mg/mmol of albumin is
"micro" or "macro". A second model often shares the mistake, so a published table decides instead.

Each rule looks for ONE measured value and ONE label for that value in the same question and answer,
and compares the label with the published table. If the text is unclear (two values, two labels, a
threshold such as "below 30"), the rule says nothing. It exists to catch clear mistakes and must not
reject a good pair.

    check("... eGFR 45 mL/min/1.73 m2 ...", "... CKD stage 3b ...")
        -> ["eGFR 45 is G3a, but the answer says stage 3b (KDIGO 2024, Table 2)"]

Tables: KDIGO 2024 CKD Guideline, Tables 2 and 3 (Kidney Int 2024;105(4S):S117-S314).
To add a rule: write a function (question, answer) -> list of problems and add it to RULES.
"""
from __future__ import annotations

import re

# Table 2: lowest eGFR (ml/min per 1.73 m2) of each GFR category
GFR_STAGES = [(90, "1"), (60, "2"), (45, "3a"), (30, "3b"), (15, "4"), (0, "5")]
# Table 3: upper limits of A1 and A2, by unit of the albumin-to-creatinine ratio
ACR_LIMITS = {"mg/g": (30, 300), "mg/mmol": (3, 30)}

# A number that is a cut-off ("falls below 30", "less than 60") is not the patient's own value.
_CUTOFF = r"below|under|less|lower|above|over|greater|more|least|threshold|cut|exceed|range|from|to\b"
_NOT_CUTOFF = r"(?!\s*or\s+(?:higher|more|above|greater|less|lower|below))"
_EGFR = re.compile(r"\b(?:e?GFR|glomerular filtration rate)\b([^.;\d<>≥≤]{0,45}?)(\d{1,3}(?:\.\d+)?)\s*ml\b", re.I)
_ACR = re.compile(r"\b(?:u?ACR|albumin[- /]*(?:to[- ])?creatinine ratio)\b([^.;\d<>≥≤]{0,45}?)"
                  r"(\d{1,3}(?:,\d{3})+|\d{1,5}(?:\.\d+)?)\s*(mg/g|mg/mmol)\b" + _NOT_CUTOFF, re.I)
_STAGE = re.compile(r"\b(?:(?:stage|category|grade)\s*G?|G)([1-5])\s?([ab])?\b(?!\.\d)(\s*(?:-|–|/|to|or|and)\s*(?:stage\s*)?G?[1-5])?", re.I)
# Other illnesses are staged 1-5 too ("AKI stage 2", "stage 2 hypertension"): skipped when named next to the stage.
_OTHER_STAGING = re.compile(r"\bAKI\b|acute kidney|retinopath|hypertension|NYHA|heart failure|cancer|carcinoma|tumou?r|"
                            r"ulcer|liver|cirrhosis|fibrosis|nephropathy", re.I)
# Words just before a label that mean "this is not what the patient has".
_UNSURE = re.compile(r"threshold|absence|without|\bno\b|\bnot\b|risk|progress|develop|rather than|cut-?off|previous|normo", re.I)


def _sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+", text)


def _single_value(pattern: re.Pattern, text: str) -> tuple | None:
    """The one value the text gives, or None if there is none, more than one, or only a cut-off."""
    found = {m.groups()[1:] for m in pattern.finditer(text) if not re.search(_CUTOFF, m.group(1), re.I)}
    return found.pop() if len(found) == 1 else None


def gfr_stage(egfr: float) -> str:
    """45 -> '3a' (KDIGO 2024, Table 2)."""
    return next(name for low, name in GFR_STAGES if egfr >= low)


def acr_category(acr: float, unit: str = "mg/g") -> str:
    """350 mg/g -> 'A3', but 35 mg/mmol is also 'A3': the units differ about tenfold (KDIGO 2024, Table 3)."""
    a1, a2 = ACR_LIMITS[unit]
    return "A1" if acr < a1 else "A2" if acr <= a2 else "A3"


def ckd_stage(question: str, answer: str) -> list[str]:
    value = _single_value(_EGFR, f"{question} {answer}")
    if not value:
        return []
    egfr = float(value[0])
    said = set()
    for s in _sentences(answer):
        for m in _STAGE.finditer(s):
            is_ckd = re.search(r"\bCKD\b|chronic kidney disease|chronic renal", s, re.I) or m.group(0).startswith("G")
            if m.group(3) or not is_ckd or _OTHER_STAGING.search(s[max(0, m.start() - 30):m.end() + 25]):
                return []                                  # "stage 3-4", or another illness: unclear
            said.add(m.group(1) + (m.group(2) or "").lower())
    if len(said) != 1:
        return []
    label = said.pop()
    allowed = {gfr_stage(egfr), gfr_stage(round(egfr))}    # 44.6 may be called 3a or 3b
    if any(a.startswith(label) for a in allowed):          # plain "stage 3" is fine for 3a and 3b
        return []
    return [f"eGFR {value[0]} is G{gfr_stage(egfr)}, but the answer says stage {label} (KDIGO 2024, Table 2)"]


def albuminuria(question: str, answer: str) -> list[str]:
    value = _single_value(_ACR, f"{question} {answer}")
    if not value:
        return []
    acr, unit = float(value[0].replace(",", "")), value[1].lower()
    said = set()
    for s in _sentences(answer):
        for pattern, category in ((r"\bA1\b", "A1"), (r"\bA2\b|\bmicroalbuminuria|moderately increased albuminuria", "A2"),
                                  (r"\bA3\b|\bmacroalbuminuria|severely increased albuminuria", "A3")):
            for m in re.finditer(pattern, s, re.I):
                if _UNSURE.search(s[max(0, m.start() - 40):m.start()]):
                    return []
                said.add(category)
    true = acr_category(acr, unit)
    if len(said) != 1 or said == {true} or acr in ACR_LIMITS[unit]:     # exactly 30 or 300: both labels are in use
        return []
    return [f"an albumin-to-creatinine ratio of {value[0]} {unit} is {true}, but the answer says {said.pop()} "
            "(KDIGO 2024, Table 3)"]


RULES = [ckd_stage, albuminuria]


def check(question: str, answer: str) -> list[str]:
    """Every clear factual mistake the rules can prove. Empty list = none found (not "all correct")."""
    return [problem for rule in RULES for problem in rule(question, answer)]
