"""Put back the letters "rt" that the public MedMCQA question bank lost inside words.

The bank says "hypeension", "hea failure" and "aery", and an agent trained on it learns to write that way.
configs/broken_words.tsv lists the broken words and the right ones; nothing else in a text is changed.

    repair("Left hea failure in hypeension")  ->  "Left heart failure in hypertension"
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

LIST = Path(__file__).resolve().parent.parent / "configs" / "broken_words.tsv"
WORD = re.compile(r"[A-Za-z]{3,}")


@lru_cache(maxsize=1)
def broken_words() -> dict[str, str]:
    rows = (l.rstrip("\n").split("\t") for l in open(LIST, encoding="utf-8") if l.strip() and not l.startswith("#"))
    return {r[0]: r[1] for r in rows}


def _right(m: re.Match) -> str:
    word = m.group(0)
    right = broken_words().get(word.lower())
    if right is None or (word.isupper() and len(word) <= 4):          # POA, ALE: an abbreviation, not a broken word
        return word
    if word.isupper():
        return right.upper()
    return right.capitalize() if word[0].isupper() else right


def repair(text: str) -> str:
    return WORD.sub(_right, text)


def broken(text: str) -> list[str]:
    """The broken words in a text."""
    return [m.group(0) for m in WORD.finditer(text) if _right(m) != m.group(0)]
