"""The exam data: words that lost their "rt" are put back, explanations end with a sentence, used questions can be left out."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from pdf2dataset.overlap import remove_overlap_all  # noqa: E402
from pdf2dataset.spelling import broken_words, repair  # noqa: E402


def build(tmp_path, rows, *args):
    (tmp_path / "bank.json").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "build_mcq.py"), "--train", str(tmp_path / "bank.json"), *map(str, args)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.splitlines()[-1])


def read(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def test_broken_words_are_put_back():
    assert repair("Left hea failure in HYPEENSION; renal Aery") == "Left heart failure in HYPERTENSION; renal Artery"
    text = "The heart, arteries and cortex are fine. POA, Le Foe and the average dive stay as they are."
    assert repair(text) == text
    assert all(bad != good and good == repair(good) for bad, good in broken_words().items())


def test_a_repaired_question_still_matches_the_test():
    row = {"instruction": "Commonest cause of renal artery hypertension in the short term?\nA. a\nB. b", "response": "Answer: A. a"}
    test = [{"question": "Commonest cause of renal aery hypeension in the sho term?", "opa": "a", "opb": "b", "opc": "", "opd": "", "cop": 1}]
    kept, removed, _ = remove_overlap_all([row], {"dev": test})
    assert not kept and removed


def test_explanations_end_with_a_sentence_and_can_come_first():
    B = pytest.importorskip("build_mcq", exc_type=ImportError)
    long = " ".join(f"word{i}" for i in range(70)) + " ends here. " + " ".join(f"more{i}" for i in range(80))
    assert B.shorten(long, 120).endswith("ends here.") and len(B.shorten("x " * 300, 120).split()) == 120
    assert B.without_answer("Ans. is 'a' i.e., Pentoxifylline o It lowers mortality.", "Pentoxifylline") == "It lowers mortality."
    assert B.without_answer("A 50% fall in GFR doubles creatinine.", "Creatinine") == "A 50% fall in GFR doubles creatinine."


def test_build_mcq(tmp_path):
    pytest.importorskip("pandas")
    bank = [{"question": f"Finding number{i} in hea disease{i}?", "opa": f"a{i}", "opb": f"b{i}", "opc": f"c{i}", "opd": f"d{i}", "cop": 2,
             "exp": f"Ans. is 'b' i.e., b{i} The left ventricle{i} fails and pressure rises behind it in the lungs.", "id": str(i),
             "subject_name": "Medicine"} for i in range(1, 41)]
    out = tmp_path / "mcq.jsonl"
    first = build(tmp_path, bank, "--out", out)
    rows = read(out)
    assert first["written"] == 40 and first["broken_words_repaired_in"] == 40 and first["explain_first"] == 0
    assert all("heart disease" in r["instruction"] and r["response"].startswith("Answer: B.") for r in rows)
    (tmp_path / "used.jsonl").write_text("\n".join(json.dumps(r) for r in rows[:25]), encoding="utf-8")
    second = build(tmp_path, bank, "--out", tmp_path / "new.jsonl", "--skip", tmp_path / "used.jsonl", "--explain-first", 1)
    new = read(tmp_path / "new.jsonl")
    assert second["already_used"] == 25 and len(new) == 15 == second["explain_first"]
    assert not {r["instruction"] for r in new} & {r["instruction"] for r in rows[:25]}
    assert all(re.match(r"Explanation: The left ventricle\d+ fails.*\nAnswer: B\. b\d+$", r["response"], re.S) for r in new)
