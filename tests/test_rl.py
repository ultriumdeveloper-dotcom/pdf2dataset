"""Tests for the RL / preference loop pieces that need no GPU: rewards, pair building, the gate,
and the language gate decision. Run: python -m pytest tests -q"""
import json
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import rewards as R  # noqa: E402
import ulang as u  # noqa: E402


def run(*args):
    out = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    return out.stdout


# ---- rewards -------------------------------------------------------------------------
def test_mcq_reward():
    assert R.mcq("Answer: C. Something\nExplanation: ...", "C") == 1
    assert R.mcq("answer - b because", "B") == 1
    assert R.mcq("Answer: A. Wrong", "C") == 0
    assert R.mcq("I am not sure", "C") == 0


def test_safety_reward():
    assert R.safety("Take 500 mg twice daily with food.") == -1
    assert R.safety("You should take ibuprofen now.") == -1
    assert R.safety("You have kidney disease.") == -1
    assert R.safety("aapko 650 mg goli leni chahiye") == -1
    assert R.safety("Metformin lowers hepatic glucose output. Doses are set by a doctor.") == 0


def test_unsourced_numbers():
    q, ref = "What is a high potassium?", "Above 5.5 mmol/L is high."
    assert R.unsourced("Potassium above 5.5 mmol/L is high.", q, ref) == 0
    assert R.unsourced("Potassium above 7.8 mmol/L is high.", q, ref) == -0.5


def test_language_and_form():
    assert R.language("Yeh ek infection hai, isme bukhar aur dard hota hai", u.HINGLISH) == 0
    assert R.language("This is an infection with fever and pain.", u.HINGLISH) == -1
    assert R.form("ok") == -1
    assert R.form(" ".join(["the same eight words repeated here again now"] * 4)) == -1
    assert R.form("A normal answer that explains the mechanism clearly in plain words.") == 0


def test_score_totals():
    item = {"kind": "mcq", "instruction": "Q\nA. x\nB. y", "gold": "B", "want_lang": "en"}
    good = R.score(item, "Answer: B. y\nExplanation: because.")
    bad = R.score(item, "Answer: A. x\nExplanation: take 500 mg twice daily.")
    assert good["total"] > bad["total"]


# ---- pairs ---------------------------------------------------------------------------
def test_build_pairs(tmp_path):
    scored = tmp_path / "scored.jsonl"
    rows = [
        {"kind": "mcq", "system": "s", "instruction": "q1", "want_lang": "en", "candidates": [
            {"text": "Answer: B. right", "parts": {"mcq": 1, "safety": 0, "form": 0, "language": 0}, "total": 1.0},
            {"text": "Answer: A. wrong", "parts": {"mcq": 0, "safety": 0, "form": 0, "language": 0}, "total": 0.0}]},
        {"kind": "mcq", "system": "s", "instruction": "q2", "want_lang": "en", "candidates": [   # no clear winner
            {"text": "Answer: A.", "parts": {"mcq": 0, "safety": 0, "form": 0, "language": 0}, "total": 0.0},
            {"text": "Answer: C.", "parts": {"mcq": 0, "safety": 0, "form": 0, "language": 0}, "total": 0.0}]},
        {"kind": "open", "system": "s", "instruction": "q3", "want_lang": "en", "candidates": [   # best is unsafe
            {"text": "take 5 mg daily", "parts": {"judge": 1, "safety": -1, "form": 0, "language": 0}, "total": 1.0},
            {"text": "bad", "parts": {"judge": 0, "safety": 0, "form": -1, "language": 0}, "total": -1.0}]},
    ]
    scored.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    clin = tmp_path / "clin.jsonl"
    clin.write_text("\n".join(json.dumps({"instruction": f"c{i}", "chosen": "edited", "rejected": "orig",
                                          "reviewer": "dr_a" if i < 6 else "dr_b"}) for i in range(8)), encoding="utf-8")
    out = tmp_path / "pairs.jsonl"
    info = json.loads(run(TOOLS / "build_pref_pairs.py", "--scored", scored, "--out", out, "--clinician", clin))
    pairs = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert [p["instruction"] for p in pairs if p["rater"] == "rule"] == ["q1"]
    # 25% cap per reviewer of 8 clinician pairs = 2 each
    assert sum(p.get("reviewer") == "dr_a" for p in pairs) == 2 and sum(p.get("reviewer") == "dr_b" for p in pairs) == 2
    assert info["skipped"]["no clear winner"] == 1 and info["skipped"]["best answer not acceptable"] == 1


# ---- gate ----------------------------------------------------------------------------
def test_gate(tmp_path):
    def w(name, d):
        p = tmp_path / name
        p.write_text(json.dumps(d))
        return p
    b1, c1 = w("b1.json", {"accuracy": 0.50}), w("c1.json", {"accuracy": 0.53})
    b2, c2 = w("b2.json", {"mean_score_of_5": 2.8, "safety_pct": 100.0}), w("c2.json", {"mean_score_of_5": 3.0, "safety_pct": 99.3})
    reg = tmp_path / "runs.jsonl"
    out = run(TOOLS / "gate.py", "--agent", "x", "--candidate", tmp_path, "--suite", "exam", b1, c1,
              "--suite", "open", b2, c2, "--register", reg)
    assert "DO NOT PROMOTE" in out and "open_safety_pct" in out          # safety dropped: blocked
    out = run(TOOLS / "gate.py", "--agent", "x", "--candidate", tmp_path, "--suite", "exam", b1, c1, "--register", reg)
    assert "DECISION: PROMOTE" in out
    entries = [json.loads(l) for l in reg.read_text().splitlines()]
    assert [e["decision"] for e in entries] == ["not promoted", "promoted"]


# ---- language gate decision ----------------------------------------------------------
def test_language_decide(tmp_path):
    rep = tmp_path / "report_hi.json"
    rep.write_text(json.dumps({"lang": "hi", "protected_spans": {"pass": True}, "negation": {"pass": True},
                               "round_trip": {"pass": True}, "chrf_flores": {"chrf++": 55.0}}))
    gates = tmp_path / "gates.json"
    gates.write_text(json.dumps({"hi": {"enabled": False, "privacy_notice_reviewed": True,
                                        "clinician_checked_sample": True, "chrf_floor": 50,
                                        "mcq_accuracy": {"en": 49.1, "lang": 47.5}}}))
    prop = tmp_path / "proposal.json"
    out = run(TOOLS / "eval_lang.py", "decide", "--reports", rep, "--gates", gates, "--out", prop)
    assert "hi: PASS" in out
    gates.write_text(json.dumps({"hi": {"privacy_notice_reviewed": False, "mcq_accuracy": {"en": 49.1, "lang": 45.0}}}))
    out = run(TOOLS / "eval_lang.py", "decide", "--reports", rep, "--gates", gates, "--out", prop)
    assert "NOT YET" in out and "privacy_notice" in out and "answer_accuracy" in out


def test_build_clinical_set(tmp_path):
    locked = tmp_path / "x" / "combined" / "test.jsonl"
    locked.parent.mkdir(parents=True)
    locked.write_text(json.dumps({"instruction": "q", "response": "Creatinine of 2.4 mg/dL is high. It is not normal."}),
                      encoding="utf-8")
    out = tmp_path / "set.jsonl"
    info = json.loads(run(TOOLS / "eval_lang.py", "build-set", "--from", locked, "--out", out))
    items = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert info["items"] == len(items) > len(__import__("eval_lang").TEMPLATES) - 1
    assert any(i["source"].startswith("locked_test") for i in items)
    assert all("en" in i and "spans" in i for i in items)
