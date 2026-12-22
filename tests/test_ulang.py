"""Tests for tools/ulang.py (no model needed). Run: python -m pytest tests -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ulang as u  # noqa: E402


# ---- language detection -------------------------------------------------------------
def test_detect_scripts():
    assert u.detect_language("मुझे सीने में दर्द है").lang == "hi"
    assert u.detect_language("मला ताप आहे आणि डोके दुखत आहे").lang == "mr"
    assert u.detect_language("எனக்கு காய்ச்சல் உள்ளது").lang == "ta"
    assert u.detect_language("আমার জ্বর হয়েছে").lang == "bn"
    assert u.detect_language("ನನಗೆ ಜ್ವರ ಇದೆ").lang == "kn"


def test_detect_hinglish_and_english():
    assert u.detect_language("mujhe 3 din se bukhar hai, kya karna chahiye").lang == u.HINGLISH
    assert u.detect_language("BP high hai kya? sir me dard rehta hai").lang == u.HINGLISH
    for en in ["What is a normal HbA1c?", "I have pain in my stomach since 2 days",
               "Is the doctor available to see me today?", "My son has a fever, what should I do?"]:
        assert u.detect_language(en).lang == "en", en


# ---- protected spans ----------------------------------------------------------------
TEXT = ("Take metformin 500 mg twice daily if HbA1c is above 6.5 %. BP 140/90 mmHg, "
        "eGFR 45-59 mL/min/1.73 m2. No evidence of malignancy in 3 of 4 samples. Ratio 1:40, <5.7%.")


def test_protect_catches_doses_units_ranges_names():
    p = u.protect(TEXT)
    for s in ["metformin", "500 mg", "HbA1c", "6.5 %", "140/90 mmHg", "eGFR", "45-59 mL/min/1.73 m2", "3", "4",
              "1:40", "<5.7%"]:
        assert s in p.spans, s
    assert not any(ch.isdigit() for ch in u.PLACEHOLDER_RE.sub("", p.text)), p.text


def test_restore_roundtrip_and_spacing_variants():
    p = u.protect(TEXT)
    text, missing = u.restore(p.text, p.spans)
    assert text == TEXT and missing == []
    # translation models sometimes add spaces inside placeholders
    text, missing = u.restore(p.text.replace("<ID1>", "< ID 1 >"), p.spans)
    assert "500 mg" in text and missing == []


def test_lost_span_is_reported():
    p = u.protect("Potassium 6.2 mmol/L is high.")
    damaged = p.text.replace("<ID1>", "6,2")          # the model rewrote the number
    text, missing = u.restore(damaged, p.spans)
    assert missing and u.spans_intact(p.spans, text)


def test_glossary_file(tmp_path):
    f = tmp_path / "g.txt"
    f.write_text("Dolo 650\n# comment\nTelma\n", encoding="utf-8")
    g = u.load_glossary(f)
    assert "Dolo 650" in g and "Telma" in g
    assert "Dolo 650" in u.protect("Take Dolo 650 now", g).spans


# ---- negation ----------------------------------------------------------------------
def test_negation():
    assert u.has_negation("No evidence of malignancy.")
    assert not u.has_negation("Evidence of malignancy.")
    assert u.has_negation("कोई कैंसर नहीं है", "hi")
    assert u.negation_preserved("No fever. Cough is present.", "There is no fever. There is a cough.")
    assert not u.negation_preserved("No evidence of malignancy.", "Evidence of malignancy.")


# ---- chrF++ ------------------------------------------------------------------------
def test_chrf_bounds():
    assert u.chrf_pp(["the cat sat on the mat"], ["the cat sat on the mat"]) == 100.0
    assert u.chrf_pp(["zzz"], ["the cat"]) == 0.0
    mid = u.chrf_pp(["a cat on mat"], ["the cat sat on the mat"])
    assert 10 < mid < 60


# ---- full path with a fake translator ----------------------------------------------
class FakeTr(u.Translator):
    """'Translates' by tagging sentences; can be told to damage numbers or drop negation."""
    def __init__(self, damage_numbers=False, drop_negation=False):
        self.damage, self.drop = damage_numbers, drop_negation

    def translate(self, sentences, src, tgt):
        out = []
        for s in sentences:
            if src == "en" and tgt != "en":
                t = s.replace("not", "नहीं").replace("No ", "नहीं ")
                if self.drop:
                    t = t.replace("नहीं", "")
                if self.damage:
                    t = t.replace("<ID0>", "५००")
                out.append("[hi] " + t)
            else:
                out.append(s.replace("[hi] ", "").replace("नहीं ", "No ").replace("नहीं", "not"))
        return out


def _agent(q, style):
    return "Metformin 500 mg is a common medicine. It is not a cure. See a doctor."


def test_path_english():
    r = u.answer_in_language("What is metformin?", _agent, None, u.load_gates(None))
    assert r.lang_out == "en" and r.answer.startswith("Metformin")


def test_path_language_off_by_default():
    r = u.answer_in_language("मेटफॉर्मिन क्या है?", _agent, FakeTr(), u.load_gates(None))
    assert r.lang_out == "none" and "not available" in r.note


def test_path_hindi_enabled_passes():
    gates = u.load_gates(None)
    gates["hi"] = {"enabled": True}
    r = u.answer_in_language("मेटफॉर्मिन क्या है?", _agent, FakeTr(), gates)
    assert r.lang_out == "hi" and "500 mg" in r.answer, r


def test_path_damaged_number_falls_back_to_english():
    gates = u.load_gates(None)
    gates["hi"] = {"enabled": True}
    r = u.answer_in_language("मेटफॉर्मिन क्या है?", _agent, FakeTr(damage_numbers=True), gates)
    assert r.lang_out == "en" and "number" in r.note


def test_path_lost_negation_falls_back_to_english():
    gates = u.load_gates(None)
    gates["hi"] = {"enabled": True}
    r = u.answer_in_language("मेटफॉर्मिन क्या है?", _agent, FakeTr(drop_negation=True), gates)
    assert r.lang_out == "en" and "not" in r.note


def test_path_hinglish_answers_in_english_until_trained():
    r = u.answer_in_language("metformin kya hai, kab lena chahiye", _agent, None, u.load_gates(None))
    assert r.lang_in == u.HINGLISH and r.lang_out == "en"
