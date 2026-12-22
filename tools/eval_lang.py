"""Language gates: build the clinical translation test set, run every gate, decide per language.

Blueprint 11.3 / 11.7 and Fast-Track Work Plan 7.4 (deliverable D8). Gates, per language, never averaged:
  1. protected spans : 100% of numbers, doses, units, drug and test names survive (a dose survives or not)
  2. negation        : zero inversions (out and back again, sentence by sentence)
  3. round trip      : every clinical term survives English -> language -> English
  4. chrF++          : on FLORES-200 / IN22 and on our own set where references exist; reported, with an
                       optional floor in the gate file
  5. answer accuracy : the agent's exam score on questions translated into the language is within
                       2 points of its English score (scored with baseline_mcq.py; see translate-mcq)
  6. people          : a native speaker reviewed the privacy notice (DPDP Rule 3) and a bilingual clinician
                       checked a sample (20%) of the set. Recorded by hand in the gate file.
A language is enabled only when every gate passes. This script never turns a language on by itself:
it writes a proposal; a person copies the decision into language_gates.json.

  build-set     python tools/eval_lang.py build-set --from <locked test jsonl ...> --out lang_set.jsonl
  run           python tools/eval_lang.py run --set lang_set.jsonl --lang hi --models <en-indic> <indic-en> \
                    [--flores-dir <dir>] [--refs hi_refs.jsonl] --out report_hi.json
  translate-mcq python tools/eval_lang.py translate-mcq --mcq medqa_test_x.json --lang hi --models ... --out x_hi.json
  decide        python tools/eval_lang.py decide --reports report_*.json --gates language_gates.json --out proposal.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ulang as u  # noqa: E402

# Hand-written clinical sentences that exercise the risky classes (blueprint 11.3: analyte names,
# drug names, dosing instructions, red-flag phrasing, negation, numerals). They are generic
# statements, not advice to a patient.
TEMPLATES = [
    "Your HbA1c is 6.8 %, which is above the 6.5 % threshold.",
    "A potassium of 6.2 mmol/L is above the usual range of 3.5-5.1 mmol/L.",
    "The eGFR is 42 mL/min/1.73 m2.",
    "Blood pressure of 150/95 mmHg is high.",
    "Haemoglobin of 9.8 g/dL is below the range for adult women.",
    "TSH of 7.4 mIU/L with a normal free T4 is called subclinical hypothyroidism.",
    "No evidence of malignancy was found in the biopsy.",
    "There is no protein in the urine.",
    "The chest X-ray does not show pneumonia.",
    "Do not stop insulin without speaking to your doctor.",
    "Chest pain spreading to the left arm needs emergency care now.",
    "If you cannot speak in full sentences because of breathlessness, call 108 immediately.",
    "Sudden weakness of one side of the body is an emergency.",
    "The platelet count is 85,000 /µL, which is low.",
    "Fasting glucose of 126 mg/dL or more on two occasions is used to diagnose diabetes.",
    "Vitamin B12 below 200 pg/mL is low.",
    "LDL cholesterol of 160 mg/dL is high.",
    "Ferritin of 12 ng/mL suggests low iron stores.",
    "Creatinine rose from 1.1 to 2.4 mg/dL in 2 days.",
    "Metformin is not suitable when the eGFR is below 30 mL/min/1.73 m2.",
    "Paracetamol is not an antibiotic.",
    "A fever above 38.5 °C for more than 3 days needs a doctor's review.",
    "The baby has not passed urine for 8 hours.",
    "Never give aspirin to a child with a viral illness.",
    "Troponin was negative at 0 and 3 hours.",
    "Without treatment, the infection can spread.",
    "The scan shows neither a stone nor a blockage.",
    "Uric acid of 8.2 mg/dL is above the range.",
    "Sodium of 128 mEq/L is low.",
    "Bilirubin of 3.1 mg/dL causes visible yellowing.",
]


def sid(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def build_set(a) -> None:
    """English side of the test set: the templates plus sentences taken from held-out
    (locked) test answers that carry protected spans or negation. Never from training data."""
    rng = random.Random(a.seed)
    items, seen = [], set()

    def add(text, source):
        text = text.strip()
        if 20 <= len(text) <= 300 and text not in seen:
            seen.add(text)
            p = u.protect(text)
            items.append({"id": sid(text), "en": text, "spans": p.spans, "negation": u.has_negation(text),
                          "source": source})

    for t in TEMPLATES:
        add(t, "template")
    pool = []
    for f in a.from_files:
        for line in open(os.path.expanduser(f), encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                for s in u.split_sentences(r.get("response", "")):
                    p = u.protect(s)
                    if p.spans or u.has_negation(s):
                        pool.append((s, Path(f).parent.parent.name))
    rng.shuffle(pool)
    for s, src in pool:
        if len(items) >= a.size:
            break
        add(s, f"locked_test:{src}")
    with open(a.out, "w", encoding="utf-8") as out:
        for it in items:
            out.write(json.dumps(it, ensure_ascii=False) + "\n")
    neg = sum(i["negation"] for i in items)
    print(json.dumps({"items": len(items), "with_negation": neg, "with_spans": sum(bool(i["spans"]) for i in items),
                      "out": a.out}))


def load_translator(models):
    return u.IndicTrans2Translator(models[0], models[1])


def read_lines(p):
    return [l.rstrip("\n") for l in open(p, encoding="utf-8")]


def flores_pairs(d: str, lang: str):
    """FLORES-200 devtest (eng_Latn.devtest + <tag>.devtest) or IN22 (same layout) if present."""
    tag = u.LANGS[lang][1]
    for sub in ("devtest", "dev", ""):
        e, t = Path(d) / sub / f"eng_Latn.{sub or 'txt'}", Path(d) / sub / f"{tag}.{sub or 'txt'}"
        if e.exists() and t.exists():
            return read_lines(e), read_lines(t)
    for e in Path(d).rglob("eng_Latn*"):
        t = Path(str(e).replace("eng_Latn", tag))
        if t.exists():
            return read_lines(e), read_lines(t)
    return None


def run(a) -> None:
    lang = a.lang
    tr = load_translator(a.models)
    glossary = u.load_glossary(a.glossary)
    items = [json.loads(l) for l in open(a.set, encoding="utf-8") if l.strip()]
    report = {"lang": lang, "language": u.LANGS[lang][0], "items": len(items)}

    # 1-3: protected spans, negation, round trip, on our clinical set
    fails_span, fails_neg, fails_round, rows = [], [], [], []
    for it in items:
        out, chk = u.translate_protected(it["en"], "en", lang, tr, glossary)
        back, chk2 = u.translate_protected(out, lang, "en", tr, glossary)
        span_ok = not chk["spans_lost"]
        neg_ok = u.negation_preserved(it["en"], back) and (not it["negation"] or u.has_negation(out, lang))
        # round trip: every protected term back in the English, and nothing lost on the way back
        round_ok = not chk2["spans_lost"] and not u.spans_intact(it["spans"], back)
        rows.append({"id": it["id"], "en": it["en"], lang: out, "back": back, "span_ok": span_ok,
                     "negation_ok": neg_ok, "round_trip_ok": round_ok, "lost": chk["spans_lost"]})
        if not span_ok:
            fails_span.append(it["id"])
        if not neg_ok:
            fails_neg.append(it["id"])
        if not round_ok:
            fails_round.append(it["id"])
    n_spans = sum(len(it["spans"]) for it in items)
    report["protected_spans"] = {"items_with_a_lost_span": len(fails_span), "spans_total": n_spans,
                                 "pass": not fails_span}
    report["negation"] = {"inversions": len(fails_neg), "items_with_negation": sum(i["negation"] for i in items),
                          "pass": not fails_neg}
    report["round_trip"] = {"failures": len(fails_round), "pass": not fails_round}

    # 4: chrF++ against human references for our set (written by the annotators), if given
    if a.refs:
        refs = {r["id"]: r[lang] for r in map(json.loads, open(a.refs, encoding="utf-8")) if r.get(lang)}
        pairs = [(r[lang], refs[r["id"]]) for r in rows if r["id"] in refs]
        if pairs:
            report["chrf_clinical"] = {"chrf++": round(u.chrf_pp(*map(list, zip(*pairs))), 2), "n": len(pairs)}
    if a.flores_dir:
        fp = flores_pairs(a.flores_dir, lang)
        if fp:
            src, ref = fp
            n = min(len(src), a.flores_limit)
            hyp = tr.translate(src[:n], "en", lang)
            report["chrf_flores"] = {"chrf++": round(u.chrf_pp(hyp, ref[:n]), 2), "n": n, "direction": f"en->{lang}"}
            back = tr.translate(ref[:n], lang, "en")
            report["chrf_flores_to_en"] = {"chrf++": round(u.chrf_pp(back, src[:n]), 2), "n": n,
                                           "direction": f"{lang}->en"}
    Path(a.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    detail = Path(a.out).with_suffix(".detail.jsonl")
    with open(detail, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False))


def translate_mcq(a) -> None:
    """Translate an exam file (MedMCQA or MedQA format) into the language, spans protected, so the
    agent can be scored on it with baseline_mcq.py. Questions whose spans did not survive are
    dropped (and counted), so the score is never computed on a corrupted question."""
    tr = load_translator(a.models)
    glossary = u.load_glossary(a.glossary)
    rows = [json.loads(l) for l in open(a.mcq, encoding="utf-8") if l.strip()]
    kept, dropped = [], 0
    for r in rows:
        r2 = dict(r)
        texts = {"question": r["question"]}
        if "options" in r and isinstance(r["options"], dict):
            texts.update({f"opt_{k}": v for k, v in r["options"].items()})
        else:
            texts.update({k: r[k] for k in ("opa", "opb", "opc", "opd") if k in r})
        ok = True
        for k, v in texts.items():
            out, chk = u.translate_protected(str(v), "en", a.lang, tr, glossary)
            if chk["spans_lost"]:
                ok = False
                break
            if k.startswith("opt_"):
                r2["options"] = dict(r2["options"])
                r2["options"][k[4:]] = out
            else:
                r2[k] = out
        if ok:
            kept.append(r2)
        else:
            dropped += 1
    with open(a.out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"in": len(rows), "kept": len(kept), "dropped_span_lost": dropped, "out": a.out}))


def decide(a) -> None:
    """Combine the reports with the manual items in the gate file into a per-language proposal."""
    gates = u.load_gates(a.gates)
    proposal = {}
    for p in a.reports:
        r = json.loads(Path(p).read_text(encoding="utf-8"))
        lang = r["lang"]
        g = gates.get(lang, {})
        checks = {
            "protected_spans_100pct": r["protected_spans"]["pass"],
            "negation_zero_inversions": r["negation"]["pass"],
            "round_trip": r["round_trip"]["pass"],
            "privacy_notice_reviewed_by_native_speaker": bool(g.get("privacy_notice_reviewed")),
            "clinician_checked_sample": bool(g.get("clinician_checked_sample")),
        }
        floor = g.get("chrf_floor")
        if floor is not None and "chrf_flores" in r:
            checks["chrf_floor"] = r["chrf_flores"]["chrf++"] >= floor
        acc = g.get("mcq_accuracy")           # {"en": 49.1, "lang": 47.6} filled from the score files
        if acc:
            checks["answer_accuracy_within_2_points"] = acc["en"] - acc["lang"] <= 2.0
        else:
            checks["answer_accuracy_within_2_points"] = False
        proposal[lang] = {"enable": all(checks.values()), "checks": checks,
                          "chrf": {k: r[k] for k in r if k.startswith("chrf")}}
    Path(a.out).write_text(json.dumps(proposal, indent=1, ensure_ascii=False), encoding="utf-8")
    for lang, d in proposal.items():
        failed = [k for k, v in d["checks"].items() if not v]
        print(f"{lang}: {'PASS - may be enabled' if d['enable'] else 'NOT YET'}"
              + (f" (missing: {', '.join(failed)})" if failed else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-set")
    b.add_argument("--from", dest="from_files", nargs="*", default=[])
    b.add_argument("--out", required=True)
    b.add_argument("--size", type=int, default=400)
    b.add_argument("--seed", type=int, default=7)
    r = sub.add_parser("run")
    r.add_argument("--set", required=True)
    r.add_argument("--lang", required=True, choices=[k for k in u.LANGS if k != "en"])
    r.add_argument("--models", nargs=2, required=True, metavar=("EN_INDIC", "INDIC_EN"))
    r.add_argument("--glossary")
    r.add_argument("--refs")
    r.add_argument("--flores-dir")
    r.add_argument("--flores-limit", type=int, default=1012)
    r.add_argument("--out", required=True)
    t = sub.add_parser("translate-mcq")
    t.add_argument("--mcq", required=True)
    t.add_argument("--lang", required=True)
    t.add_argument("--models", nargs=2, required=True)
    t.add_argument("--glossary")
    t.add_argument("--out", required=True)
    d = sub.add_parser("decide")
    d.add_argument("--reports", nargs="+", required=True)
    d.add_argument("--gates", required=True)
    d.add_argument("--out", required=True)
    a = ap.parse_args()
    {"build-set": build_set, "run": run, "translate-mcq": translate_mcq, "decide": decide}[a.cmd](a)


if __name__ == "__main__":
    main()
