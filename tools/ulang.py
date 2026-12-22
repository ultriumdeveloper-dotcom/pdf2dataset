"""ulang: the language layer around the agents (Build Blueprint section 11; IIT Fast-Track Work Plan 7.4, 8.9).

The agents reason ONLY in English. Around them:

    detect language -> protect clinical spans -> translate the question to English
    -> agent answers in English -> protect spans again -> translate the answer back
    -> verify every protected span and every negation survived -> release, or fall back to English

Rules taken from the blueprint and built in here:
  * Per-language gates (11.2): a language is offered only when language_gates.json marks it
    "enabled" after it passed its own tests. Nothing is averaged across languages.
  * Protected spans (11.4): numbers, units, doses, ranges, drug and test names are replaced by
    placeholders before translation and put back afterwards. A span that does not come back
    exactly, character for character, blocks the translated answer (a dose either survives or not).
  * Negation (11.4): a translated answer is checked for negations in both directions; any
    change blocks it ("no evidence of malignancy" must never lose its "no").
  * Hinglish (11.5): detected separately and never converted to Hindi. It is a fine-tuning
    problem, not a translation one: until an agent is trained on Hinglish, a Hinglish question
    is answered by the agent directly and the reply is in English.
  * Reasoning happens once, in English (11.6).

No third-party language detector is required: Indian scripts are detected by their Unicode
block, and romanised Hindi / Hinglish by a small word list (the fastText lid.176 model is
CC BY-SA, so it is optional; pass its path to use it as a second opinion).

This file has no hard dependencies. Translation uses IndicTrans2 (MIT, AI4Bharat) through
transformers when available; see IndicTrans2Translator. Everything else is plain Python and
is unit-tested in tests/test_ulang.py.

The same file is copied to ultrium-inference/server/ulang.py for the answer server: keep the two identical.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------------------
# Languages
# ---------------------------------------------------------------------------------------
# The nine product languages: English plus eight Indian languages (blueprint 11, stage 6
# "8-language capability"). Codes are IndicTrans2's FLORES-style tags.
LANGS = {
    "en": ("English", "eng_Latn"),
    "hi": ("Hindi", "hin_Deva"),
    "bn": ("Bengali", "ben_Beng"),
    "mr": ("Marathi", "mar_Deva"),
    "ta": ("Tamil", "tam_Taml"),
    "te": ("Telugu", "tel_Telu"),
    "gu": ("Gujarati", "guj_Gujr"),
    "kn": ("Kannada", "kan_Knda"),
    "ml": ("Malayalam", "mal_Mlym"),
    "pa": ("Punjabi", "pan_Guru"),
    "or": ("Odia", "ory_Orya"),
}
HINGLISH = "hinglish"
# Added to the system prompt when the reply should be in Hinglish. The Hinglish training pairs carry the
# same line, so the agent learns it (make_hinglish.py), and the server adds it for Hinglish questions.
HINGLISH_STYLE = "Reply in Hinglish (Hindi in the Latin alphabet mixed with English); keep medical terms in English."

# Unicode blocks of Indian scripts -> language (Devanagari is shared by Hindi and Marathi).
SCRIPTS = [
    (0x0900, 0x097F, "deva"), (0x0980, 0x09FF, "bn"), (0x0A00, 0x0A7F, "pa"), (0x0A80, 0x0AFF, "gu"),
    (0x0B00, 0x0B7F, "or"), (0x0B80, 0x0BFF, "ta"), (0x0C00, 0x0C7F, "te"), (0x0C80, 0x0CFF, "kn"),
    (0x0D00, 0x0D7F, "ml"),
]
# Words that are common in Marathi and rare in Hindi (to split Devanagari).
MARATHI_MARKERS = {"आहे", "आहेत", "नाही", "मला", "तुम्ही", "काय", "आणि", "होते", "आम्ही", "माझे", "माझा", "माझी",
                   "झाला", "झाले", "करा", "कसे", "पाहिजे", "दुखत"}
# Frequent romanised-Hindi words. Two or more distinct hits (or a high share) -> Hinglish.
HINGLISH_WORDS = {
    "hai", "hain", "ho", "hoga", "hogi", "hota", "hoti", "raha", "rahi", "rahe", "tha", "thi", "the", "nahi", "nahin",
    "nhi", "kya", "kyu", "kyun", "kyon", "kaise", "kaisa", "kab", "kahan", "kitna", "kitni", "mujhe", "mera", "meri",
    "mere", "mujhko", "humko", "hum", "aap", "aapka", "aapko", "tum", "tumhe", "uska", "uski", "unka", "yeh", "ye",
    "woh", "wo", "aur", "ya", "bhi", "sirf", "bahut", "bohot", "zyada", "jyada", "kam", "thoda", "abhi", "kal", "din",
    "raat", "subah", "shaam", "dard", "bukhar", "khansi", "sardi", "jukam", "ulti", "chakkar", "pet", "sar", "sir",
    "seene", "saans", "kamzori", "thakan", "dawai", "dawa", "goli", "doctor", "ilaaj", "batao", "bataiye", "chahiye",
    "karna", "karu", "karun", "karo", "kare", "kar", "lena", "lu", "lun", "lein", "le", "khana", "khaana", "paani",
    "pani", "neend", "baar", "wala", "wali", "wale", "kuch", "koi", "sab", "agar", "toh", "to", "lekin", "par",
    "mein", "me", "se", "ke", "ki", "ka", "ko", "pe", "liye", "saath", "bina", "accha", "theek", "thik", "normal",
    "badh", "ghat", "gaya", "gayi", "gaye", "hua", "hui", "hue", "lagta", "lagti", "lag", "sakta", "sakti", "skta",
}
# Function words that are ambiguous with English; they count only alongside clearer ones.
HINGLISH_WEAK = {"me", "to", "the", "par", "ho", "kar", "le", "se", "ya", "sir", "normal", "doctor", "kam", "din", "pet"}


def script_of(ch: str) -> str | None:
    o = ord(ch)
    for lo, hi, name in SCRIPTS:
        if lo <= o <= hi:
            return name
    return None


@dataclass
class Detection:
    lang: str                 # a LANGS key, or "hinglish"
    confidence: float         # 0-1, how sure the rule is
    how: str                  # which rule decided


def detect_language(text: str, fasttext_model=None) -> Detection:
    """Script first (any Indian script wins), then romanised Hindi / Hinglish, else English."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return Detection("en", 0.5, "no letters")
    counts: dict[str, int] = {}
    for c in letters:
        s = script_of(c)
        if s:
            counts[s] = counts.get(s, 0) + 1
    indic = sum(counts.values())
    if indic / len(letters) >= 0.3:
        top = max(counts, key=counts.get)
        if top == "deva":
            words = set(re.findall(r"[\u0900-\u097F]+", text))
            marathi = len(words & MARATHI_MARKERS)
            return Detection("mr" if marathi >= 2 else "hi", min(1.0, indic / len(letters)), "script:devanagari"
                             + (" + marathi words" if marathi >= 2 else ""))
        return Detection(top, min(1.0, indic / len(letters)), "script")
    words = re.findall(r"[a-z]+", text.lower())
    if words:
        strong = {w for w in words if w in HINGLISH_WORDS and w not in HINGLISH_WEAK}
        hits = sum(1 for w in words if w in HINGLISH_WORDS)
        share = hits / len(words)
        if len(strong) >= 2 or (strong and share >= 0.35):
            return Detection(HINGLISH, min(1.0, 0.5 + share), f"hinglish words {sorted(strong)[:5]}")
    if fasttext_model is not None:          # optional second opinion for romanised text
        labels, probs = fasttext_model.predict(text.replace("\n", " "))
        if labels and labels[0] == "__label__hi" and probs[0] > 0.6:
            return Detection(HINGLISH, float(probs[0]), "fasttext")
    return Detection("en", 0.9, "default")


# ---------------------------------------------------------------------------------------
# Protected spans (blueprint 11.4)
# ---------------------------------------------------------------------------------------
UNITS = (r"mg/dl|mg/dL|mmol/l|mmol/L|µmol/l|µmol/L|umol/L|g/dl|g/dL|g/l|g/L|mEq/L|meq/l|mIU/L|µIU/mL|uIU/mL|IU/L|U/L|"
         r"ng/mL|ng/dL|pg/mL|ml/min(?:/1\.73\s?m²|/1\.73\s?m2)?|mL/min(?:/1\.73\s?m²|/1\.73\s?m2)?|mmHg|mm Hg|"
         r"kg/m²|kg/m2|cells/µL|/µL|/mm³|/cumm|x10\^?9/L|×10⁹/L|mcg|µg|mg|g|kg|ml|mL|l|L|IU|units?|%|°C|°F|bpm|"
         r"mm|cm|hours?|hrs?|days?|weeks?|months?|years?|times?")
NUM = r"(?<![\w.])\d+(?:[.,]\d+)*"
# number (+ optional range) (+ optional unit), e.g. "7.5 mmol/L", "3-5 days", "140/90 mmHg", "1:40"
SPAN_PATTERNS = [
    rf"{NUM}\s?/\s?{NUM}\s?(?:{UNITS})?(?![\w])",                       # 140/90 mmHg
    rf"{NUM}\s?(?:-|–|to)\s?{NUM}\s?(?:{UNITS})?(?![\w])",              # 3-5 days, 70 to 100 mg/dL
    rf"[<>≤≥]=?\s?{NUM}\s?(?:{UNITS})?(?![\w])",                        # <5.7 %, >=30
    rf"{NUM}\s?(?:{UNITS})(?![\w])",                                    # 7.5 mmol/L
    rf"{NUM}:{NUM}",                                                    # 1:40
    rf"{NUM}",                                                          # any bare number
]
# Abbreviations and coded names (HbA1c, eGFR, LDL-C, CKD-EPI, T3, COVID-19, B12, ICD-10).
ABBREV = r"(?<![\w])(?:[A-Za-z]*[A-Z][A-Za-z]*[0-9][A-Za-z0-9-]*|[A-Z]{2,}[a-z]?(?:-[A-Z0-9]+)*|[a-z][A-Z]{2,}[A-Za-z]*)(?![\w])"

# Drug and test names that must never be translated. Extend with the approved brand-to-generic
# list (Fast-Track Work Plan 4.8) via load_glossary(); this seed list covers common ones.
SEED_GLOSSARY = [
    "paracetamol", "acetaminophen", "ibuprofen", "aspirin", "metformin", "insulin", "glimepiride", "sitagliptin",
    "empagliflozin", "dapagliflozin", "atorvastatin", "rosuvastatin", "amlodipine", "telmisartan", "losartan",
    "ramipril", "enalapril", "metoprolol", "bisoprolol", "furosemide", "spironolactone", "hydrochlorothiazide",
    "warfarin", "heparin", "clopidogrel", "levothyroxine", "prednisolone", "methotrexate", "hydroxychloroquine",
    "amoxicillin", "azithromycin", "ciprofloxacin", "doxycycline", "ceftriaxone", "omeprazole", "pantoprazole",
    "salbutamol", "montelukast", "cetirizine", "erythropoietin", "iron sucrose", "folic acid", "vitamin D",
    "vitamin B12", "calcium carbonate", "sevelamer", "creatinine", "haemoglobin", "hemoglobin", "glucose",
    "cholesterol", "triglycerides", "bilirubin", "albumin", "potassium", "sodium", "troponin", "ferritin",
    "thyroxine", "urea", "uric acid", "platelets", "neutrophils", "lymphocytes",
]


def load_glossary(path: str | Path | None = None) -> list[str]:
    """Seed list plus an optional file (one term per line, or a JSON list)."""
    terms = list(SEED_GLOSSARY)
    if path:
        text = Path(path).read_text(encoding="utf-8")
        extra = json.loads(text) if text.lstrip().startswith("[") else [t.strip() for t in text.splitlines()]
        terms += [t for t in extra if t and not t.startswith("#")]
    return sorted(set(terms), key=len, reverse=True)       # longest first: "vitamin B12" before "B12"


PLACEHOLDER = "<ID{}>"
PLACEHOLDER_RE = re.compile(r"<\s*ID\s*(\d+)\s*>")


@dataclass
class Protected:
    text: str                                   # the text with placeholders
    spans: list[str] = field(default_factory=list)   # spans[i] replaced <IDi>


def protect(text: str, glossary: list[str] | None = None) -> Protected:
    """Replace every number/unit/range, abbreviation and glossary term with <IDn>."""
    glossary = glossary if glossary is not None else load_glossary()
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= s or a >= e for s, e in taken)

    found: list[tuple[int, int]] = []
    pats = ([(r"(?<![\w])" + re.escape(t) + r"(?![\w])", re.IGNORECASE) for t in glossary]
            + [(p, 0) for p in SPAN_PATTERNS] + [(ABBREV, 0)])
    for p, flags in pats:
        for m in re.finditer(p, text, flags=flags):
            a, b = m.span()
            while b > a and text[b - 1] in " ,.;":
                b -= 1
            if b > a and free(a, b):
                taken.append((a, b))
                found.append((a, b))
    found.sort()
    out, spans, last = [], [], 0
    for a, b in found:
        out.append(text[last:a])
        out.append(PLACEHOLDER.format(len(spans)))
        spans.append(text[a:b])
        last = b
    out.append(text[last:])
    return Protected("".join(out), spans)


def restore(translated: str, spans: list[str]) -> tuple[str, list[int]]:
    """Put the spans back. Returns (text, indexes of spans whose placeholder went missing)."""
    seen: set[int] = set()

    def put(m: re.Match) -> str:
        i = int(m.group(1))
        if 0 <= i < len(spans):
            seen.add(i)
            return spans[i]
        return m.group(0)

    text = PLACEHOLDER_RE.sub(put, translated)
    return text, [i for i in range(len(spans)) if i not in seen]


def spans_intact(spans: list[str], final_text: str) -> list[str]:
    """Every protected span must appear in the final text exactly, as many times as in the source.
    Returns the spans that did not survive (empty list = pass)."""
    need: dict[str, int] = {}
    for s in spans:
        need[s] = need.get(s, 0) + 1
    return [s for s, n in need.items() if final_text.count(s) < n]


# ---------------------------------------------------------------------------------------
# Negation (blueprint 11.4, 11.7: zero inversions)
# ---------------------------------------------------------------------------------------
NEG_EN = r"\b(no|not|never|none|without|absent|absence|negative|neither|nor|cannot|can't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|won't|shouldn't|unlikely|rule[sd]? out|denies|free of)\b"
NEG_IN = {   # main negation words per language (after translation into that language)
    "hi": r"(नहीं|नही|न\b|मत|बिना|कोई\s+\S+\s+नहीं|अनुपस्थित|नकारात्मक)",
    "mr": r"(नाही|नको|न\b|विना|शिवाय|नकारात्मक)",
    "bn": r"(না|নয়|নেই|নি\b|ছাড়া|বিনা)",
    "pa": r"(ਨਹੀਂ|ਨਾ\b|ਬਿਨਾਂ|ਮਤ)",
    "gu": r"(નથી|નહીં|ન\b|વગર|વિના)",
    "or": r"(ନାହିଁ|ନୁହେଁ|ନା\b|ବିନା)",
    "ta": r"(இல்லை|அல்ல|வேண்டாம்|இன்றி|இல்லாமல்)",
    "te": r"(లేదు|కాదు|వద్దు|లేకుండా)",
    "kn": r"(ಇಲ್ಲ|ಅಲ್ಲ|ಬೇಡ|ಇಲ್ಲದೆ)",
    "ml": r"(ഇല്ല|അല്ല|വേണ്ട|ഇല്ലാതെ)",
    HINGLISH: r"\b(nahi|nahin|nhi|na|mat|bina|kabhi nahi|koi nahi)\b",
}


def negation_count(text: str, lang: str = "en") -> int:
    if lang == "en":
        return len(re.findall(NEG_EN, text, flags=re.IGNORECASE))
    return len(re.findall(NEG_IN.get(lang, NEG_EN), text, flags=re.IGNORECASE))


def has_negation(text: str, lang: str = "en") -> bool:
    return negation_count(text, lang) > 0


def negation_preserved(src_en: str, back_en: str) -> bool:
    """Round-trip check: a sentence translated out and back must keep the same negation status.
    Compared per sentence by presence (counts vary with phrasing; presence must not)."""
    a = [has_negation(s) for s in split_sentences(src_en)]
    b = [has_negation(s) for s in split_sentences(back_en)]
    if len(a) == len(b):
        return a == b
    return (sum(a) > 0) == (sum(b) > 0) and abs(sum(a) - sum(b)) <= 1


# ---------------------------------------------------------------------------------------
# Sentences and chrF++
# ---------------------------------------------------------------------------------------
def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?।॥])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _ngrams(seq, n):
    out: dict = {}
    for i in range(len(seq) - n + 1):
        g = tuple(seq[i:i + n])
        out[g] = out.get(g, 0) + 1
    return out


def chrf_pp(hyps: list[str], refs: list[str], char_order: int = 6, word_order: int = 2, beta: float = 2.0) -> float:
    """Corpus-level chrF++ (Popović 2017; same definition as sacrebleu's CHRF(word_order=2)):
    character n-grams 1-6 (spaces removed) plus word n-grams 1-2, F-beta with beta=2, 0-100."""
    puncts = set('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~')

    def tokens_words(s):
        # exactly sacrebleu's rule: split ONE ASCII punctuation mark off the end (or else the start) of a word
        out = []
        for w in s.split():
            if len(w) > 1 and w[-1] in puncts:
                out += [w[:-1], w[-1]]
            elif len(w) > 1 and w[0] in puncts:
                out += [w[0], w[1:]]
            else:
                out.append(w)
        return out

    stats = [[0, 0, 0] for _ in range(char_order + word_order)]    # match, hyp total, ref total
    for h, r in zip(hyps, refs):
        hc, rc = h.replace(" ", ""), r.replace(" ", "")
        hw, rw = tokens_words(h), tokens_words(r)
        for k in range(char_order):
            hg, rg = _ngrams(hc, k + 1), _ngrams(rc, k + 1)
            stats[k][0] += sum(min(c, rg.get(g, 0)) for g, c in hg.items())
            stats[k][1] += sum(hg.values())
            stats[k][2] += sum(rg.values())
        for k in range(word_order):
            hg, rg = _ngrams(hw, k + 1), _ngrams(rw, k + 1)
            i = char_order + k
            stats[i][0] += sum(min(c, rg.get(g, 0)) for g, c in hg.items())
            stats[i][1] += sum(hg.values())
            stats[i][2] += sum(rg.values())
    precs, recs = [], []
    for m, ht, rt in stats:
        if ht > 0 and rt > 0:
            precs.append(m / ht)
            recs.append(m / rt)
    if not precs:
        return 0.0
    p, r = sum(precs) / len(precs), sum(recs) / len(recs)
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    return 100 * (1 + b2) * p * r / (b2 * p + r)


# ---------------------------------------------------------------------------------------
# Language gates (blueprint 11.2: per-language release)
# ---------------------------------------------------------------------------------------
DEFAULT_GATES = {
    lang: {"enabled": False, "reason": "not yet tested"} for lang in LANGS if lang != "en"
}
DEFAULT_GATES["en"] = {"enabled": True, "reason": "agents reason in English"}
DEFAULT_GATES[HINGLISH] = {"enabled": True, "mode": "answer_in_english",
                           "reason": "Hinglish questions accepted; replies in English until an agent is trained on Hinglish"}


def load_gates(path: str | Path | None) -> dict:
    gates = json.loads(json.dumps(DEFAULT_GATES))
    if path and Path(path).exists():
        gates.update(json.loads(Path(path).read_text(encoding="utf-8")))
    return gates


# ---------------------------------------------------------------------------------------
# Translation (IndicTrans2)
# ---------------------------------------------------------------------------------------
class Translator:
    """Interface: translate(list of sentences, src code, tgt code) -> list of sentences."""

    def translate(self, sentences: list[str], src: str, tgt: str) -> list[str]:
        raise NotImplementedError


class IndicTrans2Translator(Translator):
    """IndicTrans2 (MIT) via transformers. Two checkpoints: English->Indic and Indic->English.
    The distilled 200M ones are the blueprint's inference choice (11.1). Needs the
    IndicTransToolkit package (MIT) for its pre/post-processing.

        t = IndicTrans2Translator("~/flash/models/indictrans2-en-indic-dist-200M",
                                  "~/flash/models/indictrans2-indic-en-dist-200M")
    """

    def __init__(self, en_indic_dir: str, indic_en_dir: str, device: str | None = None, batch: int = 16):
        import torch
        from IndicTransToolkit.processor import IndicProcessor
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ip = IndicProcessor(inference=True)
        self.batch = batch
        self.models = {}
        for key, d in (("en-indic", en_indic_dir), ("indic-en", indic_en_dir)):
            d = str(Path(d).expanduser())
            tok = AutoTokenizer.from_pretrained(d, trust_remote_code=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(d, trust_remote_code=True).to(self.device).eval()
            self.models[key] = (tok, model)

    def translate(self, sentences: list[str], src: str, tgt: str) -> list[str]:
        if not sentences:
            return []
        key = "en-indic" if src == "en" else "indic-en"
        tok, model = self.models[key]
        s_tag, t_tag = LANGS[src][1], LANGS[tgt][1]
        out: list[str] = []
        for i in range(0, len(sentences), self.batch):
            chunk = sentences[i:i + self.batch]
            pre = self.ip.preprocess_batch(chunk, src_lang=s_tag, tgt_lang=t_tag)
            enc = tok(pre, truncation=True, padding="longest", return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                gen = model.generate(**enc, max_length=256, num_beams=5, num_return_sequences=1)
            dec = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            out += self.ip.postprocess_batch(dec, lang=t_tag)
        return out


# ---------------------------------------------------------------------------------------
# The full path around an agent
# ---------------------------------------------------------------------------------------
@dataclass
class Release:
    answer: str                       # what the user sees
    lang_in: str                      # detected language of the question
    lang_out: str                     # language of the answer actually released
    english_answer: str               # the agent's answer before translation
    checks: dict = field(default_factory=dict)
    note: str = ""                    # plain-language note shown when we fell back to English


def translate_protected(text: str, src: str, tgt: str, tr: Translator, glossary: list[str]) -> tuple[str, dict]:
    """Translate sentence by sentence with protected spans; return (text, check results)."""
    sentences = split_sentences(text)
    prot = [protect(s, glossary) for s in sentences]
    raw = tr.translate([p.text for p in prot], src, tgt)
    pieces, lost = [], []
    for p, t in zip(prot, raw):
        txt, missing = restore(t, p.spans)
        pieces.append(txt)
        lost += [p.spans[i] for i in missing]
    out = " ".join(pieces)
    all_spans = [s for p in prot for s in p.spans]
    lost += [s for s in spans_intact(all_spans, out) if s not in lost]
    return out, {"spans": len(all_spans), "spans_lost": lost}


def answer_in_language(question: str, ask_english, tr: Translator | None, gates: dict,
                       glossary: list[str] | None = None, want: str | None = None,
                       back_check: bool = True) -> Release:
    """Run one question through the blueprint 11.6 order of operations.

    ask_english(question_in_english, reply_style) -> English answer from the agent.
    want: reply language ("en" or the question's language); default = the question's language
    if that language's gate is enabled, else English.
    """
    glossary = glossary if glossary is not None else load_glossary()
    det = detect_language(question)
    lang = det.lang
    checks: dict = {"detected": lang, "detected_how": det.how}

    if lang == "en":
        ans = ask_english(question, "en")
        return Release(ans, "en", "en", ans, checks)

    if lang == HINGLISH:
        g = gates.get(HINGLISH, {})
        style = "hinglish" if g.get("mode") == "native" else "en"
        ans = ask_english(question, style)
        note = "" if style == "hinglish" else "Answer in English (Hinglish replies are not switched on yet)."
        return Release(ans, HINGLISH, style, ans, checks, note)

    gate = gates.get(lang, {})
    if not gate.get("enabled") or tr is None:
        return Release("", lang, "none", "", checks,
                       f"{LANGS[lang][0]} is not available yet. Please ask in English or Hinglish.")

    q_en, qc = translate_protected(question, lang, "en", tr, glossary)
    checks["question"] = qc
    ans_en = ask_english(q_en, "en")
    target = want or lang
    if target == "en":
        return Release(ans_en, lang, "en", ans_en, checks)

    ans_tr, ac = translate_protected(ans_en, "en", target, tr, glossary)
    checks["answer"] = ac
    ok = not ac["spans_lost"]
    neg_ok = negation_count(ans_tr, target) >= 1 if has_negation(ans_en) else True
    checks["negation_present"] = neg_ok
    if ok and neg_ok and back_check:
        back, _ = translate_protected(ans_tr, target, "en", tr, glossary)
        checks["back_translation_negation_ok"] = negation_preserved(ans_en, back)
        neg_ok = checks["back_translation_negation_ok"]
    if ok and neg_ok:
        return Release(ans_tr, lang, target, ans_en, checks)
    why = "a number, dose or medical term did not survive translation" if not ok else "a 'not' or 'no' may have changed in translation"
    return Release(ans_en, lang, "en", ans_en, checks,
                   f"Shown in English because {why}. This keeps the answer safe.")

