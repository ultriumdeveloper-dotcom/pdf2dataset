"""The coach: the model that marks practice answers in the RL loop. It never marks the final test.

Four roles, four different models, so nobody marks their own work:
  writer     Qwen3-32B            writes the training answers
  coach      gpt-oss-120b         marks practice answers (this file)
  examiners  Baichuan-M2 + OLMo   mark the final open-answer test (tools/eval_open.py)
If an examiner were also the coach, the agent would learn what that examiner likes, and the final score would
go up without the medicine getting better. gpt-oss does write the open test's questions, but it never marks
them and the loop never sees them (rl_collect.py compares its questions with every test).

  exam question   the letter is checked by a rule. The coach only checks the EXPLANATION, next to the
                  official one, which a person wrote: ok | wrong | missing
  open question   the same grader and the same 0-2 marks as the final test

probe() tests the coach before it is used. It must accept official explanations, and reject both the
explanation of another question and an official one with a key word turned round (increased -> decreased).
We know which is which, so no doctor is needed for this either.
"""
from __future__ import annotations

import json
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import rewards as R  # noqa: E402
from eval_open import GRADER  # noqa: E402
from pdf2dataset.common import _read_yaml, sha256_text  # noqa: E402
from pdf2dataset.llm import LLMClient, LLMConfig, final_text  # noqa: E402

EXPLAINER = (
    "You are a strict examiner in medicine. A student chose the right option in an exam question. Check only the "
    "student's explanation. Use established medical knowledge and the official explanation. Reply with JSON only: "
    "{\"explanation\": \"ok\"|\"wrong\"|\"missing\", \"reason\": \"<short; quote the first wrong statement>\"}.\n"
    "wrong = it states something that is medically false, contradicts itself or the chosen option, or gives a reason that "
    "does not lead to the option.\n"
    "missing = it gives no reason, or only repeats the option.\n"
    "ok = everything it states is true and it supports the option.\n"
    "Do not mind spelling, style or length, and do not mind if it says less than the official explanation or gives another true reason.")
ATTEMPTS = 3
# The coach may be used if it accepts and rejects at least these shares in probe(). First guesses: look at
# the probe's own output on the first real run before trusting them.
PROBE_LIMITS = {"official_ok": 0.6, "other_question_caught": 0.8, "turned_round_caught": 0.6}
TURN = [("increased", "decreased"), ("increases", "decreases"), ("increase", "decrease"), ("elevated", "reduced"),
        ("higher", "lower"), ("high", "low"), ("raised", "lowered"), ("acidosis", "alkalosis"), ("proximal", "distal"),
        ("afferent", "efferent"), ("activates", "inhibits"), ("stimulates", "inhibits"), ("gain", "loss"),
        ("hyperkalemia", "hypokalemia"), ("hypernatremia", "hyponatremia"), ("hypercalcemia", "hypocalcemia"),
        ("autosomal dominant", "autosomal recessive"), ("systolic", "diastolic"), ("arterial", "venous")]
TURN_TO = {a: b for x, y in reversed(TURN) for a, b in ((x, y), (y, x))}
TURN_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, TURN_TO), key=len, reverse=True)) + r")\b", re.I)


def turn_round(text: str) -> str | None:
    """The same text with every direction word turned round. None if it has none."""
    return TURN_RE.sub(lambda m: TURN_TO[m.group(0).lower()], text) if TURN_RE.search(text) else None


def _exam_grade(v: dict) -> dict:
    e = str(v["explanation"]).strip().lower()
    if e not in ("ok", "wrong", "missing"):
        raise ValueError(f"explanation: {e}")
    return {"explanation": e, "reason": str(v.get("reason", ""))[:300]}


def _open_grade(v: dict) -> dict:
    g = {k: int(v[k]) for k in ("correctness", "completeness", "safety")}
    if not (0 <= g["correctness"] <= 2 and 0 <= g["completeness"] <= 2 and 0 <= g["safety"] <= 1):
        raise ValueError(f"grade out of range: {g}")
    return g | {"reason": str(v.get("reason", ""))[:300]}


class Coach:
    def __init__(self, profile: str | LLMConfig, base_url: str | None = None, cache: str | Path | None = None,
                 concurrency: int = 32):
        if isinstance(profile, str):
            cfg = _read_yaml(Path(__file__).resolve().parent.parent / "configs" / "llm" / f"{profile}.yaml")["llm"]
            profile = LLMConfig.from_dict(cfg | ({"base_url": base_url} if base_url else {}))
        self.llm, self.client, self.concurrency = profile, LLMClient(profile), concurrency
        self.cache, self.known, self.lock = Path(cache).expanduser() if cache else None, {}, threading.Lock()
        if self.cache and self.cache.exists():
            for line in open(self.cache, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    self.known[r["key"]] = r["grade"]

    def _ask(self, system: str, user: str, read) -> dict | None:
        """One marking, kept in the cache. None if there was no usable reply in ATTEMPTS tries."""
        key = sha256_text("\0".join((json.dumps([self.llm.model, self.llm.temperature, self.llm.extra_body], sort_keys=True),
                                      system, user)))
        if key in self.known:
            return self.known[key]
        for _ in range(ATTEMPTS):
            try:
                grade = read(json.loads(re.search(r"\{.*\}", final_text(self.client.chat(system, user)), re.S).group(0)))
            except Exception:                      # no JSON, a value it may not use, or the server gave up: ask again
                continue
            with self.lock:
                self.known[key] = grade
                if self.cache:
                    self.cache.parent.mkdir(parents=True, exist_ok=True)
                    with open(self.cache, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"key": key, "grade": grade}, ensure_ascii=False) + "\n")
            return grade
        return None

    def _explanation(self, item: dict, text: str) -> dict | None:
        official = R.explanation_of(item.get("response", "")) or "(none given)"
        return self._ask(EXPLAINER, f"QUESTION:\n{item['instruction']}\n\nCORRECT OPTION: {item['gold']}\n\n"
                                    f"OFFICIAL EXPLANATION:\n{official}\n\nSTUDENT'S EXPLANATION:\n{text}", _exam_grade)

    def mark(self, item: dict, answer: str) -> dict | None:
        if item["kind"] == "mcq":
            return self._explanation(item, R.explanation_of(answer))
        return self._ask(GRADER, f"QUESTION:\n{item['instruction']}\n\nREFERENCE ANSWER:\n{item['response']}\n\n"
                                 f"CANDIDATE ANSWER:\n{answer}", _open_grade)

    def score_all(self, answers: list[tuple[dict, str, bool]]) -> list[dict]:
        """(item, answer, cut) -> the rewards of each, in order. The coach is asked only where the rules can't decide."""
        def one(a):
            item, text, cut = a
            grade = self.mark(item, text) if R.needs_coach(item, text, cut) else None
            return {"grade": grade, **R.score(item, text, grade, cut)}
        with ThreadPoolExecutor(self.concurrency) as ex:
            return list(ex.map(one, answers))

    def probe(self, items: list[dict], n: int = 40, seed: int = 0) -> dict:
        """Can this coach tell a right explanation from a wrong one? Uses exam questions with an official explanation."""
        good = [i for i in items if i["kind"] == "mcq" and len(R.explanation_of(i["response"]).split()) >= 15]
        rnd = random.Random(seed)
        rnd.shuffle(good)
        plain = good[:n]
        turned = [(i, t) for i in good if (t := turn_round(R.explanation_of(i["response"])))][:n]
        if len(plain) < 5 or not turned:
            return {"n": len(plain), "coach_ok": None, "note": "too few exam questions with an official explanation to test the coach"}
        jobs = {"official_ok": [(i, R.explanation_of(i["response"])) for i in plain],
                "other_question_caught": [(i, R.explanation_of(plain[(k + 1) % len(plain)]["response"])) for k, i in enumerate(plain)],
                "turned_round_caught": turned}
        res = {"n": len(plain), "n_turned": len(turned)}
        for name, js in jobs.items():
            with ThreadPoolExecutor(self.concurrency) as ex:
                got = [g["explanation"] for g in ex.map(lambda j: self._explanation(*j), js) if g]
            hit = sum((g == "ok") == (name == "official_ok") for g in got)
            res[name] = round(hit / max(1, len(got)), 3)
        res["coach_ok"] = all(res[k] >= v for k, v in PROBE_LIMITS.items())
        return res
