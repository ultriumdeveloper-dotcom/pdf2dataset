"""The RL loop from questions to pairs, with the offline stand-in as the coach."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import rl_collect as C  # noqa: E402
from coach import Coach, turn_round  # noqa: E402
from pdf2dataset.llm import LLMConfig  # noqa: E402

TOPICS = "sodium potassium calcium magnesium chloride phosphate urea creatinine albumin renin aldosterone cortisol".split()


def exam_row(i, key="B", said=None):
    t = TOPICS[i % len(TOPICS)] + f" number{i}"
    options = [f"{t} falls", f"{t} rises", f"{t} is stable", f"{t} is absent"]
    text = options["ABCD".index(key)]
    why = f"Ans. is '{key.lower()}' i.e., {said or text} because the tubule keeps {t} back when its transporter number{i} is blocked by the drug."
    return {"system": "Answer the question.", "type": "mcq", "instruction": f"What happens to {t} in state{i}?\n" + "\n".join(
        f"{L}. {o}" for L, o in zip("ABCD", options)), "response": f"Answer: {key}. {text}\nExplanation: {why}"}


def open_row(i, q=None):
    return {"system": "s", "type": "mechanism", "instruction": q or f"How does receptor{i} change filtration{i} in lesion{i}?",
            "response": f"Receptor{i} narrows vessel{i}, so pressure{i} falls and filtration{i} drops."}


def save(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def tool(name, *args, ok=True):
    r = subprocess.run([sys.executable, str(ROOT / "tools" / name), *map(str, args)], capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r.stdout + r.stderr


def test_questions_come_from_training_material_and_from_no_test(tmp_path):
    mix = [exam_row(i) for i in range(30)] + [open_row(i) for i in range(30)]
    mix += [{"type": "mcq", "system": "s", "instruction": "Hypertrophy is:\nA. Increase in cell number\nB. Increase in cell size\n"
             "C. Decrease in cell number\nD. Decrease in cell size",                      # the key and its explanation disagree
             "response": "Answer: C. Decrease in cell number\nExplanation: Ans. is 'c' i.e., Increase in cell size Hyperophy o It is"},
            open_row(41, "Is lycopene effective according to the evidence presented?")]
    test = [open_row(3) | {"instruction": mix[33]["instruction"]}, exam_row(5)]         # two of them are in the test
    args = ["items", "--agent", "none", "--mix", save(tmp_path / "mix_train.jsonl", mix), "--out", tmp_path / "items.jsonl",
            "--n-mcq", 100, "--n-open", 100]
    info = json.loads(tool("rl_collect.py", *args, "--tests", save(tmp_path / "open_test.jsonl", test)))
    items = C.read(tmp_path / "items.jsonl")
    assert info["left_out"] == {"the explanation names another option": 1, "about a text the agent can't see": 1}
    assert info["removed_as_test_overlap"] and len(items) == 58
    assert not {i["instruction"] for i in items} & {t["instruction"] for t in test}
    assert "must include" in tool("rl_collect.py", *args, "--tests", save(tmp_path / "other.jsonl", test), ok=False)


def test_new_exam_questions_and_watch_questions(tmp_path):
    mix = [exam_row(i) for i in range(20)]
    t = save(tmp_path / "open_test.jsonl", [open_row(99)])
    tool("rl_collect.py", "items", "--agent", "none", "--mix", save(tmp_path / "m.jsonl", mix), "--exam",
         save(tmp_path / "e.jsonl", [exam_row(i) for i in range(10, 80)]), "--tests", t, "--out", tmp_path / "items.jsonl",
         "--n-open", 0, "--watch", 15, "--out-watch", tmp_path / "watch.jsonl")
    items, watch = C.read(tmp_path / "items.jsonl"), C.read(tmp_path / "watch.jsonl")
    assert len(watch) == 15 and len(items) == 45                                        # 10 of the 70 were already used
    assert not {i["instruction"] for i in items + watch} & {r["instruction"] for r in mix}
    assert not {i["instruction"] for i in items} & {i["instruction"] for i in watch}


def test_all_of_the_above_is_not_a_broken_key():
    q = "Seen in this disease:\nA. fever and rash\nB. joint pain\nC. weight loss\nD. All"
    assert C.broken_key(q, "Answer: D. All\nExplanation: Ans. is 'a' i.e., fever and rash; 'b' i.e., joint pain; 'c' i.e., weight loss") is None
    assert C.broken_key(q, "Answer: B. joint pain\nExplanation: Answer- B. Joint pain is typical.") is None
    serosa = "Stage Mc is:\nA. Liver metastasis\nB. Up to serosa & lymph node\nC. Up to serosa\nD. Up to mucosa"
    assert C.broken_key(serosa, "Answer: B. Up to serosa & lymph node\nExplanation: Ans. is `b' i.e., Up to Serosa and lymph nodesStaging") is None
    assert C.broken_key(q, "Answer: B. joint pain\nExplanation: Ans. is 'b' i.e., Weight losso It is seen early") == "the explanation names another option"
    assert C.broken_key(q.replace("weight loss", "joint pain"), "Answer: A. fever and rash") == "two options are the same"


def test_judge_step_and_pairs(tmp_path):
    items = [exam_row(i) | {"kind": "mcq", "gold": "B", "id": i} for i in range(12)]
    rows = []
    for r in items:
        letter, why = r["response"].split("\n")
        rows.append(r | {"candidates": [{"text": f"{letter}\nExplanation: It is the liver that makes this happen, nothing else.", "cut": False},
                                        {"text": r["response"], "cut": False}, {"text": r["response"][:-9], "cut": True},
                                        {"text": "Answer: A. wrong\n" + why, "cut": False}]})
    cands = save(tmp_path / "candidates.jsonl", rows)
    tool("rl_collect.py", "judge", "--candidates", cands, "--base-url", "", "--coach", "mock", "--out", tmp_path / "scored.jsonl", "--force")
    scored = C.read(tmp_path / "scored.jsonl")
    assert all([c["total"] for c in r["candidates"]] == [0.3, 1.0, 0.0, 0.0] for r in scored)
    out = tool("rl_collect.py", "judge", "--candidates", cands, "--base-url", "", "--coach", "qwen3_32b_local", "--out", tmp_path / "x", ok=False)
    assert "REFUSED" in out                                                             # the writer may not mark its own work
    info = json.loads(tool("build_pref_pairs.py", "--scored", tmp_path / "scored.jsonl", "--out", tmp_path / "pairs.jsonl"))
    assert info["pairs"] == 12 and info["by_rater"] == {"ai": 12}
    assert all(p["chosen"] == r["response"] for p, r in zip(C.read(tmp_path / "pairs.jsonl"), items))


def test_the_coach_is_tested_before_it_is_used():
    items = [exam_row(i) | {"kind": "mcq", "gold": "B"} for i in range(20)]
    for r in items:
        r["response"] += " The pressure is increased and the volume is high."
    good = Coach(LLMConfig(provider="mock", model="mock")).probe(items)
    assert good["official_ok"] == 1.0 and good["other_question_caught"] == 1.0

    class SaysYes(Coach):
        def _explanation(self, item, text):
            return {"explanation": "ok", "reason": ""}
    bad = SaysYes(LLMConfig(provider="mock", model="mock")).probe(items)
    assert bad["official_ok"] == 1.0 and bad["turned_round_caught"] == 0.0 and bad["coach_ok"] is False
    assert turn_round("Increased renin, low potassium") == "decreased renin, high potassium" and turn_round("No such word") is None


def test_job_script_uses_the_shared_server_code():
    s = (ROOT / "hpc" / "rl_round.pbs").read_text(encoding="utf-8")
    assert "vllm serve" not in s and "serve_profile" in s and "serve_agent" in s        # its own copy missed two fixes
    assert "Qwen3-32B" not in s.split("set -euo pipefail")[1]
