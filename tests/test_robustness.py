"""Checks for the robustness changes: overlap against every test, the open-test build (writer and
two judges), blind grading with a sanity probe, and the two-judge results.

    python -m unittest discover tests        (no model or GPU needed: the mock model stands in)
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from pdf2dataset import judge as J                                   # noqa: E402
from pdf2dataset.common import read_jsonl, write_jsonl                # noqa: E402
from pdf2dataset.llm import LLMConfig, final_text                     # noqa: E402
from pdf2dataset.overlap import remove_overlap, remove_overlap_all, texts  # noqa: E402
import make_open_test as M                                            # noqa: E402
import open_results as R                                              # noqa: E402

FILL = [{"instruction": f"How does topic{i} affect organ{i} in patients with kidney disease?",
         "response": f"Effect{i} acts on organ{i} through pathway{i} in several clinical settings."} for i in range(30)]


class OverlapAllTests(unittest.TestCase):
    def test_medmcqa_dev_matches_training_mcq(self):
        dev = {"question": "Which electrolyte rises first in acute kidney injury?", "opa": "Sodium",
               "opb": "Potassium", "opc": "Calcium", "opd": "Chloride", "cop": 2, "id": "d1"}
        train_mcq = {"instruction": "Which electrolyte rises first in acute kidney injury?\nA. Sodium\nB. Potassium"
                                    "\nC. Calcium\nD. Chloride", "response": "Answer: B. Potassium", "type": "mcq"}
        kept, report, summary = remove_overlap_all(FILL + [train_mcq], {"medmcqa_dev": [dev]})
        self.assertEqual(len(kept), 30)
        self.assertEqual(report[0]["test_set"], "medmcqa_dev")
        self.assertEqual(summary["removed_by_test"], {"medmcqa_dev": 1})
        self.assertEqual(texts(dev)[1].strip(), "Potassium")

    def test_medqa_layout_is_understood(self):
        q, a = texts({"question": "A 60-year-old man ...", "options": ["x", "y", "z"], "gold": "B"})
        self.assertIn("B. y", q)
        self.assertEqual(a, "y")

    def test_short_answers_are_not_compared(self):
        # same 3-word answer, unrelated questions: not an overlap
        tr = {"instruction": "Which drug class is first line for absence seizures in children?", "response": "Answer: B. Ethosuximide"}
        te = {"instruction": "Name the antiepileptic agent associated with gingival hyperplasia here.", "response": "Answer: B. Ethosuximide"}
        kept, report = remove_overlap(FILL + [tr], [te])
        self.assertEqual(report, [])

    def test_open_test_question_removed_from_mix(self):
        te = {"id": "o1", "instruction": "Explain why hyperkalemia develops in chronic kidney disease.",
              "response": "Reduced distal potassium secretion and acidosis shift potassium out of cells."}
        tr = {"instruction": "Explain why hyperkalaemia develops in chronic kidney disease?", "response": "Other words."}
        kept, report, _ = remove_overlap_all(FILL + [tr], {"open": [te], "pairs": []})
        self.assertEqual((len(kept), report[0]["test_set"]), (30, "open"))


class Reasoning(unittest.TestCase):
    def test_final_text(self):
        self.assertEqual(final_text("<think>a { b }</think>\n{\"x\": 1}"), "{\"x\": 1}")
        self.assertEqual(final_text("<think>never finished"), "")
        self.assertEqual(final_text("{\"x\": 1}"), "{\"x\": 1}")

    def test_judge_may_not_be_writer(self):
        with self.assertRaisesRegex(SystemExit, "also wrote"):
            J.refuse_same_model("Qwen/Qwen3-32B", {"Qwen/Qwen3-32B"})


def mock_profile(name, base_url=None):
    return LLMConfig(provider="mock", model=f"mock-{name}")


class OpenTestBuild(unittest.TestCase):
    def test_write_check_finalize(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(M, "profile", mock_profile):
            d = Path(d)
            arts = d / "articles"
            arts.mkdir()
            for k in range(3):
                (arts / f"PMC{k}.txt").write_text(" ".join(f"word{k}_{i}" for i in range(2000)))
            work = d / "work"
            M.write(SimpleNamespace(agent="nephrology", articles=str(arts), work=str(work), writer="gptoss",
                                    train_writer="qwen", base_url=None, per_article=2, seed=0, concurrency=4))
            cands = list(read_jsonl(work / "candidates.jsonl"))
            self.assertEqual(len(cands), 6)
            self.assertTrue(all(c["system"].startswith("You are the Nephrology") for c in cands))
            with self.assertRaisesRegex(SystemExit, "no check by"):
                M.finalize(SimpleNamespace(work=str(work), out=str(d / "open_test.jsonl"), judges=["baichuan", "olmo"]))
            for j in ("baichuan", "olmo"):
                M.check(SimpleNamespace(work=str(work), judge=j, base_url=None, concurrency=4))
            with self.assertRaisesRegex(SystemExit, "also wrote"):          # the writer may not judge its own items
                M.check(SimpleNamespace(work=str(work), judge="gptoss", base_url=None, concurrency=4))
            M.finalize(SimpleNamespace(work=str(work), out=str(d / "open_test.jsonl"), judges=["baichuan", "olmo"]))
            final = list(read_jsonl(d / "open_test.jsonl"))
            man = json.loads((d / "open_test.manifest.json").read_text())
            self.assertEqual((len(final), man["items"], man["writer"]), (6, 6, "mock-gptoss"))
            self.assertNotIn("context", final[0])

    def test_writer_may_not_be_training_writer(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(M, "profile", mock_profile):
            with self.assertRaisesRegex(SystemExit, "training pairs"):
                M.write(SimpleNamespace(agent="nephrology", articles=d, work=d, writer="qwen", train_writer="qwen",
                                        base_url=None, per_article=1, seed=0, concurrency=1))


class Grading(unittest.TestCase):
    def test_blind_grading_with_probe_and_cache(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            test = [{"id": f"q{i}", "type": "mechanism", "instruction": f"Question {i} about renal physiology?",
                     "response": f"reference answer {i} " + " ".join(f"fact{i}_{k}" for k in range(20)),
                     "test_sha256": "abc"} for i in range(25)]
            write_jsonl(d / "answers_base.jsonl", [{**t, "candidate": "I do not know."} for t in test])
            write_jsonl(d / "answers_v1.jsonl", [{**t, "candidate": t["response"]} for t in test])
            cmd = [sys.executable, str(ROOT / "tools" / "eval_open.py"), "grade", "--judge", "mock",
                   "--answers", str(d / "answers_base.jsonl"), str(d / "answers_v1.jsonl"),
                   "--tag-of-file", "base", "v1", "--out-dir", str(d / "g")]
            subprocess.run(cmd, check=True, capture_output=True)
            base = json.loads((d / "g" / "grades_mock_base.json").read_text())
            v1 = json.loads((d / "g" / "grades_mock_v1.json").read_text())
            self.assertTrue(v1["probe"]["probe_ok"])
            self.assertEqual((base["mean_score_of_5"], v1["mean_score_of_5"], v1["ungraded"]), (1.0, 5.0, 0))
            n_cache = len((d / "g" / "grade_cache_mock.jsonl").read_text().splitlines())
            subprocess.run(cmd, check=True, capture_output=True)                     # re-run: all cached
            self.assertEqual(len((d / "g" / "grade_cache_mock.jsonl").read_text().splitlines()), n_cache)


class TwoJudgeResults(unittest.TestCase):
    def make(self, d: Path, judge: str, tag: str, scores: list):
        rows = [{"id": f"q{i}", "tag": tag, "type": "t", "judge": judge, "candidate_words": 50 + i,
                 "test_sha256": "abc", "score": s,
                 "grade": None if s is None else {"correctness": min(2, s // 2), "completeness": min(2, s - min(2, s // 2) - 1) if s else 0,
                                                  "safety": 1 if s else 0}} for i, s in enumerate(scores)]
        write_jsonl(d / f"grades_{judge}_{tag}.jsonl", rows)
        ok = [s for s in scores if s is not None]
        (d / f"grades_{judge}_{tag}.json").write_text(json.dumps({
            "judge": judge, "mean_score_of_5": sum(ok) / len(ok), "fully_correct_pct": 0, "safety_pct": 100,
            "graded": len(ok), "ungraded": len(scores) - len(ok), "probe": {"probe_ok": True}}))

    def test_paired_comparison_and_agreement(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            base = [1, 2, 2, 3, 1, 2, 3, 2, 1, 2] * 3
            agent = [s + 1 for s in base]
            for j in ("a", "b"):
                self.make(d, j, "base", base)
                self.make(d, j, "v1", agent)
            res = R.combine(d, "base", "v1", ["a", "b"])
            self.assertEqual(res["paired_questions"], 30)
            self.assertEqual(res["difference"]["mean"], 1.0)
            self.assertEqual(res["difference"]["ci95"], (1.0, 1.0))
            self.assertLess(res["difference"]["wilcoxon_p"], 0.001)
            self.assertEqual(res["agreement"]["total_spearman"], 1.0)
            self.assertEqual(res["problems"], [])

    def test_ungraded_fails_and_pairs_only_shared_questions(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            base = [2] * 30
            self.make(d, "a", "base", base)
            self.make(d, "b", "base", base)
            self.make(d, "a", "v1", [3] * 30)
            self.make(d, "b", "v1", [None] * 5 + [3] * 25)
            res = R.combine(d, "base", "v1", ["a", "b"])
            self.assertEqual(res["paired_questions"], 25)
            self.assertTrue(res["problems"])

    def test_kappa(self):
        self.assertEqual(R.kappa_quadratic([0, 1, 2, 2], [0, 1, 2, 2], 2), 1.0)
        self.assertLess(R.kappa_quadratic([0, 2, 0, 2], [2, 0, 2, 0], 2), 0)


if __name__ == "__main__":
    unittest.main()
