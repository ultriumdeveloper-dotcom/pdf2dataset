"""python -m unittest discover tests      (no model or GPU needed)"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pdf2dataset import judge as J                                     # noqa: E402
from pdf2dataset.common import build_config, read_jsonl, write_jsonl   # noqa: E402
from pdf2dataset.overlap import remove_overlap                         # noqa: E402

A = ["Scarring lowers filtration as nephrons are lost.", "Potassium builds up when the distal tubule cannot excrete it."]


def rec(q, a, i="x"):
    return {"instruction": q, "response": a, "pair_id": i}


class Overlap(unittest.TestCase):
    # other questions, so word rarity is realistic
    FILL = [rec(f"How does topic{i} affect organ{i} in patients with kidney disease?", f"Effect{i} acts on organ{i}.")
            for i in range(30)]

    def why(self, train, test):
        kept, report = remove_overlap(self.FILL + [train], [test])
        self.assertEqual(len(kept) + len(report), 31)
        return report[0]["why"] if report else None

    def test_same_question_other_punctuation(self):
        self.assertEqual(self.why(rec("what causes HYPERKALEMIA in CKD", A[0]), rec("What causes hyperkalemia in CKD?", A[1])),
                         "same_question")

    def test_reworded_question(self):
        self.assertEqual(self.why(rec("In CKD, what are the main causes of hyperkalemia?", A[0]),
                                  rec("What is the main cause of hyperkalemia in CKD?", A[1])), "similar_question")

    def test_same_fact_asked_differently(self):
        self.assertEqual(self.why(rec("Why might serum K rise?", A[1]),
                                  rec("Explain hyperkalemia in renal failure.", "Potassium builds up when distal tubules cannot excrete it.")),
                         "similar_answer")

    def test_opposite_topic_is_kept(self):
        self.assertIsNone(self.why(rec("What causes hypokalemia in CKD?", A[0]), rec("What causes hyperkalemia in CKD?", A[1])))

    def test_empty_test_set(self):
        self.assertEqual(remove_overlap(self.FILL, [])[0], self.FILL)


class Judge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = self.d = Path(self.tmp.name)
        write_jsonl(d / "passages.jsonl", [{"passage_id": "p", "text": "passage"}])
        self.pairs(["good", "bad"])
        write_jsonl(d / "rejected.jsonl", [])

    def pairs(self, questions):
        write_jsonl(self.d / "in.jsonl", [{"pair_id": f"p-{i}", "passage_id": "p", "question": q, "answer": "a",
                                           "generator": {"model": "writer"}} for i, q in enumerate(questions)])

    def run_judge(self, reply, model="judge"):
        calls = []

        def chat(client, system, user):
            calls.append(user)
            return reply(user)
        with mock.patch.object(J.LLMClient, "chat", chat):
            s = J.judge(self.d / "in.jsonl", self.d / "passages.jsonl", self.d / "pairs.jsonl", self.d / "rejected.jsonl",
                        {"judge_llm": {"model": model, "provider": "mock"}})
        return s, len(calls)

    @staticmethod
    def reply(user):
        ok = "QUESTION:\nbad" not in user
        return "<think>{maybe}</think>\n" + json.dumps({k: ok for k in ("correct", "supported", "standalone", "useful", "approve")})

    def test_keeps_rejects_and_caches(self):
        s, n = self.run_judge(self.reply)
        self.assertEqual((s["kept"], s["rejected"], n), (1, 1, 4))
        self.assertEqual(next(read_jsonl(self.d / "pairs.jsonl"))["judge"]["model"], "judge")
        self.assertEqual(self.run_judge(self.reply)[1], 0)                      # cached
        self.assertEqual(self.run_judge(self.reply, model="other")[1], 4)       # new judge: asked again
        self.pairs(["good", "changed"])
        self.assertEqual(self.run_judge(self.reply)[1], 2)                      # same pair_id, new text: asked again

    def test_cut_off_reply_is_not_a_rejection(self):
        with self.assertRaises(SystemExit):
            self.run_judge(lambda u: "<think>still thinking")
        self.assertFalse((self.d / "pairs.jsonl").exists())


class Config(unittest.TestCase):
    def test_hosted_judge_refused_for_books(self):
        src = {"doc_id": "d", "agent": "nephrology", "source": {
            "licence": "x", "rights": "permission", "permission_ref": "r", "edition": "1", "sha256": "0",
            "permission_covers": ["text_mining", "derivative_works", "ai_training", "commercial_use", "contractor"]}}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", XAI_API_KEY="k"):
            p = Path(d) / "s.yaml"
            p.write_text(json.dumps(src))
            build_config(str(p), "qwen3_32b_local", judge_llm="baichuan_m2_32b_local")
            with self.assertRaisesRegex(SystemExit, "hosted"):
                build_config(str(p), "qwen3_32b_local", judge_llm="xai_api")


if __name__ == "__main__":
    unittest.main()
