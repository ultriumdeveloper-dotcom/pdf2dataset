"""Agents without books must still get an in-domain test: whole articles go to the test side."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pdf2dataset.common import read_jsonl, write_jsonl  # noqa: E402
from pdf2dataset.split import split  # noqa: E402


class SmallSources(unittest.TestCase):
    def run_split(self, doc_id, sections):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_jsonl(d / "p", [
                {"pair_id": f"{doc_id}{s}{i}-{k}", "passage_id": f"{doc_id}{s}{i}", "type": "t", "doc_id": doc_id,
                 "question": f"What does {doc_id} {s} item{i} part{k} show?", "answer": f"{doc_id} {s} finding{i} detail{k}",
                 "source_pdf": "x", "pages": [1, 1], "section": s, "generator": {}}
                for s, n in sections.items() for i in range(n) for k in range(2)])
            off = {"question_similarity": 1.01, "answer_similarity": 1.01}          # look at the split alone
            split(str(d / "p"), str(d / "tr"), str(d / "te"), str(d / "m"), {"doc_id": doc_id, "llm": {}, "split": {"overlap": off}}, {})
            return [[r["passage_id"] for r in read_jsonl(d / f)] for f in ("tr", "te")]

    def test_about_five_percent_of_articles_go_to_the_test_whole(self):
        whole = 0
        for i in range(300):
            train, test = self.run_split(f"pmc_{i}", {"Abstract": 1, "Introduction": 2})
            self.assertFalse(train and test, "an article must be on one side only")
            whole += bool(test)
        self.assertTrue(5 <= whole <= 28, whole)

    def test_books_split_as_before(self):
        train, test = self.run_split("book", {"Ch 1": 40, "Ch 2": 12, "Ch 3": 3})
        self.assertEqual(len(set(test)), 3)
        self.assertFalse(set(train) & set(test))


if __name__ == "__main__":
    unittest.main()
