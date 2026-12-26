"""The open-answer test: a README is not an article, the clinician gets a sheet, and a p-value is never above 1."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import make_open_test as M  # noqa: E402
import open_results as R  # noqa: E402
from pdf2dataset.common import read_jsonl  # noqa: E402
from pdf2dataset.llm import LLMConfig  # noqa: E402


class Guards(unittest.TestCase):
    def test_readme_is_skipped_and_review_sheet_is_written(self):
        profile = lambda n, u=None: LLMConfig(provider="mock", model=f"mock-{n}")  # noqa: E731
        with tempfile.TemporaryDirectory() as d, mock.patch.object(M, "profile", profile):
            d = Path(d)
            (d / "articles").mkdir()
            (d / "articles" / "PMC1.txt").write_text(" ".join(f"word{i}" for i in range(2000)))
            (d / "articles" / "README.txt").write_text("Held-out articles for the open-answer test. " * 9)
            w = d / "w"
            M.write(SimpleNamespace(agent="nephrology", articles=str(d / "articles"), work=str(w), writer="gptoss",
                                    train_writer="qwen", base_url=None, per_article=2, seed=0, concurrency=2))
            self.assertEqual({r["article"] for r in read_jsonl(w / "candidates.jsonl")}, {"PMC1"})
            self.assertEqual(json.loads((w / "write_summary.json").read_text())["skipped_too_short"], ["README.txt"])
            for j in ("a", "b"):
                M.check(SimpleNamespace(work=str(w), judge=j, base_url=None, concurrency=2))
            M.finalize(SimpleNamespace(work=str(w), out=str(d / "open_test.jsonl"), judges=["a", "b"]))
            with open(d / "open_test_review.csv", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(list(read_jsonl(d / "open_test.jsonl"))))
            self.assertTrue(rows and rows[0]["source_text"].startswith("word") and rows[0]["correct_yes_no"] == "")

    def test_p_value(self):
        self.assertEqual(R.wilcoxon_p([1, -1, 1, -1, 1, -1, 1, -1]), 1.0)


if __name__ == "__main__":
    unittest.main()
