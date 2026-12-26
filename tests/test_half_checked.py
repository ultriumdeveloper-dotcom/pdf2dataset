"""A source whose pairs the judge has not seen must stop the run, not slip into training with an old file."""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT = "## Causes\n\n" + " ".join(f"Kidney marker{i} rises when filtration{i} falls and salt{i} is kept back by tubule{i} in illness." for i in range(60))


class HalfChecked(unittest.TestCase):
    def test_recheck_stops_and_combines_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            profiles = []
            for n in ("one", "two"):
                (d / f"{n}.txt").write_text(TEXT)
                p = d / f"{n}.yaml"
                p.write_text(f"doc_id: {n}\nagent: pathology\npdf: {d / (n + '.txt')}\nsource: {{title: t, publisher: p, rights: open, "
                             f"licence: CC BY, sha256: {__import__('hashlib').sha256(TEXT.encode()).hexdigest()}}}\n"
                             "extract: {mode: text, min_text_chars: 0}\n")
                profiles.append(p)
            extra = d / "cache_only.yaml"
            extra.write_text("generate:\n  cache_only: true\njudge_llm:\n  max_retries: 1\n")

            def run(*args):
                code = ("import sys, pdf2dataset.common as c, pdf2dataset.__main__ as m; from pathlib import Path; "
                        "c.CONFIG_DIR = m.CONFIG_DIR = Path(sys.argv.pop(1)); m.main()")
                return subprocess.run([sys.executable, "-c", code, str(self.config(d, profiles)), "batch", "--agent", "pathology", "--llm", "mock",
                                       "--judge-llm", "mock_judge", "--out-root", str(d / "out"), "--keep-going", *args], cwd=ROOT, capture_output=True, text=True)
            r = run("--stages", "extract,chunk,generate,validate,split")
            self.assertEqual(r.returncode, 0, r.stderr[-1500:])
            self.assertIn("0 failed", r.stderr)
            both = (d / "out/pathology/combined/train.jsonl").read_text()
            self.assertIn('"doc_id": "one"', both)
            # article "one" now has pairs from an older judge, and its new verdicts are missing
            src = d / "out/pathology/one"
            old = [json.loads(l) for l in open(src / "pairs.jsonl")]
            for f, rows in (("pairs.jsonl", [{**p, "judge": {"model": "old"}} for p in old]), ("judge_cache.jsonl", [])):
                (src / f).write_text("".join(json.dumps(x) + "\n" for x in rows))
            t = time.time()
            r = run("--stages", "validate", "--extra-config", str(extra))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("NOT_CHECKED: 1 of 2", r.stderr)
            self.assertLess(time.time() - t, 8, "it must not wait for a judge that is not running")
            r = run("--stages", "split")
            self.assertNotEqual(r.returncode, 0)
            self.assertEqual((d / "out/pathology/combined/train.jsonl").read_text(), both, "nothing may be combined")

    def config(self, d: Path, profiles: list) -> Path:
        import shutil
        c = d / "configs"
        if not c.exists():
            shutil.copytree(ROOT / "configs", c, ignore=shutil.ignore_patterns("sources"))
            (c / "sources").mkdir()
            for p in profiles:
                shutil.copy(p, c / "sources" / p.name)
            t = (c / "llm" / "mock.yaml").read_text()
            (c / "llm" / "mock_judge.yaml").write_text(t.replace("model: ", "model: judge-"))
        return c


if __name__ == "__main__":
    unittest.main()
