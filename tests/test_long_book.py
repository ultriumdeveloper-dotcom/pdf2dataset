"""A long book is one slice of the pair check. It must get more parallel requests than a slice of short
articles, and two long books must go to different jobs. Otherwise the check outlasts the job's time limit."""
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pdf2dataset.__main__ import MOST_JUDGE_REQUESTS, judge_requests  # noqa: E402

YES = json.dumps({"correct": True, "supported": True, "standalone": True, "useful": True, "approve": True})


class Judge(ThreadingHTTPServer):
    """Says yes to everything after a short wait, and remembers how many requests were open at once."""
    request_queue_size = 256
    daemon_threads = True

    def __init__(self):
        self.lock, self.now, self.peak, self.total = threading.Lock(), 0, 0, 0
        super().__init__(("127.0.0.1", 0), Reply)


class Reply(BaseHTTPRequestHandler):
    def do_POST(self):
        s = self.server
        self.rfile.read(int(self.headers["Content-Length"]))
        with s.lock:
            s.now += 1; s.total += 1; s.peak = max(s.peak, s.now)
        time.sleep(0.05)
        with s.lock:
            s.now -= 1
        body = json.dumps({"choices": [{"message": {"content": YES}, "finish_reason": "stop"}]}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, *a): pass


def text(words: str, paragraphs: int) -> str:
    return "\n\n".join(f"## Part {k} of {words}\n\n" + " ".join(
        f"{words} marker{k}x{i} rises when filtration{k}y{i} falls and salt{k}z{i} is kept back in illness." for i in range(20))
        for k in range(paragraphs))


class LongBook(unittest.TestCase):
    def test_the_rule(self):
        self.assertEqual(judge_requests(4, 1.0), 4)                      # an average slice: as before
        self.assertEqual(judge_requests(4, 0.2), 4)                      # a light slice is never slowed down
        self.assertEqual(judge_requests(4, 3.2), 13)                     # a book with 3.2 times the usual pairs
        self.assertEqual(judge_requests(4, 18.4), MOST_JUDGE_REQUESTS)   # one long book among short articles
        self.assertEqual(judge_requests(64, 2.0), 64)                    # a higher setting of one's own is kept

    def test_every_slice_goes_to_one_job_and_books_are_spread(self):
        script = (ROOT / "hpc" / "validate.pbs").read_text(encoding="utf-8")
        rule = re.search(r'--shard "\$\(\((.+?)\)\)/\$\(\(NSHARD \* SUB\)\)"', script).group(1)
        for jobs in (1, 2, 4):
            got = {job: [eval(rule, {}, {"k": k, "NSHARD": jobs, "SHARD": job, "SUB": 12}) for k in range(12)] for job in range(jobs)}
            self.assertEqual(sorted(x for xs in got.values() for x in xs), list(range(12 * jobs)))
            self.assertEqual([got[j][0] for j in range(jobs)], list(range(jobs)))    # the longest sources: one per job

    def test_the_book_slice_sends_more_requests(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); cfg = d / "configs"
            shutil.copytree(ROOT / "configs", cfg, ignore=shutil.ignore_patterns("sources")); (cfg / "sources").mkdir()
            for name, parts in (("book", 24), ("article1", 1), ("article2", 1), ("article3", 1)):
                t = text(name, parts); (d / f"{name}.txt").write_text(t)
                (cfg / "sources" / f"{name}.yaml").write_text(
                    f"doc_id: {name}\nagent: pathology\npdf: {d / (name + '.txt')}\nsource: {{title: t, publisher: p, rights: open, "
                    f"licence: CC BY, sha256: {hashlib.sha256(t.encode()).hexdigest()}}}\nextract: {{mode: text, min_text_chars: 0}}\n")

            def run(*args):
                code = ("import sys, pdf2dataset.common as c, pdf2dataset.__main__ as m; from pathlib import Path; "
                        "c.CONFIG_DIR = m.CONFIG_DIR = Path(sys.argv.pop(1)); m.main()")
                r = subprocess.run([sys.executable, "-c", code, str(cfg), "batch", "--agent", "pathology", "--llm", "mock",
                                    "--out-root", str(d / "out"), *args], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr[-1500:])
            run("--stages", "extract,chunk,generate")
            peak = {}
            for i in (0, 1):                                             # slice 0 holds the book, slice 1 an article
                judge = Judge(); threading.Thread(target=judge.serve_forever, daemon=True).start()
                extra = d / "extra.yaml"
                extra.write_text(f"judge_llm:\n  base_url: http://127.0.0.1:{judge.server_port}/v1\nvalidate:\n  judge_concurrency: 4\n")
                run("--stages", "validate", "--judge-llm", "baichuan_m2_32b_local", "--shard", f"{i}/4", "--extra-config", str(extra))
                judge.shutdown(); judge.server_close()
                peak[i] = judge.peak
                self.assertGreater(judge.total, 0)
            self.assertGreaterEqual(peak[0], 10, "the book must not be checked 4 pairs at a time")
            self.assertLessEqual(peak[0], MOST_JUDGE_REQUESTS)
            self.assertLessEqual(peak[1], 4, "an article keeps the usual number")
            self.assertTrue((d / "out/pathology/book/pairs.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
