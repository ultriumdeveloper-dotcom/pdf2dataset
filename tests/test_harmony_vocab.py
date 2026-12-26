"""gpt-oss must start on a GPU node without internet: its vocabulary file is made from the model's own tokenizer."""
import base64
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import harmony_vocab as hv  # noqa: E402

TOKENIZER = {"model": {"vocab": {"!": 0, "\u0120kid": 1, "\u00c3\u00a9": 2, "\u010a": 3, "<|start|>": 4}},       # "!", " kid", "e acute", newline
             "added_tokens": [{"id": 4, "content": "<|start|>"}]}
WANT = b"".join(base64.b64encode(t) + b" %d\n" % i for i, t in enumerate([b"!", b" kid", "\u00e9".encode(), b"\n"]))


class HarmonyVocab(unittest.TestCase):
    def test_every_byte_has_one_character(self):
        t = hv.char_to_byte()
        self.assertEqual(sorted(t.values()), list(range(256)))

    def test_file_is_made_once_and_checked(self):
        with tempfile.TemporaryDirectory() as d:
            model, out = Path(d) / "model", Path(d) / "a" / "cache"
            model.mkdir(); (model / "tokenizer.json").write_text(json.dumps(TOKENIZER), encoding="utf-8")
            sha = hashlib.sha256(WANT).hexdigest()
            f = hv.make(model, out, sha)
            self.assertEqual(f.read_bytes(), WANT)                       # special tokens stay out, bytes are right
            (model / "tokenizer.json").unlink()
            self.assertEqual(hv.make(model, out, sha), f)                # already there: the model isn't read again
            self.assertEqual([p.name for p in out.iterdir()], [hv.NAME])  # no half-written file left behind

    def test_another_vocabulary_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "tokenizer.json").write_text(json.dumps(TOKENIZER), encoding="utf-8")
            with self.assertRaises(SystemExit):
                hv.make(d, Path(d) / "cache")                            # not OpenAI's checksum
            self.assertFalse((Path(d) / "cache").exists())

    def test_the_server_script_uses_it(self):
        s = (ROOT / "hpc" / "serve.sh").read_text(encoding="utf-8")
        self.assertLess(s.index("harmony_vocab.py"), s.index('vllm serve "$dir"'))


if __name__ == "__main__":
    unittest.main()
