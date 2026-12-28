"""Make gpt-oss's vocabulary file (o200k_base.tiktoken) from the model's own tokenizer.json.

vLLM 0.11 downloads this file when it starts gpt-oss. GPU nodes have no internet, so the server stops with
"HarmonyError: error downloading or loading vocab file". The downloaded model already holds the same
vocabulary, so it is written out once here and compared with the checksum tiktoken publishes for it.
hpc/serve.sh runs this by itself; only the standard library is needed.

    python tools/harmony_vocab.py ~/flash/models/gpt-oss-120b ~/flash/.cache/tiktoken
    export TIKTOKEN_ENCODINGS_BASE=~/flash/.cache/tiktoken
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
from pathlib import Path

NAME = "o200k_base.tiktoken"
SHA256 = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"   # tiktoken_ext/openai_public.py


def char_to_byte() -> dict[str, int]:
    """tokenizer.json writes every byte as one printable character (the GPT-2 table). This is the way back."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [b for b in range(256) if b not in printable]
    return {**{chr(b): b for b in printable}, **{chr(256 + i): b for i, b in enumerate(others)}}


def vocab_bytes(tokenizer: dict) -> bytes:
    """The .tiktoken format: one line per token, base64(token) and its number."""
    back = char_to_byte()
    special = {t["id"] for t in tokenizer.get("added_tokens", [])}
    tokens = sorted((i, t) for t, i in tokenizer["model"]["vocab"].items() if i not in special)
    return b"".join(base64.b64encode(bytes(back[c] for c in t)) + b" %d\n" % i for i, t in tokens)


def make(model_dir: str | Path, out_dir: str | Path, sha256: str = SHA256) -> Path:
    out = Path(out_dir).expanduser() / NAME
    if out.is_file() and hashlib.sha256(out.read_bytes()).hexdigest() == sha256:
        return out
    data = vocab_bytes(json.loads((Path(model_dir).expanduser() / "tokenizer.json").read_text(encoding="utf-8")))
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise SystemExit(f"{model_dir}: its vocabulary isn't {NAME} (sha256 {got[:16]}, expected {sha256[:16]})")
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f"{NAME}.{os.getpid()}.part")          # two jobs may start together: swap in a whole file
    part.write_bytes(data)
    part.replace(out)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python tools/harmony_vocab.py <model folder> <output folder>")
    print(make(sys.argv[1], sys.argv[2]))
