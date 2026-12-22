"""One client for any LLM.

Every serious open-model server (SGLang, vLLM, llama.cpp, Ollama, TGI) and most hosted
providers expose the same OpenAI-style endpoint: ``POST <base_url>/chat/completions``.
So this client needs only three settings to talk to any model:

    base_url   e.g. http://gpu-node:30000/v1  (SGLang serving Grok-1)
    model      the name the server expects, e.g. xai-org/grok-1
    api_key    usually blank for a local server; read from an env var otherwise

Provider ``hf_local`` needs no server either: it loads a Hugging Face model from a local
folder (``model``) on this machine's GPU and batches the parallel requests together.
Useful on a GPU node with no internet, e.g. BioMistral already on Pragya.

Provider ``mock`` needs no server at all. It returns well-formed pairs built from the
passage itself, so the whole pipeline can be tested offline before any GPU is booked.
"""
from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, field

try:                      # only needed to reach a model/OCR server over HTTP
    import requests
except ImportError:
    requests = None

from .common import log


@dataclass
class LLMConfig:
    provider: str = "openai_compatible"     # or "mock"
    base_url: str = "http://127.0.0.1:30000/v1"
    model: str = "xai-org/grok-1"
    api_key: str = ""
    temperature: float = 0.3
    max_tokens: int = 2048
    timeout_s: int = 600
    max_retries: int = 4
    extra_body: dict = field(default_factory=dict)   # passed through to the server
    batch_size: int = 32                             # hf_local only: prompts per GPU batch
    reply_prefix: str = ""                           # hf_local only: text the reply is started with

    @classmethod
    def from_dict(cls, d: dict) -> "LLMConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self.session = requests.Session() if requests and cfg.provider == "openai_compatible" else None

    def chat(self, system: str, user: str) -> str:
        """Send one system + user message; return the reply text.
        Retries with exponential backoff on network errors and 429/5xx replies."""
        if self.cfg.provider == "mock":
            return _mock_reply(user)
        if self.cfg.provider == "hf_local":
            return _HFBatcher.get(self.cfg).chat(system, user)
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        body = {"model": self.cfg.model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "temperature": self.cfg.temperature,
                "max_tokens": self.cfg.max_tokens,
                **self.cfg.extra_body}
        delay = 2.0
        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                r = self.session.post(url, json=body, headers=headers, timeout=self.cfg.timeout_s)
                if r.status_code == 200:
                    return r.json()["choices"][0]["message"]["content"] or ""
                if r.status_code not in (408, 429) and r.status_code < 500:
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")   # not worth retrying
                log.warning("LLM HTTP %s (attempt %d)", r.status_code, attempt)
            except requests.RequestException as e:
                log.warning("LLM request failed (attempt %d): %s", attempt, e)
            time.sleep(delay + random.random())
            delay *= 2
        raise LLMError(f"gave up after {self.cfg.max_retries} attempts")


def extract_json(text: str):
    """Pull the first JSON array or object out of a model reply.
    Models often wrap JSON in ```json fences or add a sentence before it."""
    text = re.sub(r"```(?:json)?", "", text)
    for opener, closer in (("[", "]"), ("{", "}")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found in model reply")


# --- offline mock ---------------------------------------------------------------
def _mock_reply(user: str) -> str:
    """Return pairs built from passage sentences, lightly reworded (a filler word every
    few words) so they pass the grounding checks and the no-copying check."""
    if user.startswith("PASSAGE:"):                   # a judge request (judge.py): approve it
        return json.dumps({k: True for k in ("correct", "supported", "standalone", "useful", "approve")})
    m = re.search(r"<passage>\s*(.*?)\s*</passage>", user, re.S)
    passage = m.group(1) if m else user
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if len(s.split()) > 6]
    types = re.findall(r"^- (\w+):", user, re.M) or ["explanation"]
    pairs = []
    for i, s in enumerate(sentences[: len(types)]):
        pairs.append({"type": types[i], "question": f"According to the text, what is stated about: "
                      f"{' '.join(s.split()[:6])}...?", "answer": _reword(s)})
    return json.dumps(pairs)


def _reword(sentence: str, every: int = 6) -> str:
    w = sentence.split()
    return " ".join(x + (" indeed" if (i + 1) % every == 0 else "") for i, x in enumerate(w))


# --- local Hugging Face model, batched -------------------------------------------
class _HFBatcher:
    """Loads one local model and serves chat() calls from many threads by running them
    through the GPU in batches (much faster than one prompt at a time)."""
    _insts: dict = {}               # one per model: the writer and the judge may both be local
    _lock = __import__("threading").Lock()

    @classmethod
    def get(cls, cfg: "LLMConfig") -> "_HFBatcher":
        with cls._lock:
            if cfg.model not in cls._insts:
                cls._insts[cfg.model] = cls(cfg)
            return cls._insts[cfg.model]

    def __init__(self, cfg: "LLMConfig"):
        import queue, threading, os
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.cfg, self.torch = cfg, torch
        path = os.path.expanduser(cfg.model)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"use_kernels": False}                   # transformers 5.x: no hub kernels offline
        try:
            self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda", **kw)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")
        self.model.eval()
        log.info("hf_local: loaded %s", path)
        self.q = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()

    def _format(self, system: str, user: str) -> str:
        msgs = [{"role": "user", "content": f"{system}\n\n{user}"}]   # Mistral templates have no system role
        try:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            text = f"[INST] {system}\n\n{user} [/INST]"
        return text + self.cfg.reply_prefix

    def chat(self, system: str, user: str) -> str:
        from concurrent.futures import Future
        fut = Future()
        self.q.put((self._format(system, user), fut))
        return self.cfg.reply_prefix + fut.result()

    def _loop(self):
        import queue as _q
        while True:
            batch = [self.q.get()]
            try:
                while len(batch) < self.cfg.batch_size:
                    batch.append(self.q.get(timeout=1.0))
            except _q.Empty:
                pass
            prompts, futs = zip(*batch)
            try:
                enc = self.tok(list(prompts), return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                with self.torch.no_grad():
                    out = self.model.generate(**enc, max_new_tokens=self.cfg.max_tokens, do_sample=True,
                                              temperature=max(self.cfg.temperature, 0.01), top_p=0.9,
                                              pad_token_id=self.tok.pad_token_id)
                texts = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                for f, t in zip(futs, texts):
                    f.set_result(t)
            except Exception as e:
                for f in futs:
                    f.set_exception(e)
