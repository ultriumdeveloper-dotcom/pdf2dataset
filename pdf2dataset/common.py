"""Helpers shared by every stage: logging, JSONL files, hashing and config loading.

Config loading is the part that makes the pipeline generic. One run's settings are
built from four YAML layers, each overriding the one before it, key by key:

    configs/defaults.yaml          shared pipeline settings and safety checks
    configs/llm/<llm>.yaml         which LLM writes the pairs (local Grok-1, xAI API, mock)
    configs/agents/<agent>.yaml    what one agent must learn (pair types, rules, prompt)
    configs/sources/<doc>.yaml     one PDF (path, licence, page range, clean-up)

So nothing about a particular agent or book lives in the Python code.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml

# One logger for the whole package; stages call log.info(...) to report progress.
log = logging.getLogger("pdf2dataset")

# configs/ folder that ships next to the package (…/pdf2dataset/configs)
CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def setup_logging(verbose: bool = False) -> None:
    """Print timestamped progress lines; --verbose adds debug detail."""
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")


# ---------------------------------------------------------------------------------
# JSONL: one JSON object per line. Every stage reads and writes this format, so any
# intermediate file can be opened in a text editor or loaded with pandas.
# ---------------------------------------------------------------------------------
def read_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield one dict per non-empty line of a JSONL file."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    """Write rows to a JSONL file and return how many were written.

    Writes to "<file>.tmp" first and renames at the end, so a crash half-way never
    leaves a truncated file that a later stage would silently read."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


# ---------------------------------------------------------------------------------
# Hashing: fingerprints written to manifest.json so a dataset can be proven unchanged.
# ---------------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file, read in 1 MB blocks (safe for multi-GB PDFs)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------------
def _read_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _get(d: dict, dotted: str):
    for k in dotted.split("."):
        d = d.get(k) if isinstance(d, dict) else None
    return d


def deep_merge(base: dict, over: dict, append_keys: set[str], _path: str = "") -> dict:
    """Return base updated by over. Nested dicts merge key by key; other values are
    replaced, except lists named in append_keys (e.g. banned_patterns), which are
    added to, so an agent can add safety rules without dropping the shared ones."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        p = f"{_path}.{k}" if _path else k
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v, append_keys, p)
        elif p in append_keys and isinstance(v, list) and isinstance(out.get(k), list):
            out[k] = out[k] + [x for x in v if x not in out[k]]
        else:
            out[k] = copy.deepcopy(v)
    return out


def _expand_env(v: Any) -> Any:
    """Replace ${VAR} with the environment value, so API keys stay out of files."""
    if isinstance(v, str):
        return os.path.expandvars(v)
    if isinstance(v, dict):
        return {k: _expand_env(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand_env(x) for x in v]
    return v


def _resolve(kind: str, name_or_path: str) -> Path:
    """Accept either a bare name ("pathology") or a path to a YAML file."""
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p
    p = CONFIG_DIR / kind / f"{name_or_path}.yaml"
    if not p.exists():
        options = sorted(x.stem for x in (CONFIG_DIR / kind).glob("*.yaml") if not x.stem.startswith("_"))
        raise SystemExit(f"no {kind} config '{name_or_path}'. Available: {', '.join(options)}")
    return p


def build_config(source: str, llm: str, agent: str | None = None,
                 extra: list[str] | None = None) -> dict[str, Any]:
    """Build one run's config from the four layers (see module docstring).

    source : name in configs/sources/ or path to a source YAML (gives the PDF and agent)
    llm    : name in configs/llm/ or path (grok1_local, xai_api, mock, ...)
    agent  : override the agent named inside the source file (rarely needed)
    extra  : more YAML files to merge last (e.g. a one-off experiment)
    """
    src = _read_yaml(_resolve("sources", source))
    agent = agent or src.get("agent")
    if not agent:
        raise SystemExit(f"source '{source}' does not say which agent it is for (agent: ...)")
    layers = [CONFIG_DIR / "defaults.yaml", _resolve("llm", llm), _resolve("agents", agent)]
    layers += [Path(x) for x in (extra or [])]

    cfg: dict = {}
    append = set(_read_yaml(layers[0]).get("append", []))
    for layer in layers:
        cfg = deep_merge(cfg, _read_yaml(layer), append)
    cfg = deep_merge(cfg, src, append)
    cfg["agent_profile"] = agent
    cfg["config_layers"] = [str(x) for x in layers] + [str(_resolve("sources", source))]
    cfg = _expand_env(cfg)
    check_config(cfg)
    return cfg


def check_config(cfg: dict) -> None:
    """Stop early, with a plain message, on settings that would waste a long run."""
    problems = []
    if not cfg.get("doc_id"):
        problems.append("doc_id is missing in the source file")
    if not str(_get(cfg, "source.licence") or "").strip():
        problems.append("source.licence is blank: record the licence status before using a PDF")
    if not _get(cfg, "generate.pair_types"):
        problems.append("generate.pair_types is empty in the agent profile")
    key = str(_get(cfg, "llm.api_key") or "")
    if key.startswith("${"):
        problems.append(f"llm.api_key: environment variable {key} is not set")
    if problems:
        raise SystemExit("config problems:\n  - " + "\n  - ".join(problems))
