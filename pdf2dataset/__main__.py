"""pdf2dataset command line.

One PDF (all five stages):
    python -m pdf2dataset run --source robbins_review_4e --llm grok1_local

One stage at a time (e.g. after editing the prompt, redo only the later stages):
    python -m pdf2dataset generate --source robbins_review_4e --llm grok1_local
    python -m pdf2dataset validate --source robbins_review_4e --llm grok1_local
    python -m pdf2dataset split    --source robbins_review_4e --llm grok1_local

Every PDF of one agent, or of every agent, then one combined dataset per agent:
    python -m pdf2dataset batch --llm grok1_local --agent pathology
    python -m pdf2dataset batch --llm grok1_local                 # all sources

Dry run without any model (checks every stage in seconds):
    python -m pdf2dataset run --source robbins_review_4e --llm mock --max-passages 20

Outputs go to  <out-root>/<agent>/<doc_id>/  (default out-root: ./datasets), and
the batch command also writes  <out-root>/<agent>/combined/{train,test}.jsonl.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .chunk import chunk
from .common import CONFIG_DIR, _read_yaml, build_config, log, read_jsonl, setup_logging, sha256_file, write_jsonl
from .extract import extract
from .generate import generate
from .split import split
from .validate import validate

STAGES = ["extract", "chunk", "generate", "validate", "split"]

# Fixed file names inside each PDF's output folder. Each stage reads the previous
# stage's file, so any stage can be re-run on its own.
FILES = {"pages": "pages.jsonl", "passages": "passages.jsonl", "raw": "raw_pairs.jsonl",
         "pairs": "pairs.jsonl", "rejected": "rejected.jsonl", "train": "train.jsonl",
         "test": "test.jsonl", "manifest": "manifest.json", "summary": "stage_summaries.json"}


def run_source(source: str, args, stages: list[str]) -> Path:
    """Run the given stages for one source profile. Returns its output folder."""
    cfg = build_config(source, args.llm, args.agent, args.extra_config)
    if args.max_passages:
        cfg["generate"]["max_passages"] = args.max_passages
    out = Path(args.out_root) / cfg["agent_profile"] / cfg["doc_id"]
    out.mkdir(parents=True, exist_ok=True)
    f = {k: out / v for k, v in FILES.items()}
    # Counts from earlier stages are kept so the final manifest has all of them.
    summaries = json.loads(f["summary"].read_text()) if f["summary"].exists() else {}
    log.info("=== %s  (agent %s, llm %s) -> %s", cfg["doc_id"], cfg["agent_profile"], cfg["llm"]["model"], out)

    for stage in stages:
        if stage == "extract":
            pdf = Path(str(cfg.get("pdf", ""))).expanduser()
            if not pdf.is_file():
                raise SystemExit(f"PDF not found: {pdf}  (set 'pdf:' in the source file)")
            summaries["extract"] = extract(str(pdf), f["pages"], cfg)
        elif stage == "chunk":
            summaries["chunk"] = chunk(f["pages"], f["passages"], cfg)
        elif stage == "generate":
            summaries["generate"] = generate(f["passages"], f["raw"], cfg)
        elif stage == "validate":
            summaries["validate"] = validate(f["raw"], f["passages"], f["pairs"], f["rejected"], cfg)
        elif stage == "split":
            summaries["split"] = split(f["pairs"], f["train"], f["test"], f["manifest"], cfg, summaries)
        f["summary"].write_text(json.dumps(summaries, indent=2))
    return out


def combine(agent_dir: Path) -> None:
    """Join every source's train/test of one agent into combined/{train,test}.jsonl.
    Each source was already split by passage, so the combined sets never overlap."""
    srcs = sorted(d for d in agent_dir.iterdir() if d.is_dir() and d.name != "combined" and (d / "train.jsonl").exists())
    if not srcs:
        return
    out = agent_dir / "combined"
    index = {}
    for part in ("train", "test"):
        n = write_jsonl(out / f"{part}.jsonl", (r for d in srcs for r in read_jsonl(d / f"{part}.jsonl")))
        index[part] = {"pairs": n, "sha256": sha256_file(out / f"{part}.jsonl")}
    index["sources"] = [d.name for d in srcs]
    (out / "manifest.json").write_text(json.dumps(index, indent=2))
    log.info("combined %s: %s", agent_dir.name, {k: v["pairs"] for k, v in index.items() if k != "sources"})


def main() -> None:
    ap = argparse.ArgumentParser(prog="pdf2dataset", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=STAGES + ["run", "batch"])
    ap.add_argument("--source", help="source profile name in configs/sources/ (or a path)")
    ap.add_argument("--llm", default="grok1_local", help="LLM profile in configs/llm/ (default grok1_local)")
    ap.add_argument("--agent", help="run: override the source's agent. batch: only this agent's sources")
    ap.add_argument("--out-root", default="datasets", help="root output folder (default ./datasets)")
    ap.add_argument("--extra-config", nargs="*", default=[], help="more YAML files merged last")
    ap.add_argument("--max-passages", type=int, help="trial: only the first N passages per PDF")
    ap.add_argument("--keep-going", action="store_true", help="batch: continue if one PDF fails")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    setup_logging(a.verbose)

    if a.command != "batch":
        if not a.source:
            ap.error("--source is required")
        run_source(a.source, a, STAGES if a.command == "run" else [a.command])
        return

    # batch: every configs/sources/*.yaml (skipping "_template"-style files),
    # optionally only those whose agent matches --agent
    sources = [p for p in sorted((CONFIG_DIR / "sources").glob("*.yaml")) if not p.stem.startswith("_")]
    if a.agent:
        sources = [p for p in sources if _read_yaml(p).get("agent") == a.agent]
    if not sources:
        raise SystemExit("no source profiles matched")
    agent_filter, a.agent = a.agent, None          # each source uses its own agent
    failed, agents = [], set()
    for p in sources:
        try:
            out = run_source(str(p), a, STAGES)
            agents.add(out.parent)
        except (Exception, SystemExit) as e:
            if not a.keep_going:
                raise
            log.error("FAILED %s: %s", p.stem, e)
            failed.append(p.stem)
    for d in sorted(agents):
        combine(d)
    log.info("batch done: %d sources, %d failed %s", len(sources), len(failed), failed or "")


if __name__ == "__main__":
    main()
