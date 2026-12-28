"""pdf2dataset command line.

One PDF (all five stages):
    python -m pdf2dataset run --source robbins_review_4e --llm qwen3_32b_local

One stage at a time (e.g. after editing the prompt, redo only the later stages):
    python -m pdf2dataset generate --source robbins_review_4e --llm qwen3_32b_local
    python -m pdf2dataset validate --source robbins_review_4e --llm qwen3_32b_local \\
        --judge-llm baichuan_m2_32b_local          # a different model checks the pairs
    python -m pdf2dataset split    --source robbins_review_4e --llm qwen3_32b_local

Every PDF of one agent, or of every agent, then one combined dataset per agent:
    python -m pdf2dataset batch --llm qwen3_32b_local --agent pathology
    python -m pdf2dataset batch --llm qwen3_32b_local                 # all sources

Collect openly licensed (CC BY / CC0) articles for an agent, with their register rows:
    python -m pdf2dataset collect --agent pathology --query 'TITLE:"pathogenesis"' --max 400 \\
        --out-dir ~/flash/open_corpus/pathology

Several GPU jobs at once (each takes every N-th source), then one cheap finishing run:
    python -m pdf2dataset batch --agent pathology --stages generate --shard 0/4   # ... 1/4, 2/4, 3/4
    python -m pdf2dataset batch --agent pathology --keep-going                   # replies are cached

Dry run without any model (checks every stage in seconds):
    python -m pdf2dataset run --source robbins_review_4e --llm mock --max-passages 20

Outputs go to  <out-root>/<agent>/<doc_id>/  (default out-root: ./datasets), and
the batch command also writes  <out-root>/<agent>/combined/train.jsonl.
Test sets are written read-only to  <out-root>/_locked_test/<agent>/...  : give
training jobs only the <out-root>/<agent>/ folder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .chunk import chunk
from .common import CONFIG_DIR, _read_yaml, build_config, log, read_jsonl, setup_logging, sha256_file, write_jsonl
from .extract import extract
from .generate import generate
from .judge import NotChecked, judge
from .overlap import remove_overlap
from .split import split
from .validate import validate

STAGES = ["extract", "chunk", "generate", "validate", "split"]

# Fixed file names inside each PDF's output folder. Each stage reads the previous
# stage's file, so any stage can be re-run on its own.
FILES = {"pages": "pages.jsonl", "passages": "passages.jsonl", "raw": "raw_pairs.jsonl",
         "rules_ok": "pairs_rules_ok.jsonl",
         "pairs": "pairs.jsonl", "rejected": "rejected.jsonl", "train": "train.jsonl",
         "test": "test.jsonl", "manifest": "manifest.json", "summary": "stage_summaries.json"}


def run_source(source: str, args, stages: list[str]) -> Path:
    """Run the given stages for one source profile. Returns its output folder."""
    cfg = build_config(source, args.llm, args.agent, args.extra_config,
                       args.judge_llm if args.judge_llm != "none" else None)
    if args.max_passages:
        cfg["generate"]["max_passages"] = args.max_passages
    v = cfg.setdefault("validate", {})
    v["judge_concurrency"] = judge_requests(int(v.get("judge_concurrency", 8)), getattr(args, "pair_share", 1.0))
    out = Path(args.out_root) / cfg["agent_profile"] / cfg["doc_id"]
    out.mkdir(parents=True, exist_ok=True)
    f = {k: out / v for k, v in FILES.items()}
    # Test sets live in a separate folder that training jobs are not given
    # (IIT Delhi Data List: "test sets sit in a folder training jobs cannot read").
    f["test"] = locked_dir(args.out_root, cfg["agent_profile"]) / cfg["doc_id"] / FILES["test"]
    # Counts from earlier stages are kept so the final manifest has all of them.
    summaries = json.loads(f["summary"].read_text()) if f["summary"].exists() else {}
    log.info("=== %s  (agent %s, llm %s) -> %s", cfg["doc_id"], cfg["agent_profile"], cfg["llm"]["model"], out)

    for stage in stages:
        if stage == "extract":
            pdf = Path(str(cfg.get("pdf", ""))).expanduser()
            if not pdf.is_file():
                raise SystemExit(f"PDF not found: {pdf}  (set 'pdf:' in the source file)")
            # The file must be the exact one recorded in the approved data list.
            if sha256_file(pdf) != str(cfg["source"]["sha256"]).lower():
                raise SystemExit(f"{pdf.name}: SHA-256 does not match source.sha256 in the approved data list")
            if f["pages"].exists() and summaries.get("extract", {}).get("pdf_sha256") == cfg["source"]["sha256"]:
                log.info("extract: already done for this exact file, skipped")
                continue
            summaries["extract"] = extract(str(pdf), f["pages"], cfg)
        elif stage == "chunk":
            if f["passages"].exists() and f["passages"].stat().st_mtime >= f["pages"].stat().st_mtime:
                log.info("chunk: passages are newer than pages, skipped")
                continue
            summaries["chunk"] = chunk(f["pages"], f["passages"], cfg)
        elif stage == "generate":
            summaries["generate"] = generate(f["passages"], f["raw"], cfg)
        elif stage == "validate":
            was = summaries.get("validate", {}).get("judge", {}).get("judge_model")
            if was and not args.judge_llm:
                raise SystemExit(f"{cfg['doc_id']}: these pairs were checked by {was}; validating without a judge "
                                 "would undo that. Give --judge-llm again (verdicts are cached), "
                                 "or --judge-llm none to drop the check")
            if cfg.get("judge_llm"):
                # Judged from a separate file, so pairs.jsonl never holds unjudged pairs.
                rules = validate(f["raw"], f["passages"], f["rules_ok"], f["rejected"], cfg)
                summaries["validate"] = {**rules, "judge": judge(f["rules_ok"], f["passages"], f["pairs"],
                                                                 f["rejected"], cfg)}
            else:
                summaries["validate"] = validate(f["raw"], f["passages"], f["pairs"], f["rejected"], cfg)
        elif stage == "split":
            want = cfg.get("judge_llm", {}).get("model")
            if want and f["raw"].exists() and (not f["pairs"].exists() or any(
                    (p.get("judge") or {}).get("model") != want for p in read_jsonl(f["pairs"]))):
                raise NotChecked(f"{cfg['doc_id']}: pairs.jsonl was not checked by {want}; run validate first")
            if f["test"].exists():
                f["test"].chmod(0o644)                   # unlock only to rewrite it
            summaries["split"] = split(f["pairs"], f["train"], f["test"], f["manifest"], cfg, summaries)
            f["test"].chmod(0o444)                       # read-only
        f["summary"].write_text(json.dumps(summaries, indent=2))
    return out


MOST_JUDGE_REQUESTS = 48     # what hpc/validate.pbs sends in all (12 slices x 4); more only wait in the server's queue


def judge_requests(usual: int, share: float) -> int:
    """How many pairs this slice has checked at once. share: its number of pairs against an average slice.
    A long book is one slice of its own. With the usual 4 requests it keeps running for hours after the
    articles are done, on a GPU that could check 30 pairs at once, and the job reaches its time limit."""
    return max(usual, min(MOST_JUDGE_REQUESTS, round(usual * share)))


def locked_dir(out_root: str, agent: str) -> Path:
    """<out-root>/_locked_test/<agent>/ : point training jobs only at <out-root>/<agent>/."""
    return Path(out_root) / "_locked_test" / agent


def combine(agent_dir: Path, overlap: dict | None = None) -> None:
    """Join every source's train/test of one agent into combined/{train,test}.jsonl.
    Each source was split on its own, so a training pair of one source can still ask the same
    as a test pair of another: those training pairs are removed here."""
    srcs = sorted(d for d in agent_dir.iterdir() if d.is_dir() and d.name != "combined" and (d / "train.jsonl").exists())
    if not srcs:
        return
    locked = locked_dir(str(agent_dir.parent), agent_dir.name)
    paths = {"train": agent_dir / "combined" / "train.jsonl", "test": locked / "combined" / "test.jsonl"}
    rows, index = {}, {}
    for part in paths:
        files = [d / "train.jsonl" if part == "train" else locked / d.name / "test.jsonl" for d in srcs]
        rows[part] = [r for p in files if p.exists() for r in read_jsonl(p)]
    rows["train"], removed = remove_overlap(rows["train"], rows["test"], overlap)
    for part, dest in paths.items():
        if dest.exists():
            dest.chmod(0o644)
        n = write_jsonl(dest, rows[part])
        index[part] = {"pairs": n, "path": str(dest), "sha256": sha256_file(dest)}
    # The report quotes test questions, so it is kept beside the locked test.
    write_jsonl(paths["test"].with_name("removed_from_train.jsonl"), removed)
    index["train"]["removed_as_test_overlap"] = len(removed)
    paths["test"].chmod(0o444)
    out = agent_dir / "combined"
    index["sources"] = [d.name for d in srcs]
    (out / "manifest.json").write_text(json.dumps(index, indent=2))
    log.info("combined %s: %s", agent_dir.name, {k: v["pairs"] for k, v in index.items() if k != "sources"})


def main() -> None:
    ap = argparse.ArgumentParser(prog="pdf2dataset", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=STAGES + ["run", "batch", "collect"])
    ap.add_argument("--query", help="collect: Europe PMC search query")
    ap.add_argument("--max", type=int, default=200, help="collect: most articles to fetch (default 200)")
    ap.add_argument("--out-dir", help="collect: folder for the article texts and approved_data_list.csv")
    ap.add_argument("--backend", default="europepmc", choices=["europepmc", "ncbi"], help="collect: search service")
    ap.add_argument("--source", help="source profile name in configs/sources/ (or a path)")
    ap.add_argument("--llm", default="qwen3_32b_local",
                    help="LLM profile in configs/llm/ (default qwen3_32b_local, as the IIT Data List names)")
    ap.add_argument("--judge-llm", help="validate: LLM profile that checks the pairs; use a different model from "
                                        "--llm (e.g. baichuan_m2_32b_local). Default: rule checks only")
    ap.add_argument("--agent", help="run: override the source's agent. batch: only this agent's sources")
    ap.add_argument("--out-root", default="datasets", help="root output folder (default ./datasets)")
    ap.add_argument("--extra-config", nargs="*", default=[], help="more YAML files merged last")
    ap.add_argument("--max-passages", type=int, help="trial: only the first N passages per PDF")
    ap.add_argument("--keep-going", action="store_true", help="batch: continue if one PDF fails")
    ap.add_argument("--list-sources", action="store_true", help="batch: print this shard's doc ids and stop")
    ap.add_argument("--stages", help="run or batch: only these stages, comma-separated (default: all five)")
    ap.add_argument("--shard", help="batch: 'i/N' = only every N-th source starting at i (0-based), "
                                    "so N GPU jobs can generate in parallel; run once more without it to finish")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    setup_logging(a.verbose)

    if a.command == "collect":
        if not (a.query and a.agent and a.out_dir):
            ap.error("collect needs --query, --agent and --out-dir")
        from .collect import collect
        collect(a.query, a.agent, a.out_dir, a.max, backend=a.backend)
        return

    if a.command != "batch":
        if not a.source:
            ap.error("--source is required")
        run_source(a.source, a, (a.stages.split(",") if a.stages else STAGES) if a.command == "run" else [a.command])
        return

    # batch: every configs/sources/*.yaml (skipping "_template"-style files),
    # optionally only those whose agent matches --agent
    sources = [p for p in sorted((CONFIG_DIR / "sources").glob("*.yaml")) if not p.stem.startswith("_")]
    if a.agent:
        sources = [p for p in sources if _read_yaml(p).get("agent") == a.agent]
    if not sources:
        raise SystemExit("no source profiles matched")
    if a.shard:
        # Balance shards by passage count (biggest sources first, each to the lightest shard),
        # so one large book does not make one GPU job finish long after the others.
        i, n = (int(x) for x in a.shard.split("/"))
        def size(p, file="passages"):
            src = _read_yaml(p)
            f = Path(a.out_root) / (a.agent or src.get("agent", "")) / src.get("doc_id", p.stem) / FILES[file]
            return sum(1 for _ in open(f, encoding="utf-8")) if f.exists() else 1
        load, mine = [0] * n, []
        for p in sorted(sources, key=lambda p: (-size(p), p.name)):
            k = load.index(min(load))
            load[k] += size(p)
            if k == i:
                mine.append(p)
        pairs = {p: size(p, "raw") for p in sources}
        a.pair_share = sum(pairs[p] for p in mine) * n / max(1, sum(pairs.values()))     # 1.0 = an average slice
        sources = mine
        log.info("shard %d/%d: %d sources, %d passages (all shards: %s)", i, n, len(sources), load[i], load)
    if a.list_sources:
        print(" ".join(_read_yaml(p).get("doc_id", p.stem) for p in sources))
        return
    stages = a.stages.split(",") if a.stages else STAGES
    agent_filter, a.agent = a.agent, None          # each source uses its own agent
    failed, unchecked, agents = [], [], set()
    for p in sources:
        try:
            out = run_source(str(p), a, stages)
            agents.add(out.parent)
        except (Exception, SystemExit) as e:
            if not a.keep_going:
                raise
            log.error("FAILED %s: %s", p.stem, e)
            failed.append(p.stem)
            if isinstance(e, NotChecked):
                unchecked.append(p.stem)
    if "split" in stages and not a.shard and not unchecked:
        overlap = _read_yaml(CONFIG_DIR / "defaults.yaml")["split"]["overlap"]
        for x in a.extra_config:
            overlap.update((_read_yaml(x).get("split") or {}).get("overlap") or {})
        for d in sorted(agents):
            combine(d, overlap)
    log.info("batch done: %d sources, %d failed %s", len(sources), len(failed), failed or "")
    if unchecked:
        # Stop here, with an error status. Otherwise the next step would join these sources' OLD training files
        # (made before this judge was used) with the new ones, and nobody would notice.
        raise SystemExit(f"NOT_CHECKED: {len(unchecked)} of {len(sources)} sources have pairs the judge has not seen "
                         f"(e.g. {unchecked[0]}). Nothing was combined. Run the pair check again (finished verdicts are "
                         "cached), then repeat this step.")


if __name__ == "__main__":
    main()
