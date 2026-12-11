"""Score a model on a public multiple-choice benchmark, BEFORE any training.

The IIT Delhi Data List (order, step 2) asks for the base model's score on the public
test sets (items 21-26) to be frozen before training starts, so later adapters can be
compared with it. This script does that for MedMCQA's dev set (item 22, MIT licence);
it can be limited to one subject, e.g. Pathology.

How it scores: the model sees the question and options A-D, the prompt ends with
"Answer:", and we compare the model's probability for " A", " B", " C", " D" as the next
token. No text is generated, so the result is deterministic and the same method works
for the base model and for any LoRA adapter.

Usage (on a GPU node; files must already be downloaded, nodes have no internet):
    python tools/baseline_mcq.py --model ~/flash/models/BioMistral-7B \
        --medmcqa ~/flash/benchmarks/medmcqa/dev.json --subject Pathology \
        --out ~/flash/benchmarks/baseline_biomistral_pathology.json
    # add --adapter <folder> to score a trained adapter on top of the same base

Input: MedMCQA dev.json from github.com/medmcqa/medmcqa (one JSON object per line:
question, opa, opb, opc, opd, cop (1-4), subject_name). A .parquet file of the
Hugging Face copy (cop 0-3) also works.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def load_medmcqa(path: Path, subject: str | None) -> list[dict]:
    if path.suffix == ".parquet":
        import pandas as pd
        rows = pd.read_parquet(path).to_dict("records")
        offset = 0                                   # Hugging Face copy: cop is 0-3
    else:
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        offset = 1                                   # original release: cop is 1-4
    out = []
    for r in rows:
        if subject and str(r.get("subject_name", "")).lower() != subject.lower():
            continue
        if "options" in r:                           # generic layout: options list + gold letter (MedQA, PubMedQA)
            out.append({"question": r["question"], "options": r["options"], "gold": r["gold"]})
            continue
        if r.get("cop") is None:
            continue
        out.append({"question": r["question"], "options": [r["opa"], r["opb"], r["opc"], r["opd"]],
                    "gold": "ABCD"[int(r["cop"]) - offset]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="folder of the base model")
    ap.add_argument("--adapter", help="optional LoRA adapter folder to apply on top")
    ap.add_argument("--medmcqa", required=True, help="MedMCQA dev.json (or .parquet)")
    ap.add_argument("--subject", help="only this subject_name, e.g. Pathology")
    ap.add_argument("--system", default="Answer the medical multiple-choice question with the letter of the best option.")
    ap.add_argument("--out", required=True, help="JSON file for the result")
    ap.add_argument("--name", default="MedMCQA dev", help="benchmark name for the result file")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path(a.medmcqa).expanduser()
    items = load_medmcqa(path, a.subject)
    if not items:
        raise SystemExit("no questions found (check --subject spelling)")
    model_dir = str(Path(a.model).expanduser())
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda",
                                                 use_kernels=False)   # offline nodes: no hub kernels
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(Path(a.adapter).expanduser()))
    model.eval()
    ids = {L: tok.encode(" " + L, add_special_tokens=False)[-1] for L in "ABCDE"}

    right = 0
    with torch.no_grad():
        for i, it in enumerate(items, 1):
            letters = "ABCDE"[: len(it["options"])]
            opts = "\n".join(f"{L}. {o}" for L, o in zip(letters, it["options"]))
            prompt = f"[INST] {a.system}\n\n{it['question']}\n{opts} [/INST] Answer:"
            logits = model(**tok(prompt, return_tensors="pt").to("cuda")).logits[0, -1]
            right += max(letters, key=lambda L: logits[ids[L]].item()) == it["gold"]
            if i % 200 == 0:
                print(f"{i}/{len(items)}  accuracy so far {right / i:.3f}", flush=True)

    result = {"benchmark": a.name, "subject": a.subject or "all", "questions": len(items),
              "correct": right, "accuracy": round(right / len(items), 4), "chance": round(sum(1 / len(it["options"]) for it in items) / len(items), 3),
              "model": model_dir, "adapter": a.adapter,
              "benchmark_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "scored_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    Path(a.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).expanduser().write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
