"""Score a model on a public multiple-choice benchmark, BEFORE any training.

The IIT Delhi Data List (order, step 2) asks for the base model's score on the public
test sets (items 21-26) to be frozen before training starts, so later adapters can be
compared with it. This script does that for MedMCQA's dev set (item 22, MIT licence);
it can be limited to one subject, e.g. Pathology.

How it scores: the model sees the question and options A-D, the prompt ends with
"Answer:", and we compare the model's probability for " A", " B", " C", " D" as the next
token. No text is generated, so the result is deterministic and the same method works
for the base model and for any LoRA adapter.

With --explain the model first writes its explanation (its most likely words, so still deterministic), then
"Answer:" is added and the letter is read in the same way. Without it the score can't show whether a model
reasons better, because the letter is asked for before any reasoning. The explanations are saved next to
the result (<out>.explanations.jsonl): read some, a right letter can follow a wrong explanation.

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
import re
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


# The same line as in tools/build_mcq.py: exam questions trained with --explain-first carry it.
SYSTEM_EXPLAIN = "Explain the medical multiple-choice question in a few sentences, then give the letter of the best option."


def explanations(model, tok, prompts: list[str], max_new: int, batch: int) -> list[str]:
    """The model's most likely explanation for every prompt, without the letter it may add at the end."""
    import torch
    tok.pad_token, tok.padding_side = tok.pad_token or tok.eos_token, "left"
    order, out = sorted(range(len(prompts)), key=lambda i: len(prompts[i])), {}
    for k in range(0, len(order), batch):
        part = order[k:k + batch]
        enc = tok([prompts[i] for i in part], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], max_new_tokens=max_new, do_sample=False,
                                 repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
        for i, g in zip(part, gen):
            text = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            out[i] = re.split(r"\n\s*Answer\s*:", text)[0].strip()
        print(f"explained {min(k + batch, len(order))}/{len(order)}", flush=True)
    return [out[i] for i in range(len(prompts))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="folder of the base model")
    ap.add_argument("--adapter", help="optional LoRA adapter folder to apply on top")
    ap.add_argument("--medmcqa", required=True, help="MedMCQA dev.json (or .parquet)")
    ap.add_argument("--subject", help="only this subject_name, e.g. Pathology")
    ap.add_argument("--system", default="Answer the medical multiple-choice question with the letter of the best option.")
    ap.add_argument("--out", required=True, help="JSON file for the result")
    ap.add_argument("--name", default="MedMCQA dev", help="benchmark name for the result file")
    ap.add_argument("--explain", action="store_true", help="the model explains first, then the letter is read")
    ap.add_argument("--explain-tokens", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16, help="explanations written at once")
    ap.add_argument("--words", action="store_true",
                    help="score the option words themselves (e.g. yes/no/maybe) instead of letters A-D")
    a = ap.parse_args()

    if a.explain and a.system.endswith("with the letter of the best option."):
        a.system = SYSTEM_EXPLAIN
    if a.words and a.system.endswith("with the letter of the best option."):
        a.system = "Read the abstract and answer the research question with yes, no or maybe."
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path(a.medmcqa).expanduser()
    items = load_medmcqa(path, a.subject)
    if not items:
        raise SystemExit("no questions found (check --subject spelling)")
    model_dir = str(Path(a.model).expanduser())
    tok = AutoTokenizer.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map=device,
                                                 use_kernels=False)   # offline nodes: no hub kernels
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(Path(a.adapter).expanduser()))
    model.eval()
    ids = {L: tok.encode(" " + L, add_special_tokens=False)[-1] for L in "ABCDE"}

    why = None
    if a.explain:
        if a.words:
            raise SystemExit("--explain is for questions with lettered options")
        head = [f"[INST] {a.system}\n\n{it['question']}\n" + "\n".join(f"{L}. {o}" for L, o in zip("ABCDE", it["options"]))
                + " [/INST] Explanation:" for it in items]
        why = explanations(model, tok, head, a.explain_tokens, a.batch)
    right, saved, per_q = 0, [], []
    with torch.no_grad():
        for i, it in enumerate(items, 1):
            letters = "ABCDE"[: len(it["options"])]
            if a.words:      # answer with the word itself: compare the first token of " yes", " no", " maybe"
                prompt = (f"[INST] {a.system}\n\n{it['question']}\nAnswer with one word: "
                          f"{', '.join(it['options'])}. [/INST] Answer:")
                wid = [tok.encode(" " + o, add_special_tokens=False)[-1] for o in it["options"]]   # last piece: the word itself, not a shared leading space
            else:
                opts = "\n".join(f"{L}. {o}" for L, o in zip(letters, it["options"]))
                between = f" Explanation: {why[i - 1]}\n" if why else " "
                prompt = f"[INST] {a.system}\n\n{it['question']}\n{opts} [/INST]{between}Answer:"
                wid = [ids[L] for L in letters]
            logits = model(**tok(prompt, return_tensors="pt").to(device)).logits[0, -1]
            scores = torch.log_softmax(logits[wid].float(), -1).tolist()
            pick = max(range(len(letters)), key=lambda k: scores[k])
            right += letters[pick] == it["gold"]
            per_q.append(int(letters[pick] == it["gold"]))
            saved.append((scores, letters.index(it["gold"])))
            if i % 200 == 0:
                print(f"{i}/{len(items)}  accuracy so far {right / i:.3f}", flush=True)

    # Calibrated accuracy: remove the model's overall lean toward one option (e.g. always "yes")
    # by subtracting each option's mean score over all questions. Uses no answer labels.
    cal = None
    if len({len(sc) for sc, _ in saved}) == 1:
        k = len(saved[0][0])
        mean = [sum(sc[j] for sc, _ in saved) / len(saved) for j in range(k)]
        cal = round(sum(max(range(k), key=lambda j: sc[j] - mean[j]) == g for sc, g in saved) / len(saved), 4)
    result = {"benchmark": a.name, "calibrated_accuracy": cal, "subject": a.subject or "all", "questions": len(items),
              "correct": right, "accuracy": round(right / len(items), 4), "chance": round(sum(1 / len(it["options"]) for it in items) / len(items), 3),
              "model": model_dir, "adapter": a.adapter, "explains_first": a.explain,
              "benchmark_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              # 1/0 per question, in file order: lets two models be compared question by question
              # (McNemar test) and gives a confidence interval for the accuracy
              "correct_per_question": per_q,
              "scored_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    Path(a.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).expanduser().write_text(json.dumps(result, indent=2))
    if why:
        with open(Path(a.out).expanduser().with_suffix(".explanations.jsonl"), "w", encoding="utf-8") as f:
            for it, w, (sc, g), ok in zip(items, why, saved, per_q):
                f.write(json.dumps({"question": it["question"], "gold": "ABCDE"[g], "picked": "ABCDE"[max(range(len(sc)), key=lambda k: sc[k])],
                                    "right": bool(ok), "explanation": w}, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
