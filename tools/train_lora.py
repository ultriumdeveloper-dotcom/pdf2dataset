"""Train a LoRA adapter for ANY agent on a base model (default BioMistral-7B).

Reads a training file (records with system, instruction, response) and a VALIDATION file
for the eval loss. Settings follow Build Blueprint 3.3:
  - LoRA on all 7 projection modules; rank by priority tier:
      P1 -> r=32, alpha=64        P2 / P3 -> r=16, alpha=32
  - lr 2e-4 cosine, 3% warmup, max length 4096
  - checkpoints scored on the validation loss; the best one is saved as <out>/final

The validation file is a small share of the TRAINING data set aside (the toolkit's
remote/mix.py makes it, grouped by passage). It must never be the locked test: choosing a
checkpoint by its score on the test would make the final test score look better than it is.
Any file under datasets/_locked_test is refused.
The model learns only the answer tokens (the prompt is masked out).

One GPU:
    python tools/train_lora.py --train datasets/pathology/_mcq/round1_mix_train.jsonl \
        --eval datasets/pathology/_mcq/round1_mix_val.jsonl --out ~/flash/adapters/pathology_v2 --tier P1
Several GPUs on one node (same command, run by torchrun; each GPU takes part of every batch):
    torchrun --nproc_per_node 4 tools/train_lora.py ...same arguments...

Uses 4-bit QLoRA when bitsandbytes works on the node, otherwise bf16 LoRA (an A100 80 GB
holds a 7B model in bf16 easily). Nodes have no internet: run with HF_HUB_OFFLINE=1.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                          TrainerCallback, TrainingArguments)

RANK = {"P1": (32, 64), "P2": (16, 32), "P3": (16, 32)}
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class LossLog(TrainerCallback):
    """Appends every logged loss to <out>/loss_log.jsonl, so progress can be read (and
    shown on the training hub) while the job runs."""
    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kw):
        if state.is_world_process_zero and logs and ("loss" in logs or "eval_loss" in logs):
            with open(self.path, "a") as f:
                f.write(json.dumps({"step": state.global_step, "train_loss": logs.get("loss"),
                                    "eval_loss": logs.get("eval_loss"), "epoch": logs.get("epoch")}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="~/flash/models/BioMistral-7B")
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", required=True, help="validation file: picks the checkpoint (never the locked test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tier", default="P1", choices=list(RANK))
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=16, help="effective batch size across all GPUs")
    ap.add_argument("--per-device", type=int, default=4)
    ap.add_argument("--eval-steps", type=int, default=50)
    ap.add_argument("--eval-limit", type=int, default=400, help="score the eval loss on at most this many pairs (speed)")
    ap.add_argument("--seed", type=int, default=20261210)
    a = ap.parse_args()
    for f in (a.train, a.eval):
        if "_locked_test" in os.path.realpath(os.path.expanduser(f)).replace("\\", "/").split("/"):
            raise SystemExit(f"REFUSED: {f} is in the locked test folder; it may not be used for training "
                             "or for choosing a checkpoint")

    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    torch.manual_seed(a.seed)
    base, out = os.path.expanduser(a.base), os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(base)
    tok.pad_token = tok.pad_token or tok.eos_token

    def encode(p):
        prompt = f"[INST] {p.get('system', '')}\n\n{p['instruction']} [/INST]"
        x = tok(prompt, add_special_tokens=True)["input_ids"]
        y = tok(" " + p["response"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (x + y)[: a.max_len]
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": ([-100] * len(x) + y)[: a.max_len]}

    def load(path, limit=None):
        rows = [json.loads(l) for l in open(os.path.expanduser(path), encoding="utf-8") if l.strip()]
        if limit and len(rows) > limit:
            rows = rows[:: max(1, len(rows) // limit)][:limit]      # even sample across the file
        return [encode(r) for r in rows]

    train, held = load(a.train), load(a.eval, a.eval_limit)
    if local == 0:
        print(f"train {len(train)}  validation {len(held)}  gpus {world}  tier {a.tier}", flush=True)

    kw = dict(device_map={"": local}, use_kernels=False)
    try:
        from transformers import BitsAndBytesConfig
        import bitsandbytes  # noqa: F401
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
        model, mode = AutoModelForCausalLM.from_pretrained(base, quantization_config=q, **kw), "qlora-4bit"
    except Exception:
        model, mode = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, **kw), "lora-bf16"
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    r, alpha = RANK[a.tier]
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05,
                                             task_type="CAUSAL_LM", target_modules=MODULES))
    if local == 0:
        model.print_trainable_parameters()
        print("mode:", mode, flush=True)

    accum = max(1, a.batch // (a.per_device * world))
    steps = math.ceil(len(train) / (a.per_device * world * accum)) * a.epochs
    args = TrainingArguments(
        output_dir=out, num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=max(1, round(0.03 * steps)), per_device_train_batch_size=a.per_device,
        gradient_accumulation_steps=accum, per_device_eval_batch_size=a.per_device, bf16=True,
        logging_steps=10, eval_strategy="steps", eval_steps=a.eval_steps, save_steps=a.eval_steps,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        ddp_find_unused_parameters=False, seed=a.seed, report_to=[])
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=held,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
                      callbacks=[LossLog(os.path.join(out, "loss_log.jsonl"))])
    trainer.train()
    if trainer.is_world_process_zero():
        trainer.save_model(os.path.join(out, "final"))
        json.dump({"best_checkpoint": trainer.state.best_model_checkpoint, "best_eval_loss": trainer.state.best_metric,
                   "mode": mode, "gpus": world, "rank": r, "alpha": alpha, "train_pairs": len(train),
                   "train_file": a.train, "validation_file": a.eval, "seed": a.seed},
                  open(os.path.join(out, "final", "train_summary.json"), "w"), indent=2)
        print("TRAINING_DONE", flush=True)


if __name__ == "__main__":
    main()
