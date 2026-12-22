"""DPO (Direct Preference Optimisation) on top of an agent's trained LoRA adapter.

Blueprint stage 4 (section 10) and glossary 19.2: "training on pairs of responses labelled better and
worse ... used after SFT to align tone, calibrate confidence and suppress overclaiming. Cheaper and
more stable than reinforcement learning from human feedback."

How it works: the adapter starts as a copy of the agent's current adapter (the "policy"); the same
adapter, frozen, is the reference. For each pair the loss is
    -log sigmoid( beta * [ (log p(chosen) - log ref(chosen)) - (log p(rejected) - log ref(rejected)) ] )
so the agent moves towards the chosen answers and away from the rejected ones, while beta keeps it
close to where it started. Reference log-probabilities are computed once, before training.
An optional small supervised term on the chosen answers (--sft-weight) keeps answers fluent.

No extra packages: torch + transformers + peft, the same as tools/train_lora.py. One GPU.

    python tools/train_dpo.py --adapter ~/flash/adapters/cardiology_v1/final --pairs round/pairs.jsonl \
        --out ~/flash/adapters/cardiology_v1_dpo1 [--beta 0.1 --lr 5e-6 --epochs 1]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="~/flash/models/BioMistral-7B")
    ap.add_argument("--adapter", required=True, help="the agent's current adapter (start point and reference)")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--batch", type=int, default=16, help="pairs per optimiser step")
    ap.add_argument("--micro", type=int, default=2, help="pairs per forward pass")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--sft-weight", type=float, default=0.0)
    ap.add_argument("--holdout", type=float, default=0.05, help="share of pairs kept aside to report accuracy")
    a = ap.parse_args()

    torch.manual_seed(20261222)
    base, out = os.path.expanduser(a.base), os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base)
    tok.pad_token = tok.pad_token or tok.eos_token
    pairs = [json.loads(l) for l in open(os.path.expanduser(a.pairs), encoding="utf-8") if l.strip()]
    random.Random(7).shuffle(pairs)
    n_hold = max(1, int(len(pairs) * a.holdout)) if len(pairs) > 20 else 0
    held, train = pairs[:n_hold], pairs[n_hold:]
    print(f"pairs: train {len(train)}  held {len(held)}  by rater "
          f"{ {r: sum(p['rater'] == r for p in pairs) for r in set(p['rater'] for p in pairs)} }", flush=True)

    def encode(p, which):
        prompt = f"[INST] {p.get('system', '')}\n\n{p['instruction']} [/INST]"
        x = tok(prompt, add_special_tokens=True)["input_ids"]
        y = tok(" " + p[which] + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (x + y)[: a.max_len]
        labels = ([-100] * len(x) + y)[: a.max_len]
        return ids, labels

    def batch_logps(model, rows):
        """Sum of log-probabilities of the answer tokens, one number per row (rows: list of (ids, labels))."""
        L = max(len(i) for i, _ in rows)
        ids = torch.full((len(rows), L), tok.pad_token_id)
        lab = torch.full((len(rows), L), -100)
        att = torch.zeros((len(rows), L), dtype=torch.long)
        for k, (i, l) in enumerate(rows):
            ids[k, :len(i)], lab[k, :len(l)], att[k, :len(i)] = torch.tensor(i), torch.tensor(l), 1
        ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        tgt = lab[:, 1:]
        mask = tgt != -100
        lp = torch.gather(F.log_softmax(logits, -1), 2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        return (lp * mask).sum(-1), mask.sum(-1)

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map={"": 0}, use_kernels=False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, os.path.expanduser(a.adapter), is_trainable=True)

    enc = [(encode(p, "chosen"), encode(p, "rejected")) for p in pairs]
    # reference log-probs: the starting adapter, computed once (policy == reference before training)
    model.eval()
    ref = []
    with torch.no_grad():
        for i in range(0, len(enc), a.micro):
            chunk = enc[i:i + a.micro]
            c, _ = batch_logps(model, [e[0] for e in chunk])
            r, _ = batch_logps(model, [e[1] for e in chunk])
            ref += list(zip(c.tolist(), r.tolist()))
    enc_train, ref_train = enc[n_hold:], ref[n_hold:]
    enc_held, ref_held = enc[:n_hold], ref[:n_hold]

    def evaluate():
        """Share of held-out pairs where the policy now prefers the chosen answer more than the reference did."""
        if not enc_held:
            return None
        model.eval()
        wins, margins = 0, []
        with torch.no_grad():
            for i in range(0, len(enc_held), a.micro):
                chunk, rch = enc_held[i:i + a.micro], ref_held[i:i + a.micro]
                c, _ = batch_logps(model, [e[0] for e in chunk])
                r, _ = batch_logps(model, [e[1] for e in chunk])
                for k in range(len(chunk)):
                    m = (c[k].item() - rch[k][0]) - (r[k].item() - rch[k][1])
                    margins.append(m)
                    wins += m > 0
        model.train()
        return {"held_pref_acc": round(wins / len(enc_held), 3), "held_margin": round(sum(margins) / len(margins), 3)}

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    accum = max(1, a.batch // a.micro)
    steps = math.ceil(len(enc_train) * a.epochs / a.batch)
    sched = get_cosine_schedule_with_warmup(opt, max(1, round(0.1 * steps)), steps)
    log = open(os.path.join(out, "dpo_log.jsonl"), "a")
    before = evaluate()
    print("before:", before, flush=True)
    model.train()
    order = list(range(len(enc_train)))
    step, micro_i = 0, 0
    epoch_pos = 0.0
    while step < steps:
        random.Random(step).shuffle(order)
        for i in range(0, len(order), a.micro):
            idx = order[i:i + a.micro]
            chunk = [enc_train[j] for j in idx]
            rch = torch.tensor([ref_train[j] for j in idx], device="cuda")
            c, nc = batch_logps(model, [e[0] for e in chunk])
            r, _ = batch_logps(model, [e[1] for e in chunk])
            logits = a.beta * ((c - rch[:, 0]) - (r - rch[:, 1]))
            loss = -F.logsigmoid(logits).mean()
            if a.sft_weight:
                loss = loss + a.sft_weight * (-(c / nc.clamp(min=1)).mean())
            (loss / accum).backward()
            micro_i += 1
            if micro_i % accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                epoch_pos = step * a.batch / max(1, len(enc_train))
                if step % 10 == 0 or step == steps:
                    rec = {"step": step, "epoch": round(epoch_pos, 3), "loss": round(loss.item(), 4),
                           "reward_margin": round(logits.mean().item() / a.beta, 3), "lr": sched.get_last_lr()[0]}
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    print(rec, flush=True)
                if step >= steps:
                    break
    after = evaluate()
    print("after:", after, flush=True)
    final = os.path.join(out, "final")
    model.save_pretrained(final)
    tok.save_pretrained(final)
    json.dump({"method": "dpo", "start_adapter": a.adapter, "pairs": len(pairs), "train_pairs": len(enc_train),
               "raters": {r: sum(p["rater"] == r for p in pairs) for r in set(p["rater"] for p in pairs)},
               "beta": a.beta, "lr": a.lr, "epochs": a.epochs, "steps": steps, "sft_weight": a.sft_weight,
               "held_before": before, "held_after": after},
              open(os.path.join(final, "train_summary.json"), "w"), indent=2)
    print("DPO_DONE", flush=True)


if __name__ == "__main__":
    main()
