"""GRPO (Group Relative Policy Optimisation) on top of an agent's trained LoRA adapter.

One step:
  1. The agent, with the weights it has right now, writes K answers to each of P practice questions
     (a vLLM server on the same GPU, which gets the new adapter after every update).
  2. Every answer gets its points (tools/rewards.py; the coach checks the explanations).
  3. advantage = points - average points of the K answers to the SAME question. Answers better than their
     siblings are made more likely, worse ones less likely. If all K got the same points, the question
     teaches nothing and is left out.
  4. One small update, then back to 1.
--beta pulls the agent back towards its starting adapter (KL divergence), so it doesn't lose what
fine-tuning taught it.

DPO (tools/train_dpo.py) learns from pairs that were made once, before training. GRPO marks new answers after
every update. So it can go further, but it also finds every hole in the points. Three brakes:
  * the coach checks explanations. With the letter as the only reward (--no-coach) the agent can learn to reach
    right letters through wrong medicine
  * every --eval-every steps the agent answers questions it is never trained on (--val). The adapter that did
    best there is kept, not the last one. If none beats the start, no adapter is written
  * it stops when the agent gets worse on those, drifts too far (--max-kl), or its answers grow much longer

Two choices that differ from the first GRPO paper, both from later work (Dr. GRPO, DAPO): the advantage is not
divided by the group's spread, so a tiny difference stays tiny; and the loss is averaged over tokens, not over
answers, so a long wrong answer gets no discount. Each batch is used for one update, so the clipping of
probability ratios would do nothing and is left out.

No extra packages: torch + transformers + peft + requests, all in the training environment. One GPU for the
agent (and its server), a second one for the coach. hpc/rl_round.pbs MODE=grpo starts everything.

    python tools/train_grpo.py --adapter ~/flash/adapters/cardiology_v2/final --items round/items.jsonl \\
        --val round/val_items.jsonl --out ~/flash/adapters/cardiology_v2_grpo1 \\
        --policy-url http://127.0.0.1:30200/v1 --coach gpt_oss_120b_local --coach-url http://127.0.0.1:30100/v1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rewards as R  # noqa: E402
from coach import Coach  # noqa: E402
from rl_collect import MAX_TOKENS, prompt_of, read  # noqa: E402


class Policy:
    """The vLLM server that writes the agent's answers. It must run with --enable-lora and
    VLLM_ALLOW_RUNTIME_LORA_UPDATING=True, so it can take a new adapter without a restart."""

    def __init__(self, url: str, folder: Path, eos: int):
        self.url, self.folder, self.eos, self.name = url.rstrip("/"), folder, eos, None

    def post(self, path: str, body: dict):
        r = requests.post(f"{self.url}/{path}", json=body, timeout=900)
        if r.status_code != 200:
            raise RuntimeError(f"policy server, {path}: HTTP {r.status_code} {r.text[:300]}")
        return r

    def push(self, model, step: int) -> None:
        """Hand the current weights to the server, under a new name each time, and drop the old ones."""
        name, old = f"step{step}", self.name
        model.save_pretrained(self.folder / name, selected_adapters=["default"])
        self.post("load_lora_adapter", {"lora_name": name, "lora_path": str(self.folder / name)})
        self.name = name
        if old:
            self.post("unload_lora_adapter", {"lora_name": old})
            shutil.rmtree(self.folder / old, ignore_errors=True)

    def answers(self, prompts: list[list[int]], items: list[dict], n: int, temperature: float, seed: int) -> list[list[dict]]:
        def one(j):
            body = {"model": self.name, "prompt": prompts[j], "n": n, "temperature": temperature, "top_p": 1.0,
                    "max_tokens": MAX_TOKENS[items[j]["kind"]], "return_token_ids": True, "seed": seed + j}
            out = []
            for c in self.post("completions", body).json()["choices"]:
                ids, cut = list(c["token_ids"]), c["finish_reason"] == "length"
                if not cut and (not ids or ids[-1] != self.eos):
                    ids.append(self.eos)                       # the agent did decide to stop here: that counts as a choice too
                out.append({"ids": ids, "text": c["text"].strip(), "cut": cut})
            return out
        with ThreadPoolExecutor(32) as ex:
            return list(ex.map(one, range(len(items))))


def answer_logps(model, rows: list[tuple[list[int], list[int]]], pad: int, temperature: float):
    """Log-probability of every answer token. rows: (prompt ids, answer ids). Returns (logps, mask), padded."""
    device = next(model.parameters()).device
    width = max(len(p) + len(a) for p, a in rows)
    ids = torch.full((len(rows), width), pad)
    att, ans = torch.zeros_like(ids), torch.zeros_like(ids, dtype=torch.bool)
    for k, (p, a) in enumerate(rows):
        ids[k, :len(p) + len(a)] = torch.tensor(p + a)
        att[k, :len(p) + len(a)] = 1
        ans[k, len(p):len(p) + len(a)] = True
    ids, att, ans = ids.to(device), att.to(device), ans.to(device)
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float() / temperature
    lp = torch.gather(F.log_softmax(logits, -1), 2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return lp, ans[:, 1:]


def policy_update(model, rows: list[tuple[list[int], list[int], float]], opt, params, *, beta: float, temperature: float,
                  micro: int, pad: int, clip: float = 1.0) -> dict:
    """One weight update from (prompt ids, answer ids, advantage)."""
    rows = sorted(rows, key=lambda r: len(r[0]) + len(r[1]))          # similar lengths together: less padding
    total = sum(len(a) for _, a, _ in rows)
    kl_sum = 0.0
    opt.zero_grad(set_to_none=True)
    for i in range(0, len(rows), micro):
        part = rows[i:i + micro]
        seqs = [(p, a) for p, a, _ in part]
        model.set_adapter("start")
        with torch.no_grad():
            ref, _ = answer_logps(model, seqs, pad, temperature)
        model.set_adapter("default")
        lp, mask = answer_logps(model, seqs, pad, temperature)
        adv = torch.tensor([v for _, _, v in part], device=lp.device).unsqueeze(1)
        diff = ref - lp
        kl = diff.exp() - diff - 1                                    # distance from the starting adapter, per token, >= 0
        loss = ((-adv * lp + beta * kl) * mask).sum() / total
        loss.backward()
        kl_sum += (kl.detach() * mask).sum().item()
    norm = torch.nn.utils.clip_grad_norm_(params, clip).item()
    opt.step()
    return {"kl": kl_sum / total, "grad_norm": round(norm, 4), "tokens": total}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="~/flash/models/BioMistral-7B")
    ap.add_argument("--adapter", required=True, help="the agent's current adapter (start point and anchor)")
    ap.add_argument("--items", required=True, help="practice questions (rl_collect.py items)")
    ap.add_argument("--val", required=True, help="questions that are only used to watch the training")
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy-url", required=True)
    ap.add_argument("--coach", help="profile in configs/llm/")
    ap.add_argument("--coach-url")
    ap.add_argument("--no-coach", action="store_true", help="exam questions only, and only the letter counts")
    ap.add_argument("--force", action="store_true", help="go on even if the coach fails its test")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--questions", type=int, default=16, help="P: questions per step")
    ap.add_argument("--k", type=int, default=8, help="K: answers per question")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.05, help="pull towards the starting adapter")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--micro", type=int, default=8, help="answers per forward pass")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--patience", type=int, default=4, help="stop after this many checks in a row without a new best")
    ap.add_argument("--max-kl", type=float, default=0.15, help="stop when the average drift per token is larger than this")
    ap.add_argument("--max-longer", type=float, default=1.6, help="stop when answers are this many times longer than at the start")
    ap.add_argument("--max-hours", type=float, default=1e9, help="stop in time for the job's walltime")
    ap.add_argument("--tmp", default="/dev/shm", help="where the adapter of each step is handed to the server")
    ap.add_argument("--seed", type=int, default=20261228)
    a = ap.parse_args()
    if bool(a.coach) == a.no_coach:
        raise SystemExit("give a --coach, or --no-coach (then only the letter of exam questions counts)")

    t0 = time.time()
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    base, out = os.path.expanduser(a.base), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    items, val = read(a.items), read(a.val)
    if a.no_coach:
        items, val = [i for i in items if i["kind"] == "mcq"], [i for i in val if i["kind"] == "mcq"]
    both = {i["instruction"] for i in items} & {i["instruction"] for i in val}
    if both or not items or not val:
        raise SystemExit(f"{len(items)} practice and {len(val)} watch questions, {len(both)} in both: they must be separate and not empty")
    tok = AutoTokenizer.from_pretrained(base)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    coach = None if a.no_coach else Coach(a.coach, a.coach_url, out / "coach_cache.jsonl")
    if coach:
        probe = coach.probe(items + val)
        print("coach test:", json.dumps(probe), flush=True)
        (out / "coach_test.json").write_text(json.dumps(probe | {"coach": coach.llm.model}, indent=1))
        if probe["coach_ok"] is False and not a.force:
            raise SystemExit("STOPPED: this coach can't tell right explanations from wrong ones well enough (limits: coach.PROBE_LIMITS)")

    gpu = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16 if gpu else torch.float32,
                                                 device_map={"": 0} if gpu else None, use_kernels=False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    start = os.path.expanduser(a.adapter)
    model = PeftModel.from_pretrained(model, start, is_trainable=True)
    model.load_adapter(start, adapter_name="start", is_trainable=False)
    model.set_adapter("default")
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0                                                 # the weights that are updated are the ones that answered
    model.train()
    params = [p for n, p in model.named_parameters() if p.requires_grad and ".default." in n]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    folder = Path(a.tmp) / f"grpo_{os.getpid()}"
    folder.mkdir(parents=True)
    policy = Policy(a.policy_url, folder, tok.eos_token_id)

    def encode(its):
        return [tok(prompt_of(i), add_special_tokens=True)["input_ids"] for i in its]

    def points(its, answers) -> list[list[dict]]:
        flat = [(i, c["text"], c["cut"]) for i, cs in zip(its, answers) for c in cs]
        got = iter(coach.score_all(flat) if coach else [R.score(i, t, None, cut, coached=False) for i, t, cut in flat])
        return [[next(got) for _ in cs] for cs in answers]

    val_ids = encode(val)

    def check(step: int) -> dict:
        """The agent answers the watch questions once each, with its most likely words."""
        ans = policy.answers(val_ids, val, 1, 0.0, 0)
        pts = points(val, ans)
        marked = [(i, c[0], p[0]) for i, c, p in zip(val, ans, pts) if p[0]["total"] is not None]
        exam = [(i, p) for i, _, p in marked if i["kind"] == "mcq"]
        right = [p for _, p in exam if p["parts"].get("mcq")]
        res = {"step": step, "watch_reward": round(sum(p["total"] for _, _, p in marked) / max(1, len(marked)), 4),
               "right_letter_pct": round(100 * len(right) / max(1, len(exam)), 1) if exam else None,
               "sound_explanation_pct": round(100 * sum(p["parts"].get("explanation") == 0 for p in right) / max(1, len(right)), 1)
               if exam and coach else None,
               "words": round(sum(len(c["text"].split()) for _, c, _ in marked) / max(1, len(marked)), 1),
               "cut_off_pct": round(100 * sum(c["cut"] for _, c, _ in marked) / max(1, len(marked)), 1), "not_marked": len(val) - len(marked)}
        with open(out / "watch_answers.jsonl", "a", encoding="utf-8") as f:      # to read by eye: is it getting better, or just cleverer?
            for i, c, p in marked:
                f.write(json.dumps({"step": step, "question": i["instruction"], "gold": i.get("gold"), "answer": c["text"],
                                    "reward": p["total"], "coach": p.get("grade")}, ensure_ascii=False) + "\n")
        return res

    log = open(out / "grpo_log.jsonl", "a", encoding="utf-8")

    def note(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)

    why, best, first, order = "all steps done", None, None, []
    try:
        policy.push(model, 0)
        first = best = check(0)
        note(first)
        step = 0
        for step in range(1, a.steps + 1):
            if len(order) < a.questions:
                order = rng.sample(range(len(items)), len(items))     # every question once, then a new order
            its, order = [items[j] for j in order[: a.questions]], order[a.questions:]
            prompts = encode(its)
            ans = policy.answers(prompts, its, a.k, a.temperature, a.seed + 1000 * step)
            pts = points(its, ans)
            adv = R.advantages([[p["total"] for p in g] for g in pts])
            rows = [(p, c["ids"], v) for p, cs, vs in zip(prompts, ans, adv) for c, v in zip(cs, vs) if v is not None]
            got = [p["total"] for g in pts for p in g if p["total"] is not None]
            rec = {"step": step, "reward": round(sum(got) / max(1, len(got)), 4),
                   "questions_with_a_difference": sum(vs[0] is not None or any(v is not None for v in vs) for vs in adv),
                   "not_marked": sum(p["total"] is None for g in pts for p in g),
                   "words": round(sum(len(c["text"].split()) for cs in ans for c in cs) / max(1, sum(map(len, ans))), 1)}
            if rows:
                rec |= policy_update(model, rows, opt, params, beta=a.beta, temperature=a.temperature, micro=a.micro, pad=pad)
                rec["kl"] = round(rec["kl"], 5)
                policy.push(model, step)
            rec["minutes"] = round((time.time() - t0) / 60, 1)
            note(rec)
            if rec.get("kl", 0) > a.max_kl:
                why = f"it drifted too far from the starting adapter (KL {rec['kl']} per token)"
                break
            if step % a.eval_every == 0 or step == a.steps:
                now = check(step)
                note(now)
                if now["words"] > a.max_longer * max(first["words"], 10):
                    why = f"its answers grew from {first['words']} to {now['words']} words"
                    break
                if now["watch_reward"] > best["watch_reward"]:
                    best = now
                    model.save_pretrained(out / "final", selected_adapters=["default"])
                    tok.save_pretrained(out / "final")
                elif step - best["step"] >= a.patience * a.eval_every:
                    why = f"no new best on the watch questions since step {best['step']}"
                    break
            if time.time() - t0 > 3600 * a.max_hours:
                why = "out of time"
                break
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    summary = {"method": "grpo", "start_adapter": a.adapter, "practice_questions": len(items), "watch_questions": len(val),
               "coach": coach.llm.model if coach else None, "steps_done": step, "stopped_because": why, "best": best, "start": first,
               "questions": a.questions, "k": a.k, "lr": a.lr, "beta": a.beta, "temperature": a.temperature, "seed": a.seed}
    (out / "grpo_summary.json").write_text(json.dumps(summary, indent=2))
    if best["step"] == 0:
        print(f"NO GAIN on the watch questions ({why}): keep the starting adapter. No new adapter was written.")
    else:
        (out / "final" / "train_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"best: step {best['step']}, watch reward {first['watch_reward']} -> {best['watch_reward']} ({why})")
    print("GRPO_DONE", flush=True)


if __name__ == "__main__":
    main()
