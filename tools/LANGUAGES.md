# Languages and the RL loop: what is built and how to run it

Everything here follows the Build Blueprint (section 11 for languages, stage 4 / 9.6.2 / 12.5 for preference
training) and the Fast-Track Work Plan (7.4, 8.9: English, Hindi, Hinglish; English may not drop more than 2 points).

## 1. Languages

| Language | How it is answered | Switched on? |
|---|---|---|
| English | the agent | yes |
| Hinglish (Hindi in Latin letters) | the agent itself, trained on Hinglish pairs | questions accepted now, replies in English until an agent passes the Hinglish tests, then set `"mode": "native"` in `language_gates.json` |
| Hindi + 9 Indian languages | question translated to English, agent answers, answer translated back and checked (IndicTrans2) | no: each needs its own gate pass + a native speaker reviewing the privacy notice |

Files: `ulang.py` (detection, protected terms, negation checks, chrF++, translation with fallback; an identical copy
lives in `ultrium-inference/server/ulang.py`), `make_hinglish.py`, `eval_hinglish.py`, `eval_lang.py`, `hpc/lang.pbs`.

### Measures
- **Protected terms and numbers intact**: must be 100%. If a translation loses one, the reply falls back to English.
- **Negation kept**: zero flips allowed ("not", "nahi", "नहीं" ...). Checked again after translating back.
- **Round trip**: English → language → English, the clinical terms must come back.
- **chrF++** against reference translations (IN22 / FLORES or clinician-written ones), per language, never averaged.
- **Exam accuracy in the language** within 2 points of English.
- **Hinglish**: same exam and open tests as English, Hinglish copies; plus "language match" (did it reply in Hinglish).

### One-time setup for Indian languages (owner does steps 1-2)
1. On huggingface.co accept the terms of `ai4bharat/indictrans2-en-indic-dist-200M` and `ai4bharat/indictrans2-indic-en-dist-200M` (MIT licence, free).
2. On Pragya (login03, proxy on), with your own token: `huggingface-cli login`, then download both into `~/flash/models/`.
3. Separate environment so the training one is not touched:
   `python -m venv ~/flash/lang-env && source ~/flash/lang-env/bin/activate && pip install torch transformers sentencepiece IndicTransToolkit`
4. `qsub -v MODE=gates,AGENT=cardiology,LANGS=hi hpc/lang.pbs`, then `python tools/eval_lang.py decide ...`.

## 2. RL loop: practice after fine-tuning (DPO or GRPO)

The agent answers practice questions itself, the answers get points, and training moves it towards the better ones.
Script: `hpc/rl_round.pbs`, toolkit: `ultrium.rl`.

**Who marks, without a doctor in the room.** Exam questions were already marked by medical examiners: the key decides the
letter. The **coach** (gpt-oss-120b, `tools/coach.py`) checks the explanation next to the official one, which a person wrote.
The coach is tested first with explanations we know to be right or wrong. It is never the model that wrote the training
answers and never a judge of the final test, so the agent can't learn to please its examiner.

**Points** (`rewards.py`): 1 for the right letter with a sound explanation, 0.3 for the right letter with a wrong or missing one,
0 for a wrong letter. Open answers: the coach's grade, 0 to 1. Taken off: cut-off or repeated text, a dose or diagnosis for a
patient, the wrong language, an invented-looking figure. An answer the coach couldn't mark is left out.

1. **questions** (`rl_collect.py items`): training material only. Every question is compared with every test again. Better still:
   exam questions the agent has never seen (`build_mcq.py --skip <mix>`).
2. Then one of two ways to train, from the current adapter:
   * **DPO** (`MODE=collect`, then `MODE=train`; 1 GPU each): 4 answers per question, once. The best and the worst make a pair
     when the gap is clear and the best one has no mistake. Right for open questions, and the only way for doctors' edits
     (`--clinician`, no reviewer more than 25%).
   * **GRPO** (`MODE=grpo`; one job with 2 GPUs): 8 answers per question, points, a small update, new answers, and so on. Right for
     exam questions, whose key can't be argued with. It finds every hole in the points, so it also watches 150 questions it is
     never trained on, keeps the adapter that did best there, and stops when the agent drifts or its answers grow.
3. **score** the new adapter like any other. For a model that explains first, also with `EXPLAIN=1` (`baseline_mcq.py --explain`):
   the usual exam score asks for the letter before any reasoning, so it can't show better reasoning.
4. **gate** (`gate.py`): promoted only with a real gain (the whole 95% range above zero) and no real loss anywhere, safety
   included. Every decision goes to `~/flash/register/runs.jsonl` with data hashes and settings.

**Letter first or explanation first?** Agents are taught "Answer: B. ... Explanation: ...". There, the letter is fixed before the
explanation starts, so GRPO can't teach reasoning. `build_mcq.py --explain-first 0.5` teaches both orders.
