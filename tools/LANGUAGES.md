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

## 2. RL loop (preference training, DPO)

Each round, per agent (`hpc/rl_round.pbs`, toolkit `ultrium.rl.round(...)`):
1. **collect**: the agent answers ~1,900 TRAINING questions 4 times each (exam, open, Hinglish). Locked tests are never used.
2. **score** (`rewards.py`): right exam letter; Qwen grade for open answers; penalties for dosing/diagnosing the user,
   numbers not found in the question or reference, wrong language, too short or repetitive.
3. **pairs** (`build_pref_pairs.py`): best vs worst answer when the gap is clear. Labelled `rule` / `ai`;
   doctor edits join with `--clinician` (labelled `clinician`, no reviewer more than 25%).
4. **train** (`train_dpo.py`): DPO from the current adapter, small learning rate, 1 GPU.
5. **gate** (`gate.py`): re-score; promoted only if no test goes down (safety included). Every decision goes to
   `~/flash/register/runs.jsonl` with data hashes and settings.
