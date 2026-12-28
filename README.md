# pdf2dataset

Turns the PDFs for **every Ultrium agent** (textbooks, guidelines, scanned documents) into a **training set** and a **test set** of question-and-answer pairs, using **any LLM**. Every pair records which PDF, page and licence it came from.

| Job | Default model | Licence |
|---|---|---|
| Reads scanned pages | [Unlimited-OCR 2](https://github.com/baidu/Unlimited-OCR) (Baidu) | MIT (code and weights) |
| Writes the Q&A pairs | [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) on Pragya (the model the IIT Delhi Data List names); Grok-1 or any OpenAI-style server also works | Apache 2.0 |
| Checks the Q&A pairs | [Baichuan-M2-32B](https://huggingface.co/baichuan-inc/Baichuan-M2-32B), chosen with `--judge-llm`; any other profile in `configs/llm/` also works | Apache 2.0 |
| Writes the open-answer TEST | [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) (OpenAI); a different family from the pair writer, so the agent is not tested in the style it was trained on | Apache 2.0 |
| Checks and grades the test (two independent judges) | [Baichuan-M2-32B](https://huggingface.co/baichuan-inc/Baichuan-M2-32B) and [OLMo-3.1-32B-Think](https://huggingface.co/allenai/Olmo-3.1-32B-Think) (Ai2) | Apache 2.0 |
| Ready, not yet the default | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) as pair writer (`qwen3_8_27b_local`), once the Data List names it | Apache 2.0 |

**Who may do what** (checked in code): a model never checks or grades its own writing; the test
writer is never the pair writer; the test writer is never a test judge.
| Finds open-licence text | Europe PMC (PubMed Central open-access subset), CC BY and CC0 only | per article |

**Rules built in** (Build Blueprint 10.1–10.4 and the IIT Delhi Data List):
- a source runs only if its licence (open) or a recorded written permission letter covers text mining, derivative works, AI training, commercial use and contractor work;
- the file's SHA-256 must match the approved data list before it is read;
- answers that copy the source's wording are rejected (teach the fact, not the text);
- test sets are written read-only to a separate `_locked_test/` folder that training jobs are not given;
- the locked test is never used to choose a checkpoint: training needs a VALIDATION file taken from the training data, and `hpc/train.pbs` and `tools/train_lora.py` refuse any file under `_locked_test/`;
- training rows that ask the same thing as any test item (locked pairs, open-answer test, MedMCQA dev, MedQA, PubMedQA) are removed (`pdf2dataset/overlap.py`);
- licensed books are refused if the chosen LLM is a hosted service.

---

## 1. The idea: three small files describe one run

Nothing about a particular agent or book is in the Python code. A run is described by YAML files in `configs/`. Each layer overrides the one before it:

```
configs/defaults.yaml            shared settings and safety checks       (rarely edited)
configs/llm/<llm>.yaml           WHICH MODEL writes the pairs              --llm
configs/agents/<agent>.yaml      WHAT THE AGENT LEARNS                     (named in the source)
configs/sources/<doc>.yaml       ONE PDF: path, licence, pages, clean-up   --source
```

| Folder | What is there now |
|---|---|
| `llm/` | `qwen3_32b_local` (default pair writer, Qwen3-32B on Pragya), `qwen3_8_27b_local` (newer writer, not default yet), `baichuan_m2_32b_local` (pair checker and test judge), `gpt_oss_120b_local` (test writer), `olmo3_1_32b_think_local` (test judge), `grok1_local` (Grok-1 on Pragya), `xai_api` (hosted Grok; open sources only, with written approval), `mock` (offline test). Each local profile has a `serve:` block (weights folder, vLLM options, Python env) that `hpc/serve.sh` reads, so job scripts never hard-code a model |
| `agents/` | One profile per Blueprint agent: pathology, diagnosis, symptoms, lab_results, medication, drug_interactions, chronic_disease, mental_health, nutrition, fitness, sleep, emergency_triage, wellness, and `_template` |
| `sources/` | `robbins_review_4e` (Pathology; blocked until its permission letter is recorded), `_template`, and one file per article written by `collect` |

**An agent profile** sets:
- the **pair types**, which every agent shares (explanation, verdict, abstain) plus its own, such as `red_flag` for Symptoms or `interaction` for Drug Interactions;
- the **safety rules** (for example, emergency answers must say "call 112");
- the **system prompt** saved with each pair.

**A source profile** is about ten lines: the PDF path, which agent it trains, its licence status, and the first page with real content.

### Adding a new PDF (the normal case)
1. Copy `configs/sources/_template.yaml` to `configs/sources/harrison_21e.yaml`.
2. Fill in `doc_id`, `agent: diagnosis`, `pdf:`, `source.licence` and `extract.first_page`.
3. Run `python -m pdf2dataset run --source harrison_21e --llm mock --max-passages 20` and look at the output.
4. Run it again with the real `--llm`.

### Adding a new agent
Copy `configs/agents/_template.yaml` and edit its pair types, rules and system prompt.

---

## 2. How the GitHub repo (Unlimited-OCR) is used

Unlimited-OCR is used **only to read pages that have no text layer**, such as scanned books, photographed reports and image-only PDFs. In `extract.py`, each page goes through these steps:

```
page has real text (≥ 200 characters)?  ── yes ──▶ use it (fast, exact)
        │ no
        ▼
render the page to an image (pypdfium2, 200 dpi)
        ▼
send it to the Unlimited-OCR server, in the same request format as the repo's infer.py:
    the image + "<PAGE><image>Multi page parsing.", temperature 0,
    tiled "gundam" mode, and the repo's no-repeat n-gram processor when available
        ▼
the model returns layout blocks (<PAGE><BLOCK>title<LEVEL1>[box]<FORK>text …)
        ▼
the repo's own utils/process_unlimitedOCR2.convert() turns them into Markdown
(headings, tables, reading order) ─▶ cleaned text for that page
```

Three parts of the repo are used:

| Repo part | Used for |
|---|---|
| `wheel/sglang-…whl` + model `baidu/Unlimited-OCR-2` | running the OCR server on a Pragya GPU (section 4b) |
| `infer.py` | the request format our client copies, so the model gets the input it was trained on |
| `utils/process_unlimitedOCR2.py` | **imported directly** (`ocr.repo_dir` in the config) to convert the model's output to text |

**For the Robbins PDF, OCR isn't needed.** It has a full text layer, so 491 of 493 pages were read directly in testing. Many other books on the agents' lists are scans, and for those you turn on OCR (`ocr.enabled: true`) or set `extract.mode: ocr`.

---

## 3. The five stages

```
 (collect) ─▶ open-licence articles + approved_data_list.csv + one source file each
 PDF ─▶ extract ─▶ pages.jsonl          page text (text layer, or Unlimited-OCR)
     ─▶ chunk   ─▶ passages.jsonl       300–600-word passages tagged with pages and chapter
     ─▶ generate ─▶ raw_pairs.jsonl     the LLM writes pairs using ONLY that passage
     ─▶ validate ─▶ pairs.jsonl + rejected.jsonl (with the reason for each rejection)
     ─▶ split   ─▶ train.jsonl + test.jsonl + manifest.json
```

- **Output folders:** results go in `datasets/<agent>/<doc_id>/`. The `batch` command also merges each agent's PDFs into `datasets/<agent>/combined/`.
- **Generate:** this stage is **resumable**. Replies are cached, so a run stopped by the queue's time limit continues where it stopped.
- **Validate:** rejects a pair for any of these reasons:
  - a number that isn't in the passage (an invented figure);
  - an answer that is mostly not from the passage;
  - a banned phrase (prescribing, a diagnosis told to a patient, dose schedules except in the Medication and Drug Interactions agents);
  - an answer that repeats 12 or more consecutive words of the passage (`max_copied_words`);
  - a duplicate, a missing field or a wrong length.
- **Validate, second check (`--judge-llm <profile>`):** a second model reads each pair that passed the rules, twice, with two different prompts. Both must accept it. Use a different model from the one that wrote the pairs, because a model tends to approve its own mistakes. Verdicts are cached per judge model. Without `--judge-llm`, only the rules above run.
- **Split:** the test file goes to `datasets/_locked_test/<agent>/...` (read-only); give training jobs only `datasets/<agent>/`. Done **by passage**, so the test set never asks about text the model trained on. Training pairs that ask the same thing as a test pair are then removed, within each source and again across all sources of the agent (`split.overlap` in `configs/defaults.yaml`; the removed pairs are listed in `removed_from_train.jsonl` beside the locked test). The check compares words, not meaning, so a paraphrase with few shared words can still get through. It is stratified by chapter and uses a fixed seed. `manifest.json` stores the PDF fingerprint, every count, the config used (without keys) and the fingerprints of the train and test files.
- **Review:** these checks catch mechanical faults. A clinician still reviews a sample, as the plan requires.

---

## 4. Running it

### On a laptop or Pragya (no GPU needed for this part)
```bash
pip install -r requirements.txt          # pypdf, pypdfium2, requests, PyYAML

# 1. dry run: no model, a few seconds
python -m pdf2dataset run --source robbins_review_4e --llm mock --max-passages 20

# 1b. collect open-licence articles for an agent (internet needed; proxy on at Pragya)
python -m pdf2dataset collect --agent pathology --max 1000 \
    --query '(TITLE:"pathogenesis" OR TITLE:"pathophysiology") AND PUB_TYPE:"review"' \
    --out-dir ~/flash/open_corpus/pathology

# 2. local Qwen3-32B on Pragya (start the server first, section 4a), all sources of one agent
python -m pdf2dataset batch --agent pathology --keep-going

# 2'. the same, with the pairs checked by a different model. One GPU holds one 32B model, so
#     generate first, then stop Qwen, start Baichuan-M2 and run the last two stages
python -m pdf2dataset batch --agent pathology --stages extract,chunk,generate
python -m pdf2dataset batch --agent pathology --stages validate,split --judge-llm baichuan_m2_32b_local

# check any training file against several test files at once (each named in the report)
python -m pdf2dataset.overlap --train mix.jsonl --test open=open_test.jsonl medmcqa=dev.json \
       --out mix_clean.jsonl --report removed.jsonl

# 2a. hosted Grok API (open sources only, and only with written approval): set the key in the shell, never in a file
#     PowerShell: $env:XAI_API_KEY = "<key>"      bash: export XAI_API_KEY=<key>
python -m pdf2dataset run --source robbins_review_4e --llm xai_api --max-passages 20

# 2b. or local Grok-1 on Pragya (start the server first, section 4a)
python -m pdf2dataset run --source robbins_review_4e --llm grok1_local

# 3. every PDF of one agent, or of all agents
python -m pdf2dataset batch --llm grok1_local --agent pathology
python -m pdf2dataset batch --llm grok1_local --keep-going
```

A run stops at once with a plain message if the licence is blank, the API key isn't set, or the PDF path is wrong.

### 4a. Qwen3-32B server (Pragya, one A100 80 GB, or two for speed)
```bash
huggingface-cli download Qwen/Qwen3-32B --local-dir ~/flash/models/Qwen3-32B   # ~66 GB, proxy on, login node
# in a GPU job (no internet needed):
vllm serve ~/flash/models/Qwen3-32B --served-model-name Qwen/Qwen3-32B --port 30000 \
     --max-model-len 8192 --gpu-memory-utilization 0.92        # add --tensor-parallel-size 2 on 2 GPUs
```
Point `configs/llm/qwen3_32b_local.yaml` at it (`base_url`), or run the pipeline in the same job against `127.0.0.1`.

### 4c. Baseline score before training
`tools/baseline_mcq.py` scores the base model on MedMCQA's dev set (optionally one subject) and saves the result, so the score is frozen before any training (Data List, order step 2).

### 4d. Grok-1 server (Pragya, one full 8-GPU node)
Grok-1 has 314 billion parameters and needs 8 × 80 GB GPUs:
```bash
huggingface-cli download xai-org/grok-1 --local-dir ~/flash/models/grok-1      # ~300 GB, proxy on
python -m sglang.launch_server --model-path ~/flash/models/grok-1 --tp 8 --quantization fp8 \
       --host 0.0.0.0 --port 30000
```
Then put the node name in `configs/llm/grok1_local.yaml` → `base_url: http://<node>:30000/v1`. This command follows SGLang's documented pattern but hasn't been tested on Pragya yet.

### 4b. Unlimited-OCR server (only for scanned PDFs)
```bash
git clone https://github.com/baidu/Unlimited-OCR ~/flash/Unlimited-OCR
cd ~/flash/Unlimited-OCR && uv venv ~/flash/uocr-env --python 3.10 && source ~/flash/uocr-env/bin/activate
uv pip install wheel/sglang-0.5.20.dev13+g75b9b06b02-py3-none-any.whl fastokens==0.3.2
huggingface-cli download baidu/Unlimited-OCR-2 --local-dir ~/flash/models/Unlimited-OCR-2
# start the server as in the repo README's "SGLang" section, on port 10000
```
Then set `ocr.enabled: true` and `ocr.base_url` in `configs/defaults.yaml`, or in a single source file.

### Pragya internet
Pragya only reaches the internet through `proxy.sh`. Run it first, then set:
`export https_proxy=http://proxy62.iitd.ac.in:3128 http_proxy=$https_proxy`
(Use the proxy number your account is assigned.)

---

## 4e. On Pragya, for any agent (reusable job scripts in `hpc/`)

Everything below is the same for every agent: change `AGENT` (and `TIER`). Models are
downloaded once to `~/flash/models/` and reused by all agents.

| Step | Command | GPU |
|---|---|---|
| Download a model once (login node, proxy on): Qwen3-32B, Baichuan-M2-32B, gpt-oss-120b, OLMo-3.1-32B-Think | `bash hpc/hf_download.sh Qwen/Qwen3-32B ~/flash/models/Qwen3-32B` (folders as in each profile's `serve.model_dir`) | none |
| Collect open articles (login node, proxy on) | `python -m pdf2dataset collect --agent <agent> --query '...' --max 1000 --out-dir ~/flash/open_corpus/<agent>` | none |
| Extract and chunk (login node) | `python -m pdf2dataset batch --agent <agent> --stages extract,chunk` | none |
| Baseline score before training | `qsub -v SUBJECT=<MedMCQA subject>,OUT=... hpc/baseline.pbs` | 1 |
| Generate pairs, N shards in parallel (writer: `LLM=`, default `qwen3_32b_local`) | `for i in 0 1 2 3; do qsub -v AGENT=<agent>,SHARD=$i,NSHARD=4 hpc/generate.pbs; done` | 1 each |
| Check the pairs with a different model (same `NSHARD` as above; download `baichuan-inc/Baichuan-M2-32B` first) | `for i in 0 1 2 3; do qsub -v AGENT=<agent>,SHARD=$i,NSHARD=4 hpc/validate.pbs; done` | 1 each |
| Finish: split, remove test overlap, lock test, combine (login node) | `python -m pdf2dataset batch --agent <agent> --stages split --judge-llm baichuan_m2_32b_local --keep-going` | none |
| Write the open-answer test (gpt-oss), BEFORE training | `qsub -v MODE=write,AGENT=<agent> hpc/open_test.pbs` | 1 |
| Check every test item, once per judge (both must approve) | `qsub -v MODE=check,AGENT=<agent>,JUDGE=baichuan_m2_32b_local hpc/open_test.pbs` (and `JUDGE=olmo3_1_32b_think_local`) | 1 each |
| Keep only items both judges approved; lock the test (login node) | `python tools/make_open_test.py finalize --work <locked>/open_build --out <locked>/open_test.jsonl --judges baichuan_m2_32b_local olmo3_1_32b_think_local` | none |
| Train (VAL = validation file made with the training file; the toolkit's `make_mix` makes both, after removing test overlap) | `qsub -v AGENT=<agent>,TIER=P1,RUN=v1,TRAIN=<mix>_train.jsonl,VAL=<mix>_val.jsonl hpc/train.pbs` | 4 |
| Score the adapter on exam benchmarks | `qsub -v SUBJECT=...,ADAPTER=~/flash/adapters/<agent>_v1/final,OUT=... hpc/baseline.pbs` | 1 |
| Answer an open test (base once, then each adapter; `TEST_NAME=open` or `indomain`) | `qsub -v MODE=answer,AGENT=<agent>,TAG=v1,ADAPTER=<dir>/final hpc/open_test.pbs` | 1 |
| Grade the answers, once per judge, blind | `qsub -v MODE=grade,AGENT=<agent>,JUDGE=baichuan_m2_32b_local,TAGS=base:v1 hpc/open_test.pbs` (and the OLMo judge) | 1 each |
| Combine the judges: scores, agreement, paired 95% CI (login node) | `python tools/open_results.py --dir ~/flash/eval/<agent>/grades/open_<sha8> --tag v1 --judges baichuan_m2_32b_local olmo3_1_32b_think_local` | none |
| Practice after fine-tuning (RL loop: DPO with 1 GPU, GRPO with 2) | `qsub -v MODE=collect,AGENT=<agent>,ADAPTER=<dir>/final,ROUND=r1,MIX=<mix>_train.jsonl hpc/rl_round.pbs`, see [tools/LANGUAGES.md](tools/LANGUAGES.md), section 2 | 1-2 |
| Promote the new adapter, or keep the old one (login node) | `python tools/gate.py --agent <agent> --candidate <dir>/final --suite <name> <old>.json <new>.json` | none |

**vLLM:** every model runs from `~/flash/vllm-env` (vLLM 0.11.0, built by first_time_setup; it supports all of them). Nothing is ever installed into it;
a model that needs a newer vLLM gets its own environment, named in `serve.env` of its profile.

**Sharing Pragya fairly:** only the `standard` queue (`high` costs 2.5x and takes priority from
others), at most 4 GPUs at a time, a walltime on every job, model servers stopped when a job
ends, downloads under `nice` with a few streams, at most 2 checkpoints kept per run.
Training writes `loss_log.jsonl` as it goes, which feeds the training hub dashboard.

## 5. Using another LLM

Copy one of the files in `configs/llm/` and change `base_url` and `model`. Anything with an OpenAI-style `/v1/chat/completions` endpoint works: SGLang, vLLM, Ollama, llama.cpp, or a hosted API.

## 6. Licence rules to check before each run

- **Every source** must set `source.rights`:
  - `open`: `source.licence` must be CC BY, CC0, public domain, Government of India, Apache, MIT or BSD. Anything NC, ND or SA is refused (StatPearls, OpenStax and most journal NC licences fail).
  - `permission`: a commercial book. It needs `edition`, `permission_ref` (the letter) and `permission_covers` listing `text_mining, derivative_works, ai_training, commercial_use, contractor`.
  - `source.sha256` must be filled in from the approved data list. Copies come from the owner or publisher only; shadow libraries are never allowed.
- **The pair-writing model:** its licence must allow its outputs to be used to train another model.
  - **Grok-2 forbids it**, so don't use it.
  - Grok-1 (Apache 2.0) is fine.
  - For the xAI API, check xAI's terms of service.
- **Hosted APIs:** the IIT Delhi Data List says no hosted AI service may see the material. The pipeline refuses `permission` sources with a hosted LLM; using one even for open sources needs written approval.
- **Code licences:** no GPL or AGPL code is used. That's why PyMuPDF (AGPL) was not used.

## 7. Files

```
configs/        defaults.yaml, llm/, agents/, sources/   (see section 1)
prompts/        generate.txt, the instructions given to the LLM ({passage}, {pair_types}, ...)
pdf2dataset/
  __main__.py   command line: run one source, one stage, or a batch; merges per agent
  collect.py    stage 0: open-licence articles + approved data list
  common.py     config layering, licence checks, JSONL, hashing
  extract.py    stage 1, including the Unlimited-OCR client
  chunk.py      stage 2
  generate.py   stage 3 (resumable, parallel)
  llm.py        any-LLM client + offline mock
  validate.py   stage 4, rule checks
  judge.py      stage 4, accuracy check by a second model
  split.py      stage 5 + manifest
  overlap.py    removes training rows that match any test item (exact, word overlap, optional meaning)
tools/
  baseline_mcq.py   base-model (or adapter) score on MedMCQA / MedQA / PubMedQA, per question
  build_mcq.py      exam-question training rows, with every test benchmark kept out
  train_lora.py     LoRA training for any agent, 1 or many GPUs (torchrun); checkpoint by validation loss
  make_open_test.py open-answer test: write (test writer), check (each judge), finalize (both approved)
  eval_open.py      answer (BioMistral +- adapter) and grade (one judge, blind, with a sanity probe)
  open_results.py   combines the judges: headline score, agreement, paired confidence interval
hpc/              Pragya job scripts: serve.sh (starts any profile), hf_download.sh, generate.pbs,
                  validate.pbs, open_test.pbs, train.pbs, baseline.pbs
```
