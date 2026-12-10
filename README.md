# pdf2dataset

Turns the PDFs for **every Ultrium agent** (textbooks, guidelines, scanned documents) into a **training set** and a **test set** of question-and-answer pairs, using **any LLM**. Every pair records which PDF, page and licence it came from.

| Job | Default model | Licence |
|---|---|---|
| Reads scanned pages | [Unlimited-OCR 2](https://github.com/baidu/Unlimited-OCR) (Baidu) | MIT (code and weights) |
| Writes the Q&A pairs | [Grok-1](https://huggingface.co/xai-org/grok-1) (xAI) on Pragya, or the xAI Grok API | Apache 2.0 / xAI terms |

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
| `llm/` | `grok1_local` (Grok-1 on Pragya), `xai_api` (hosted Grok), `mock` (offline test) |
| `agents/` | One profile per Blueprint agent: pathology, diagnosis, symptoms, lab_results, medication, drug_interactions, chronic_disease, mental_health, nutrition, fitness, sleep, emergency_triage, wellness, and `_template` |
| `sources/` | `robbins_review_4e` (Pathology), and `_template` |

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
  - a duplicate, a missing field or a wrong length.
- **Split:** done **by passage**, so the test set never asks about text the model trained on. It is stratified by chapter and uses a fixed seed. `manifest.json` stores the PDF fingerprint, every count, the config used (without keys) and the fingerprints of the train and test files.
- **Review:** these checks catch mechanical faults. A clinician still reviews a sample, as the plan requires.

---

## 4. Running it

### On a laptop or Pragya (no GPU needed for this part)
```bash
pip install -r requirements.txt          # pypdf, pypdfium2, requests, PyYAML

# 1. dry run: no model, a few seconds
python -m pdf2dataset run --source robbins_review_4e --llm mock --max-passages 20

# 2a. hosted Grok API: set the key in the shell, never in a file
#     PowerShell: $env:XAI_API_KEY = "<key>"      bash: export XAI_API_KEY=<key>
python -m pdf2dataset run --source robbins_review_4e --llm xai_api --max-passages 20

# 2b. or local Grok-1 on Pragya (start the server first, section 4a)
python -m pdf2dataset run --source robbins_review_4e --llm grok1_local

# 3. every PDF of one agent, or of all agents
python -m pdf2dataset batch --llm grok1_local --agent pathology
python -m pdf2dataset batch --llm grok1_local --keep-going
```

A run stops at once with a plain message if the licence is blank, the API key isn't set, or the PDF path is wrong.

### 4a. Grok-1 server (Pragya, one full 8-GPU node)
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
`export https_proxy=http://proxy82.iitd.ac.in:3128 http_proxy=$https_proxy`
Port 3128 is the usual one; confirm it with CSC.

---

## 5. Using another LLM

Copy one of the files in `configs/llm/` and change `base_url` and `model`. Anything with an OpenAI-style `/v1/chat/completions` endpoint works: SGLang, vLLM, Ollama, llama.cpp, or a hosted API.

## 6. Licence rules to check before each run

- **Every PDF:** it needs a cleared licence recorded in `licence_register.csv` and in `source.licence`. Shadow-library copies are never allowed.
- **The pair-writing model:** its licence must allow its outputs to be used to train another model.
  - **Grok-2 forbids it**, so don't use it.
  - Grok-1 (Apache 2.0) is fine.
  - For the xAI API, check xAI's terms of service.
- **Hosted APIs:** the IIT plan forbids giving non-public content to a hosted AI API, and the Blueprint allows it. Agree which rule applies, in writing, before using `xai_api` on licensed books.
- **Code licences:** no GPL or AGPL code is used. That's why PyMuPDF (AGPL) was not used.

## 7. Files

```
configs/        defaults.yaml, llm/, agents/, sources/   (see section 1)
prompts/        generate.txt, the instructions given to the LLM ({passage}, {pair_types}, ...)
pdf2dataset/
  __main__.py   command line: run one source, one stage, or a batch; merges per agent
  common.py     config layering, JSONL, hashing
  extract.py    stage 1, including the Unlimited-OCR client
  chunk.py      stage 2
  generate.py   stage 3 (resumable, parallel)
  llm.py        any-LLM client + offline mock
  validate.py   stage 4
  split.py      stage 5 + manifest
```
