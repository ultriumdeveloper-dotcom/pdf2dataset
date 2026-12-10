"""pdf2dataset: turn PDFs into provenance-tagged training and test sets with any LLM.

Pipeline stages (each writes a file you can inspect before running the next):

    extract   PDF  -> pages.jsonl      text layer, or Unlimited-OCR for scanned pages
    chunk     pages -> passages.jsonl  300-600 word passages, each with page citations
    generate  passages -> raw_pairs.jsonl   an LLM writes Q&A pairs grounded in one passage
    validate  raw_pairs -> pairs.jsonl + rejected.jsonl   automatic quality checks
    split     pairs -> train.jsonl + test.jsonl + manifest.json   no passage in both

Run ``python -m pdf2dataset --help`` for the command line.
"""

__version__ = "1.0.0"
