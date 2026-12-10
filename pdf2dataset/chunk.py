"""Stage 2 - chunk: pages.jsonl -> passages.jsonl.

Joins the page texts into one stream, removes repeated running headers/footers,
then cuts it into passages of about ``target_words`` words (default 300-600), always
on a paragraph or sentence boundary. Every passage keeps the pages it came from,
so every generated pair can be traced to a page of the source.

Output record:
    {"passage_id", "doc_id", "source_pdf", "pages": [first, last], "section",
     "words", "text"}
"""
from __future__ import annotations

import re
from collections import Counter

from .common import log, read_jsonl, sha256_text, write_jsonl

HEADING = re.compile(r"^(#{1,6} .+|CHAPTER \d+.*|[A-Z][A-Z ,&-]{6,})$")


def _running_lines(pages: list[dict], min_share: float = 0.3) -> set[str]:
    """Lines that repeat on many pages (book title, chapter header, page numbers)."""
    c = Counter()
    for p in pages:
        lines = [l.strip() for l in p["text"].split("\n") if l.strip()]
        for l in set(lines[:2] + lines[-2:]):
            c[re.sub(r"\d+", "#", l)] += 1
    limit = max(3, int(len(pages) * min_share))
    return {l for l, k in c.items() if k >= limit}


def chunk(pages_path: str, out_path: str, cfg: dict) -> dict:
    ch = cfg.get("chunk", {})
    lo_w, hi_w = int(ch.get("min_words", 300)), int(ch.get("max_words", 600))
    skip = [re.compile(p, re.I) for p in ch.get("skip_patterns", [])]      # drop whole paragraph
    strip = [re.compile(p) for p in ch.get("strip_patterns", [])]          # cut text out
    ignore_h = {h.upper() for h in ch.get("ignore_headings", [])}

    pages = [p for p in read_jsonl(pages_path) if p["text"]]
    running = _running_lines(pages)

    # 1. paragraphs with their page number and current section heading
    paras, section = [], ""
    for p in pages:
        buf = []
        for line in p["text"].split("\n"):
            s = line.strip()
            if not s or re.sub(r"\d+", "#", s) in running or re.fullmatch(r"\d{1,4}", s):
                if buf:
                    paras.append((p["page"], section, " ".join(buf)))
                    buf = []
                continue
            for r in strip:
                s = r.sub(" ", s).strip()
            if not s:
                continue
            if s.upper() in ignore_h:
                continue
            if HEADING.match(s) and len(s) < 120:
                section = s.lstrip("# ").strip()
            buf.append(s)
        if buf:
            paras.append((p["page"], section, " ".join(buf)))

    # 2. pack paragraphs into passages; split over-long paragraphs on sentences
    def pieces():
        for page, sec, text in paras:
            if any(r.search(text) for r in skip):
                continue
            words = text.split()
            if len(words) <= hi_w:
                yield page, sec, text
                continue
            sent, cur = re.split(r"(?<=[.!?])\s+", text), []
            for s in sent:
                if cur and len(" ".join(cur + [s]).split()) > hi_w:
                    yield page, sec, " ".join(cur)
                    cur = []
                cur.append(s)
            if cur:
                yield page, sec, " ".join(cur)

    doc = pages[0]
    out, cur, cur_pages, cur_sec = [], [], [], ""

    def flush():
        if not cur:
            return
        text = " ".join(cur)
        out.append({"passage_id": sha256_text(doc["doc_id"] + text)[:16], "doc_id": doc["doc_id"],
                    "source_pdf": doc["source_pdf"], "pages": [min(cur_pages), max(cur_pages)],
                    "section": cur_sec, "words": len(text.split()), "text": text})

    for page, sec, text in pieces():
        if cur and (len(" ".join(cur + [text]).split()) > hi_w or (sec != cur_sec and
                                                                   len(" ".join(cur).split()) >= lo_w)):
            flush()
            cur, cur_pages = [], []
        if not cur:
            cur_sec = sec
        cur.append(text)
        cur_pages.append(page)
    flush()

    min_keep = int(ch.get("min_keep_words", 80))
    kept = [p for p in out if p["words"] >= min_keep]
    write_jsonl(out_path, kept)
    summary = {"passages": len(kept), "dropped_short": len(out) - len(kept),
               "avg_words": round(sum(p["words"] for p in kept) / max(1, len(kept)))}
    log.info("chunk done: %s", summary)
    return summary
