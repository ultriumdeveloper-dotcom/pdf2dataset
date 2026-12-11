"""Stage 1 - extract: PDF (or a .txt from `collect`) -> pages.jsonl (one record per page).

For each page:
  1. Read the PDF's own text layer with pypdf.
  2. If the page has too little text (a scan or a photo), render it to an image with
     pypdfium2 and send it to Unlimited-OCR (https://github.com/baidu/Unlimited-OCR),
     served by its SGLang server. The model's raw layout output is converted to
     Markdown with the repo's own ``utils/process_unlimitedOCR2.convert``.

Licences: pypdf (BSD), pypdfium2 (Apache 2.0 / BSD), Unlimited-OCR code and weights (MIT).
PyMuPDF is deliberately NOT used: it is AGPL, which delivered code must avoid.

Output record:
    {"doc_id", "source_pdf", "page": 1-based, "method": "text"|"ocr"|"empty",
     "text", "chars"}
"""
from __future__ import annotations

import base64
import io
import re
import sys
from pathlib import Path

try:                      # only needed to reach a model/OCR server over HTTP
    import requests
except ImportError:
    requests = None

from .common import log, sha256_file, write_jsonl


class UnlimitedOCR:
    """Thin client for an Unlimited-OCR SGLang server (see README section "OCR server")."""

    def __init__(self, cfg: dict):
        self.url = cfg["base_url"].rstrip("/") + "/chat/completions"
        self.model = cfg.get("model", "Unlimited-OCR-2")
        self.dpi = int(cfg.get("dpi", 200))
        self.max_tokens = int(cfg.get("max_tokens", 8192))
        self.timeout = int(cfg.get("timeout_s", 600))
        repo = cfg.get("repo_dir") and str(Path(cfg["repo_dir"]).expanduser())
        if not repo or not Path(repo, "utils", "process_unlimitedOCR2.py").exists():
            raise SystemExit("ocr.repo_dir must point to a clone of github.com/baidu/Unlimited-OCR")
        sys.path.insert(0, str(Path(repo, "utils")))
        from process_unlimitedOCR2 import convert   # the repo's own raw-output -> Markdown converter
        self.convert = convert
        # The repo's client adds a no-repeat n-gram processor when sglang is importable;
        # it reduces looping on long pages. It is optional for a single page.
        try:
            from sglang.srt.sampling.custom_logit_processor import DeepseekOCRNoRepeatNGramLogitProcessor
            self.ngram = DeepseekOCRNoRepeatNGramLogitProcessor.to_str()
        except Exception:
            self.ngram = None

    def page_image_b64(self, pdf_path: Path, page_index: int) -> str:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(str(pdf_path))
        img = pdf[page_index].render(scale=self.dpi / 72).to_pil()
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode()

    def ocr_page(self, pdf_path: Path, page_index: int) -> str:
        # Same request shape as the repo's infer.py, for one page:
        # images first, then "<PAGE><image>" per page + "Multi page parsing."
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": "data:image/jpeg;base64," + self.page_image_b64(pdf_path, page_index)}},
                {"type": "text", "text": "<PAGE><image>Multi page parsing."}]}],
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "skip_special_tokens": False,
            "images_config": {"crop_mode": True},      # "gundam" tiling, best for one dense page
        }
        if self.ngram:
            body["custom_logit_processor"] = self.ngram
            body["custom_params"] = {"ngram_size": 35, "window_size": 128}
        r = requests.post(self.url, json=body, timeout=self.timeout)
        r.raise_for_status()
        raw = r.json()["choices"][0]["message"].get("content") or ""
        return self.convert(raw)


def _clean(text: str) -> str:
    text = text.replace("­", "")                     # soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)         # words split across lines
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract(pdf_path: str, out_path: str, cfg: dict) -> dict:
    """Run stage 1. Returns summary counts."""
    pdf = Path(pdf_path)
    ex = cfg.get("extract", {})
    mode = ex.get("mode", "auto")                 # auto | text | ocr
    min_chars = int(ex.get("min_text_chars", 200))
    first, last = ex.get("first_page"), ex.get("last_page")
    ocr = UnlimitedOCR(cfg["ocr"]) if mode in ("auto", "ocr") and cfg.get("ocr", {}).get("enabled") else None
    if mode == "ocr" and not ocr:
        raise SystemExit("mode=ocr needs ocr.enabled: true")

    doc_id = cfg.get("doc_id") or pdf.stem
    if pdf.suffix.lower() in (".txt", ".md"):
        # Plain-text input (written by `pdf2dataset collect`): a form feed marks a page.
        parts = pdf.read_text(encoding="utf-8").split("\f")
        n = write_jsonl(out_path, ({"doc_id": doc_id, "source_pdf": pdf.name, "page": i + 1,
                                    "method": "text", "text": _clean(t), "chars": len(t)}
                                   for i, t in enumerate(parts)))
        summary = {"pages": n, "text": n, "ocr": 0, "empty": 0, "pdf_sha256": sha256_file(pdf)}
        log.info("extract done: %s", summary)
        return summary

    from pypdf import PdfReader          # imported here so later stages run without pypdf
    reader = PdfReader(str(pdf))
    n = len(reader.pages)
    lo, hi = (first or 1) - 1, min(last or n, n)
    counts = {"text": 0, "ocr": 0, "empty": 0}

    def rows():
        for i in range(lo, hi):
            text = "" if mode == "ocr" else _clean(reader.pages[i].extract_text() or "")
            method = "text"
            if len(text) < min_chars and ocr:
                try:
                    text, method = _clean(ocr.ocr_page(pdf, i)), "ocr"
                except Exception as e:   # one bad page must not stop a 500-page book
                    log.warning("OCR failed on page %d: %s", i + 1, e)
            if not text:
                method = "empty"
            counts[method] += 1
            if (i - lo + 1) % 50 == 0:
                log.info("extracted %d/%d pages", i - lo + 1, hi - lo)
            yield {"doc_id": doc_id, "source_pdf": pdf.name, "page": i + 1,
                   "method": method, "text": text, "chars": len(text)}

    write_jsonl(out_path, rows())
    summary = {"pages": hi - lo, **counts, "pdf_sha256": sha256_file(pdf)}
    log.info("extract done: %s", summary)
    return summary
