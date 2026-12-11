"""Stage 0 - collect: download openly licensed articles and register them.

Build Blueprint 10.4.3 (Route 2) and the IIT Delhi Data List allow training text only
from sources whose licence covers text mining, derivative works, AI training and
commercial use. For journal articles the Data List rule is simple: PubMed Central
articles whose licence field reads CC BY or CC0, nothing else (no NC, ND or SA).

This command searches Europe PMC (default) or NCBI PubMed Central (--backend ncbi) for
open-access articles, keeps ONLY those whose licence is exactly CC BY or CC0 (NCBI: read
from each article's own <license> element), takes the full text, and for every article:

  1. saves the plain text to  <out-dir>/<PMCID>.txt   (sections separated by a form feed,
     so the extract stage treats each section like a page)
  2. writes a source profile  configs/sources/<prefix>_<PMCID>.yaml  for the pipeline
  3. adds a row to            <out-dir>/approved_data_list.csv
     (source, version, download date, licence, URL, SHA-256): the Data List requires this
     record BEFORE any job reads the file

Usage (on a machine with internet, e.g. a Pragya login node with the proxy on):
    python -m pdf2dataset collect --agent pathology \
        --query '(TITLE:"pathogenesis" OR TITLE:"pathology") AND PUB_TYPE:"review"' \
        --max 400 --out-dir ~/flash/open_corpus/pathology

Licence of the service: Europe PMC's REST API is free to use; each article's own
licence (recorded per row) is what governs its use.
"""
from __future__ import annotations

import csv
import re
import time
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import requests
import yaml

from .common import CONFIG_DIR, log, sha256_file

API = "https://www.ebi.ac.uk/europepmc/webservices/rest"
# The only licences the Data List accepts for articles. Compared after lower-casing.
ALLOWED = {"cc by", "cc0"}
# Article parts that are not teaching text.
SKIP_SECTIONS = re.compile(r"^(references?|acknowledg|funding|conflicts? of interest|competing interests?|"
                           r"author contributions?|data availability|abbreviations|supplementary|ethics)", re.I)


def _search(query: str, max_n: int, session: requests.Session):
    """Yield Europe PMC result records for open-access articles matching the query."""
    q = f"({query}) AND OPEN_ACCESS:y AND HAS_FT:y AND (LICENSE:\"cc by\" OR LICENSE:\"cc0\")"
    cursor, n = "*", 0
    while n < max_n:
        r = session.get(f"{API}/search", params={"query": q, "format": "json", "resultType": "core",
                                                 "pageSize": 100, "cursorMark": cursor}, timeout=60)
        r.raise_for_status()
        data = r.json()
        rows = data.get("resultList", {}).get("result", [])
        if not rows:
            return
        for row in rows:
            yield row
            n += 1
            if n >= max_n:
                return
        if data.get("nextCursorMark") in (None, cursor):
            return
        cursor = data["nextCursorMark"]


EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
CC_BY = re.compile(r"creativecommons\.org/licenses/by/\d", re.I)            # CC BY (no -nc/-nd/-sa)
CC0 = re.compile(r"creativecommons\.org/publicdomain/zero/", re.I)


def _licence_from_xml(art) -> str:
    """Read the licence from the article's own JATS <license> element: 'cc by', 'cc0' or ''.
    Only a plain CC BY or CC0 link counts; anything else (NC, ND, SA, publisher terms) is ''."""
    for lic in art.iter("license"):
        links = [v for k, v in lic.attrib.items() if k.endswith("href")]
        links += [v for el in lic.iter() for k, v in el.attrib.items() if k.endswith("href")]
        text = " ".join(links) + " " + "".join(lic.itertext())
        if CC0.search(text):
            return "cc0"
        if CC_BY.search(text) and not re.search(r"licenses/by-(nc|nd|sa)", text, re.I):
            return "cc by"
    return ""


def _ncbi_search(query: str, max_n: int, session: requests.Session):
    """Yield (pmcid, JATS <article> element) from NCBI PubMed Central, open access only."""
    term = f"({query}) AND \"open access\"[filter]"
    r = session.get(f"{EUTILS}/esearch.fcgi", params={"db": "pmc", "term": term, "retmax": max_n * 3,
                                                       "retmode": "json"}, timeout=60)
    r.raise_for_status()
    ids = r.json()["esearchresult"]["idlist"]
    log.info("NCBI: %d open-access candidates", len(ids))
    for i in range(0, len(ids), 20):
        x = session.get(f"{EUTILS}/efetch.fcgi", params={"db": "pmc", "id": ",".join(ids[i:i + 20]),
                                                           "retmode": "xml"}, timeout=120)
        x.raise_for_status()
        for art in ET.fromstring(x.content).iter("article"):
            pmc = next((e.text for e in art.iter("article-id")
                        if e.get("pub-id-type") in ("pmc", "pmcid") and e.text), None)
            if pmc:
                yield ("PMC" + pmc.removeprefix("PMC")), art
        time.sleep(0.4)                                  # NCBI asks for at most 3 requests a second


def _text(el) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def _xml_to_sections(xml) -> list[tuple[str, str]]:
    """JATS full-text XML (bytes or an element) -> [(section title, plain text)],
    dropping references, figures, tables and administrative sections."""
    root = ET.fromstring(xml) if isinstance(xml, (bytes, str)) else xml
    for tag in ("ref-list", "fig", "table-wrap", "table", "supplementary-material", "xref"):
        for parent in root.iter():
            for child in [c for c in parent if c.tag == tag]:
                if tag == "xref":                          # keep the sentence, drop "[12]"
                    child.text = ""
                else:
                    parent.remove(child)
    out = []
    abstract = root.find(".//abstract")
    if abstract is not None and _text(abstract):
        out.append(("Abstract", _text(abstract)))
    body = root.find(".//body")
    if body is None:
        return out
    for sec in body.findall("sec"):
        title_el = sec.find("title")
        title = _text(title_el) if title_el is not None else ""
        if SKIP_SECTIONS.match(title):
            continue
        paras = [_text(p) for p in sec.iter("p")]
        text = "\n\n".join(p for p in paras if p)
        if text:
            out.append((title or "Body", text))
    return out


def _candidates(query: str, max_n: int, session, backend: str):
    """Yield dicts {pmcid, licence, title, journal, year, version, sections} from either service."""
    if backend == "ncbi":
        for pmcid, art in _ncbi_search(query, max_n, session):
            meta = art.find(".//article-meta")
            t = meta.find(".//article-title") if meta is not None else None
            j = art.find(".//journal-title")
            y = meta.find(".//pub-date/year") if meta is not None else None
            yield {"pmcid": pmcid, "licence": _licence_from_xml(art), "title": _text(t) if t is not None else "",
                   "journal": _text(j) if j is not None else "", "year": y.text if y is not None else "",
                   "version": y.text if y is not None else "", "sections": lambda art=art: _xml_to_sections(art)}
        return
    for row in _search(query, max_n * 3, session):
        pmcid = row.get("pmcid")
        if not pmcid:
            continue
        def secs(pmcid=pmcid):
            r = session.get(f"{API}/{pmcid}/fullTextXML", timeout=60)
            r.raise_for_status()
            return _xml_to_sections(r.content)
        yield {"pmcid": pmcid, "licence": (row.get("license") or "").strip().lower(), "title": row.get("title", "").strip(),
               "journal": row.get("journalInfo", {}).get("journal", {}).get("title", ""), "year": row.get("pubYear", ""),
               "version": row.get("firstPublicationDate", ""), "sections": secs}


def collect(query: str, agent: str, out_dir: str, max_n: int = 200, prefix: str = "pmc",
            sources_dir: str | None = None, min_words: int = 800, backend: str = "europepmc") -> dict:
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    src_dir = Path(sources_dir).expanduser() if sources_dir else CONFIG_DIR / "sources"
    src_dir.mkdir(parents=True, exist_ok=True)
    register = out / "approved_data_list.csv"
    seen = set()
    if register.exists():
        seen = {r["source_id"] for r in csv.DictReader(open(register, encoding="utf-8"))}
    new_file = not register.exists()
    session = requests.Session()
    counts = {"found": 0, "kept": 0, "wrong_licence": 0, "too_short": 0, "no_xml": 0, "already": 0}
    today = date.today().isoformat()

    with open(register, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["source_id", "agent", "title", "journal", "year", "version", "download_date",
                        "licence", "url", "file", "sha256"])
        for c in _candidates(query, max_n, session, backend):
            if counts["kept"] >= max_n:
                break
            counts["found"] += 1
            pmcid, lic = c["pmcid"], c["licence"]
            sid = f"{prefix}_{pmcid.lower()}"
            if sid in seen:
                counts["already"] += 1
                continue
            if lic not in ALLOWED:                       # e.g. CC BY-NC, CC BY-SA, publisher terms: refused
                counts["wrong_licence"] += 1
                continue
            try:
                sections = c["sections"]()
            except Exception as e:
                log.warning("%s: no usable full text (%s)", pmcid, e)
                counts["no_xml"] += 1
                continue
            words = sum(len(t.split()) for _, t in sections)
            if words < min_words:
                counts["too_short"] += 1
                continue
            path = out / f"{pmcid}.txt"
            # "## title" lines become section headings for the chunk stage; \f = page break
            path.write_text("\f".join(f"## {t}\n\n{x}" for t, x in sections), encoding="utf-8")
            sha = sha256_file(path)
            url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
            licence = "CC BY" if lic == "cc by" else "CC0"
            profile = {
                "doc_id": sid, "agent": agent, "pdf": str(path),
                "source": {"title": c["title"], "publisher": c["journal"], "rights": "open", "licence": licence,
                           "url": url, "version": c["version"], "download_date": today, "sha256": sha},
                "extract": {"mode": "text", "min_text_chars": 0},
            }
            with open(src_dir / f"{sid}.yaml", "w", encoding="utf-8") as f:
                f.write(f"# Generated by `pdf2dataset collect` on {today}. Licence checked: {lic}.\n")
                yaml.safe_dump(profile, f, sort_keys=False, allow_unicode=True)
            w.writerow([sid, agent, c["title"], c["journal"], c["year"], c["version"], today, licence, url, path.name, sha])
            fh.flush()
            seen.add(sid)
            counts["kept"] += 1
            if counts["kept"] % 20 == 0:
                log.info("collected %d articles", counts["kept"])
            time.sleep(0.2)                              # be polite to the service
    log.info("collect done: %s  register: %s", counts, register)
    return counts
