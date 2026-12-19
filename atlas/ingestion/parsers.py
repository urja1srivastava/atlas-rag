"""File parsers. Each parser yields ``Block`` objects:

* ``kind == "prose"``  -> text to be chunked (carries page/section metadata)
* ``kind == "row"``    -> one table row, already a self-describing chunk
"""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

import pandas as pd

MAX_TABLE_ROWS = 5000

SUPPORTED = {
    ".pdf": "pdf", ".docx": "docx", ".txt": "text", ".md": "markdown", ".markdown": "markdown",
    ".html": "html", ".htm": "html", ".csv": "table", ".xlsx": "table", ".xls": "table", ".json": "table",
}


@dataclass
class Block:
    text: str
    kind: str = "prose"          # prose | row
    page: Optional[int] = None
    section: Optional[str] = None


def detect_type(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED))}")
    return SUPPORTED[ext]


_NUMBERED = re.compile(r"^\d+(?:\.\d+)*[.)]?\s+[A-Z]")
_SMALL = {"and", "of", "the", "to", "for", "in", "on", "a", "an", "or", "with", "&", "at", "by", "vs"}


def looks_like_heading(line: str) -> bool:
    """Conservative heading detector for PDFs / plain text (where layout info is lost).

    Accepts: numbered lines ("2. Notice Period"), ALL-CAPS lines, and Title Case lines.
    Wrapped sentence fragments ("Full-time employees receive 24 days of") are rejected.
    """
    line = line.strip()
    if not line or len(line) > 70 or line.endswith((".", ",", ";", ":", "?", "!")):
        return False
    words = line.split()
    if _NUMBERED.match(line):
        return len(words) <= 9
    if not 2 <= len(words) <= 7:
        return False
    if line.isupper():
        return True
    return all(w[0].isupper() or w.lower() in _SMALL or not w[0].isalpha() for w in words)


def _split_by_headings(
    text: str, is_heading: Callable[[str], bool], current: Optional[str]
) -> Iterator[Tuple[Optional[str], str]]:
    """Yield (section, body) pairs; ``current`` is the section carried in from the prior page."""
    buf: List[str] = []
    for line in text.splitlines():
        if is_heading(line):
            if "".join(buf).strip():
                yield current, "\n".join(buf).strip()
            buf = []
            current = line.strip().lstrip("#").strip()
        else:
            buf.append(line)
    if "".join(buf).strip():
        yield current, "\n".join(buf).strip()


# ----------------------------------------------------------------------------- PDF
def parse_pdf(data: bytes, filename: str) -> List[Block]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    blocks: List[Block] = []
    section: Optional[str] = None
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        last = section
        for sec, body in _split_by_headings(text, looks_like_heading, section):
            blocks.append(Block(body, "prose", page=i, section=sec))
            last = sec
        section = last
    if not blocks:
        raise ValueError("No extractable text (scanned PDF? OCR is not included).")
    return blocks


# ---------------------------------------------------------------------------- DOCX
def parse_docx(data: bytes, filename: str) -> List[Block]:
    import docx

    d = docx.Document(io.BytesIO(data))
    blocks: List[Block] = []
    section: Optional[str] = None
    buf: List[str] = []

    def flush():
        if "".join(buf).strip():
            blocks.append(Block("\n\n".join(buf).strip(), "prose", section=section))
        buf.clear()

    for p in d.paragraphs:
        txt = p.text.strip()
        if not txt:
            continue
        if (p.style.name or "").lower().startswith(("heading", "title")):
            flush()
            section = txt
        else:
            buf.append(txt)
    flush()
    for ti, table in enumerate(d.tables, start=1):
        rows = [[c.text.strip() for c in r.cells] for r in table.rows]
        if len(rows) >= 2:
            df = pd.DataFrame(rows[1:], columns=[h or f"col{j}" for j, h in enumerate(rows[0])])
            blocks.extend(_df_to_blocks(df, f"{Path(filename).stem} table {ti}", section=f"Table {ti}"))
    if not blocks:
        raise ValueError("Document is empty.")
    return blocks


# ------------------------------------------------------------------ TXT/MD/HTML
def parse_text(data: bytes, filename: str) -> List[Block]:
    text = data.decode("utf-8", errors="replace")
    return [Block(b, "prose", section=s) for s, b in _split_by_headings(text, looks_like_heading, None)]


def parse_markdown(data: bytes, filename: str) -> List[Block]:
    text = data.decode("utf-8", errors="replace")
    blocks = [
        Block(b, "prose", section=s)
        for s, b in _split_by_headings(text, lambda l: l.lstrip().startswith("#"), None)
    ]
    if not blocks:
        raise ValueError("File is empty.")
    return blocks


def parse_html(data: bytes, filename: str) -> List[Block]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(data.decode("utf-8", errors="replace"), "html.parser")
    for t in soup(["script", "style", "noscript", "nav", "footer"]):
        t.decompose()
    blocks: List[Block] = []
    section: Optional[str] = None
    buf: List[str] = []

    def flush():
        if "".join(buf).strip():
            blocks.append(Block("\n\n".join(buf), "prose", section=section))
        buf.clear()

    root = soup.body or soup
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "pre"]):
        txt = el.get_text(" ", strip=True)
        if not txt:
            continue
        if el.name.startswith("h"):
            flush()
            section = txt
        else:
            buf.append(txt)
    flush()
    if not blocks:
        raise ValueError("No text found in HTML.")
    return blocks


# ------------------------------------------------------------- tables (csv/xlsx/json)
def _clean(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def _df_to_blocks(df: pd.DataFrame, table_name: str, section: Optional[str] = None) -> List[Block]:
    """Each row becomes a self-describing text chunk:
    ``pricing | Row 3 | Plan: Pro | Price: 20 | Seats: 5``"""
    blocks: List[Block] = []
    df = df.dropna(how="all").head(MAX_TABLE_ROWS)
    cols = [str(c).strip() for c in df.columns]
    for n, (_, row) in enumerate(df.iterrows(), start=1):
        cells = [f"{c}: {_clean(v)}" for c, v in zip(cols, row.tolist()) if _clean(v) != ""]
        if not cells:
            continue
        text = f"{table_name} | Row {n} | " + " | ".join(cells)
        blocks.append(Block(text, "row", section=section or table_name))
    return blocks


def parse_table(data: bytes, filename: str) -> List[Block]:
    ext = Path(filename).suffix.lower()
    stem = Path(filename).stem
    if ext == ".csv":
        df = pd.read_csv(io.BytesIO(data), dtype=object, keep_default_na=False, na_values=[""])
        blocks = _df_to_blocks(df, stem)
    elif ext in (".xlsx", ".xls"):
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, dtype=object)
        blocks = []
        for name, df in sheets.items():
            blocks.extend(_df_to_blocks(df, f"{stem} / {name}", section=str(name)))
    elif ext == ".json":
        obj = json.loads(data.decode("utf-8"))
        if isinstance(obj, dict):
            obj = next((v for v in obj.values() if isinstance(v, list)), [obj])
        df = pd.json_normalize(obj)
        blocks = _df_to_blocks(df, stem)
    else:  # pragma: no cover
        raise ValueError(f"Unsupported table type {ext}")
    if not blocks:
        raise ValueError("Table has no data rows.")
    return blocks


PARSERS = {
    "pdf": parse_pdf, "docx": parse_docx, "text": parse_text,
    "markdown": parse_markdown, "html": parse_html, "table": parse_table,
}


def parse(data: bytes, filename: str) -> Tuple[str, List[Block]]:
    kind = detect_type(filename)
    return kind, PARSERS[kind](data, filename)
