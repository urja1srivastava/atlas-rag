"""Small, dependency-free text helpers shared by retrieval, guardrails and eval."""
from __future__ import annotations

import re
from typing import Iterable, List, Set

STOPWORDS: Set[str] = set(
    """
a about above after again all also am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers
him his how i if in into is it its itself just me more most my myself no nor not now of off on once only or
other our ours out over own same she should so some such than that the their theirs them then there these they
this those through to too under until up very was we were what when where which while who whom why will with
would you your yours yourself many much please tell give let know get got say said according document documents
""".split()
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[.,][0-9]+)*", re.UNICODE)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[\(\"'])|(?<=\])\s+(?=[A-Z])|\n+")
_LEAD_CITE = re.compile(r"^((?:\[\d+(?:\s*,\s*\d+)*\]\s*)+)")
CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def stem(tok: str) -> str:
    """Light suffix stripping so inflections collapse to one token for matching
    (employees/employee, days/day, required/require, policies/policy). Not linguistically
    pretty - it only needs to be consistent between queries and documents."""
    if len(tok) <= 3 or tok.isdigit():
        return tok
    for suf in ("ingly", "edly", "ing", "ed"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            tok = tok[: -len(suf)]
            break
    else:
        if tok.endswith("ies") and len(tok) > 4:
            tok = tok[:-3] + "y"
        elif tok.endswith(("sses", "xes", "zes", "ches", "shes")):
            tok = tok[:-2]
        elif tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
            tok = tok[:-1]
    if len(tok) > 4 and tok.endswith("e"):
        tok = tok[:-1]
    return tok


def tokenize(text: str) -> List[str]:
    """Lowercased, stemmed tokens (stopwords kept)."""
    return [stem(t.lower()) for t in _TOKEN_RE.findall(text or "")]


def content_tokens(text: str) -> List[str]:
    """Stemmed tokens minus stopwords and 1-char words (digits are kept)."""
    out = []
    for raw in _TOKEN_RE.findall(text or ""):
        low = raw.lower()
        if low in STOPWORDS:
            continue
        if len(low) < 2 and not low.isdigit():
            continue
        out.append(stem(low))
    return out


def number_tokens(text: str) -> List[str]:
    return [t.replace(",", "") for t in re.findall(r"\d+(?:[.,]\d+)*", text or "")]


def split_sentences(text: str) -> List[str]:
    """Split into sentences. Citation markers that land at the start of a sentence
    ("... claim. [1] Next one") are moved back onto the sentence they belong to."""
    out: List[str] = []
    for part in (p.strip() for p in _SENT_SPLIT.split(text or "")):
        if not part:
            continue
        m = _LEAD_CITE.match(part)
        if m and out:
            out[-1] = f"{out[-1]} {m.group(1).strip()}"
            part = part[m.end():].strip()
        if part:
            out.append(part)
    return out


def strip_citations(text: str) -> str:
    return re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", text or "").strip()


def coverage(query_tokens: Iterable[str], passage_tokens: Iterable[str]) -> float:
    """Fraction of distinct query content tokens present in the passage."""
    q = set(query_tokens)
    if not q:
        return 0.0
    p = set(passage_tokens)
    return len(q & p) / len(q)


def normalise_for_match(text: str) -> str:
    """Lowercase + collapse whitespace/punctuation; used for must-include checks."""
    t = (text or "").lower().replace(",", "")
    t = re.sub(r"[^\w\s.%$/:-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def truncate(text: str, n: int) -> str:
    text = text or ""
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"
