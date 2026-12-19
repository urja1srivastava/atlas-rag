"""Recursive prose chunking (paragraph -> sentence -> hard split) with overlap."""
from __future__ import annotations

import re
from typing import List

_SENT = re.compile(r"(?<=[.!?])\s+")


def _units(text: str, size: int) -> List[str]:
    units: List[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            units.append(para)
            continue
        for sent in _SENT.split(para):
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) <= size:
                units.append(sent)
            else:  # hard split very long runs
                for i in range(0, len(sent), size):
                    units.append(sent[i : i + size])
    return units


def split_text(text: str, size: int = 500, overlap: int = 80) -> List[str]:
    """Greedy-pack units up to ``size`` chars; seed each new chunk with trailing
    units of the previous one (up to ``overlap`` chars) so context isn't cut cold."""
    size = max(size, 50)
    overlap = max(0, min(overlap, size // 2))
    units = _units(text, size)
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for u in units:
        add = len(u) + (1 if cur else 0)
        if cur and cur_len + add > size:
            chunks.append("\n".join(cur))
            # build overlap seed
            seed: List[str] = []
            seed_len = 0
            for prev in reversed(cur):
                if seed_len + len(prev) + 1 > overlap:
                    break
                seed.insert(0, prev)
                seed_len += len(prev) + 1
            cur, cur_len = list(seed), sum(len(s) + 1 for s in seed)
            add = len(u) + (1 if cur else 0)
        cur.append(u)
        cur_len += add
    if cur:
        tail = "\n".join(cur)
        if not chunks or tail != chunks[-1]:
            chunks.append(tail)
    return [c.strip() for c in chunks if c.strip()]
