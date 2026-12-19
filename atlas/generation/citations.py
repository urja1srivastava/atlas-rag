"""Parse, validate and renumber [n] citations in model output."""
from __future__ import annotations

import re
from typing import List, Tuple

from .llm import REFUSAL_TEXT

_REFUSAL_MARKERS = ("couldn't find this in the available documents", "could not find this in the available documents")
_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def is_refusal(text: str) -> bool:
    low = (text or "").lower().replace("’", "'")
    return any(m in low for m in _REFUSAL_MARKERS)


def process_citations(answer: str, n_passages: int) -> Tuple[str, List[int], List[int]]:
    """Return (clean_answer, used_passage_numbers_in_order, invalid_numbers_removed).

    * ``[1, 2]`` is expanded to ``[1][2]``
    * numbers outside 1..n_passages are removed
    * remaining citations are renumbered 1..k in order of first appearance;
      ``used`` holds the ORIGINAL passage numbers in that order (so caller can map back).
    """
    invalid: List[int] = []
    order: List[int] = []

    def expand(m: re.Match) -> str:
        nums = [int(x) for x in re.split(r"\s*,\s*", m.group(1))]
        keep = []
        for n in nums:
            if 1 <= n <= n_passages:
                keep.append(n)
            else:
                invalid.append(n)
        return "".join(f"[{n}]" for n in keep)

    text = _CITE.sub(expand, answer or "")
    for m in re.finditer(r"\[(\d+)\]", text):
        n = int(m.group(1))
        if n not in order:
            order.append(n)
    remap = {old: new for new, old in enumerate(order, start=1)}
    text = re.sub(r"\[(\d+)\]", lambda m: f"[{remap[int(m.group(1))]}]", text)
    text = re.sub(r"\s+([.,;:])", r"\1", text)      # tidy " ." left behind by removed cites
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text, order, invalid


def cited_numbers_per_sentence(sentence: str) -> List[int]:
    nums: List[int] = []
    for m in _CITE.finditer(sentence):
        nums += [int(x) for x in re.split(r"\s*,\s*", m.group(1))]
    return nums


def default_refusal(extra: str = "") -> str:
    return f"{REFUSAL_TEXT} {extra}".strip()
