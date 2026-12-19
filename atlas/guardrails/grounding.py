"""Groundedness check: is each answer sentence supported by the passages it cites?

Deterministic and fast (no extra LLM call). A sentence is supported when enough of its
content words appear in its cited passages AND every number it states appears there too
(numbers are where small models hallucinate most).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from ..generation.citations import cited_numbers_per_sentence, is_refusal
from ..text_utils import content_tokens, number_tokens, split_sentences, strip_citations

SUPPORT_THRESHOLD = 0.4


@dataclass
class GroundednessReport:
    score: float = 1.0
    n_sentences: int = 0
    unsupported: List[str] = field(default_factory=list)
    details: List[dict] = field(default_factory=list)


def sentence_support(sentence: str, passage_texts: Sequence[str]) -> float:
    clean = strip_citations(sentence)
    toks = set(content_tokens(clean))
    if len(toks) < 2:
        return 1.0  # too short to judge ("Yes.", "See below:")
    blob = "\n".join(passage_texts)
    ptoks = set(content_tokens(blob))
    pnums = set(number_tokens(blob))
    if any(n not in pnums for n in number_tokens(clean)):
        return 0.0
    return len(toks & ptoks) / len(toks)


def groundedness(answer: str, passages: Dict[int, str], support_threshold: float = SUPPORT_THRESHOLD) -> GroundednessReport:
    """``passages`` maps the (post-renumbering) citation number -> passage text."""
    rep = GroundednessReport()
    if is_refusal(answer):
        return rep
    all_texts = list(passages.values())
    supported = 0
    for sent in split_sentences(answer):
        plain = strip_citations(sent).lstrip("-*• ").strip()
        if len(plain) < 4 or plain.endswith("?"):
            continue
        cited = [passages[n] for n in cited_numbers_per_sentence(sent) if n in passages]
        sup = sentence_support(sent, cited or all_texts)
        ok = sup >= support_threshold
        rep.n_sentences += 1
        supported += int(ok)
        rep.details.append({"sentence": plain, "support": round(sup, 3), "supported": ok, "cited": bool(cited)})
        if not ok:
            rep.unsupported.append(plain)
    rep.score = supported / rep.n_sentences if rep.n_sentences else 1.0
    return rep
