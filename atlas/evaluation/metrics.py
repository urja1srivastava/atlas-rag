"""Evaluation metrics. All have a deterministic implementation (works offline, used in CI);
faithfulness and answer relevance can optionally be scored by an LLM judge (see judge.py)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from ..generation.citations import cited_numbers_per_sentence, is_refusal
from ..guardrails.grounding import SUPPORT_THRESHOLD, groundedness, sentence_support
from ..text_utils import content_tokens, normalise_for_match, split_sentences, strip_citations


# ---------------------------------------------------------------- retrieval quality
def context_recall(retrieved_sources: Sequence[str], expected_sources: Sequence[str]) -> Optional[float]:
    """Share of the expected source documents that appear in the retrieved context."""
    if not expected_sources:
        return None
    got = set(retrieved_sources)
    return sum(1 for s in set(expected_sources) if s in got) / len(set(expected_sources))


def context_precision(retrieved_sources: Sequence[str], expected_sources: Sequence[str]) -> Optional[float]:
    """Share of retrieved passages that come from an expected source document."""
    if not expected_sources or not retrieved_sources:
        return None if not expected_sources else 0.0
    exp = set(expected_sources)
    return sum(1 for s in retrieved_sources if s in exp) / len(retrieved_sources)


# ---------------------------------------------------------------- answer quality
def check_answer_text(answer: str, must_include: Sequence[str], must_not_include: Sequence[str],
                      reference_answer: Optional[str] = None) -> Tuple[bool, List[str], List[str]]:
    """Deterministic correctness: all ``must_include`` present, none of ``must_not_include``.
    With only a ``reference_answer`` we require >=60% of its content words in the answer."""
    norm = normalise_for_match(strip_citations(answer))
    missing = [m for m in must_include if normalise_for_match(m) not in norm]
    leaked = [m for m in must_not_include if normalise_for_match(m) in norm]
    if not must_include and reference_answer:
        ref = set(content_tokens(reference_answer))
        got = set(content_tokens(answer))
        if ref and len(ref & got) / len(ref) < 0.6:
            missing = [f"reference:{reference_answer[:60]}"]
    return (not missing and not leaked), missing, leaked


def faithfulness_deterministic(answer: str, retrieved_texts: Sequence[str]) -> Optional[float]:
    """Fraction of answer sentences supported by ANY retrieved passage (hallucination check)."""
    if not answer or is_refusal(answer):
        return None
    rep = groundedness(answer, {i: t for i, t in enumerate(retrieved_texts, 1)})
    return rep.score if rep.n_sentences else None


def citation_accuracy(answer: str, citations: Sequence[dict], expected_sources: Sequence[str]) -> Optional[float]:
    """Of the sentences that carry a citation, the share whose cited passage(s) really support
    them (and, when labelled, come from an expected source document)."""
    if not citations:
        return None
    by_n: Dict[int, dict] = {c["n"]: c for c in citations}
    total = ok = 0
    for sent in split_sentences(answer):
        nums = [n for n in cited_numbers_per_sentence(sent) if n in by_n]
        if not nums:
            continue
        total += 1
        support = sentence_support(sent, [by_n[n]["text"] for n in nums])
        src_ok = (not expected_sources) or any(by_n[n]["source"] in expected_sources for n in nums)
        ok += int(support >= SUPPORT_THRESHOLD and src_ok)
    return ok / total if total else None


def answer_relevance_embedding(embedder, question: str, answer: str) -> Optional[float]:
    """Cosine(question, answer) mapped to 0..1 with the embedder's calibration."""
    if not answer or is_refusal(answer):
        return None
    import numpy as np

    q = embedder.embed_query(question)
    a = embedder.embed_documents([strip_citations(answer)])[0]
    cos = float(np.dot(q, a) / (np.linalg.norm(q) * np.linalg.norm(a) + 1e-9))
    return embedder.calibrate(cos)


def mean(xs: Sequence[Optional[float]]) -> Optional[float]:
    vals = [x for x in xs if x is not None]
    return round(sum(vals) / len(vals), 4) if vals else None
