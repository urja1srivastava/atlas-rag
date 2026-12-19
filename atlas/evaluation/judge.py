"""Optional LLM-as-judge scoring (local Ollama model). Falls back to deterministic metrics on any failure."""
from __future__ import annotations

import json
import re
from typing import Optional, Sequence

from ..generation.llm import LLMClient
from ..text_utils import truncate

_FAITH_PROMPT = """You are a strict fact-checker. Given CONTEXT passages and an ANSWER, split the ANSWER into its factual claims and decide for each whether the CONTEXT supports it.

CONTEXT:
{context}

ANSWER:
{answer}

Reply with ONLY JSON like {{"claims": [{{"claim": "...", "supported": true}}]}}"""

_REL_PROMPT = """Rate how well the ANSWER addresses the QUESTION on a scale of 1 (irrelevant) to 5 (fully answers it).
QUESTION: {question}
ANSWER: {answer}
Reply with ONLY a JSON object like {{"score": 4}}"""


def _json(text: str) -> Optional[dict]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class LLMJudge:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def faithfulness(self, answer: str, contexts: Sequence[str]) -> Optional[float]:
        ctx = "\n\n".join(f"[{i}] {truncate(c, 700)}" for i, c in enumerate(contexts, 1))
        out = _json(self.llm.chat([{"role": "user", "content": _FAITH_PROMPT.format(context=ctx, answer=answer)}],
                                  temperature=0.0, max_tokens=500).text)
        claims = (out or {}).get("claims")
        if not isinstance(claims, list) or not claims:
            return None
        return sum(1 for c in claims if isinstance(c, dict) and c.get("supported") is True) / len(claims)

    def relevance(self, question: str, answer: str) -> Optional[float]:
        out = _json(self.llm.chat([{"role": "user", "content": _REL_PROMPT.format(question=question, answer=answer)}],
                                  temperature=0.0, max_tokens=40).text)
        try:
            s = float((out or {})["score"])
        except (KeyError, TypeError, ValueError):
            return None
        return min(1.0, max(0.0, (s - 1) / 4))
