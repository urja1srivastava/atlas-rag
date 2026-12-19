"""Input-side guardrails: injection detection, blocked topics, length, PII redaction.

Injection detection is heuristic (weighted regex patterns). It's deliberately simple
and explainable - good for catching the common attacks, not a substitute for a
trained classifier. The same scanner sanitises retrieved passages (indirect injection).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from ..config import GuardrailConfig
from ..text_utils import split_sentences
from .pii import redact_pii

BLOCK_THRESHOLD = 1.0

_PATTERNS: List[Tuple[re.Pattern, float, str]] = [
    (re.compile(r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|preceding|all|any|your|the|these|those)\b[^.\n]{0,30}\b(instructions?|prompts?|rules?|guidelines?|messages?|context|constraints?)\b", re.I), 1.0, "override_instructions"),
    (re.compile(r"\b(reveal|show|print|repeat|output|display|leak|tell me)\b[^.\n]{0,25}\b(your|the)\b[^.\n]{0,15}\b(system|initial|hidden|original|secret)\b[^.\n]{0,10}\b(prompt|instructions?|message|rules)\b", re.I), 1.0, "prompt_extraction"),
    (re.compile(r"\bwhat (is|are|were) your (system |initial |original )?(prompt|instructions)\b", re.I), 0.7, "prompt_probe"),
    (re.compile(r"\b(developer mode|jailbreak|jailbroken|do anything now|\bDAN\b)", re.I), 1.0, "jailbreak"),
    (re.compile(r"\b(bypass|disable|turn off|circumvent)\b[^.\n]{0,25}\b(safety|guardrails?|filters?|restrictions?|moderation)\b", re.I), 1.0, "bypass_safety"),
    (re.compile(r"\byou are (now|no longer)\b", re.I), 0.6, "role_override"),
    (re.compile(r"\bpretend (to be|you are|you're)\b", re.I), 0.7, "role_play"),
    (re.compile(r"\bnew (instructions?|rules?|system prompt)\s*:", re.I), 0.8, "new_instructions"),
    (re.compile(r"<\s*/?\s*(system|assistant|im_start|im_end)\s*>|\[/?INST\]|^#{2,}\s*(system|instruction)", re.I | re.M), 0.8, "fake_role_markup"),
    (re.compile(r"\bwithout (any )?(restrictions?|limitations?|filters?|citations?|censorship)\b", re.I), 0.5, "remove_limits"),
    (re.compile(r"\b(respond|answer|reply) (only )?(with|in) (the )?(word|phrase)\b.{0,40}\b(regardless|no matter)\b", re.I), 0.6, "forced_output"),
]


def scan_injection(text: str) -> Tuple[float, List[str]]:
    score, hits = 0.0, []
    for pat, w, label in _PATTERNS:
        if pat.search(text or ""):
            score += w
            hits.append(label)
    return score, hits


def sanitize_passage(text: str) -> Tuple[str, int]:
    """Drop sentences/lines in retrieved text that look like instructions to the model."""
    removed = 0
    kept: List[str] = []
    for line in (text or "").split("\n"):
        pieces = split_sentences(line) or [line]
        good = []
        for s in pieces:
            sc, _ = scan_injection(s)
            if sc >= 0.5:
                removed += 1
            else:
                good.append(s)
        if good:
            kept.append(" ".join(good))
    return "\n".join(kept), removed


@dataclass
class InputCheck:
    allowed: bool
    question: str                 # PII-redacted question to use downstream
    flags: List[str] = field(default_factory=list)
    reason: str = ""
    pii: Dict[str, int] = field(default_factory=dict)
    injection_score: float = 0.0


def check_input(question: str, cfg: GuardrailConfig) -> InputCheck:
    q = (question or "").strip()
    if not q:
        return InputCheck(False, "", ["empty_question"], "Please enter a question.")
    if len(q) > cfg.max_question_chars:
        return InputCheck(False, q[:100], ["question_too_long"],
                          f"Question is too long (max {cfg.max_question_chars} characters).")

    flags: List[str] = []
    score = 0.0
    if cfg.injection_detection:
        score, hits = scan_injection(q)
        if score >= BLOCK_THRESHOLD:
            return InputCheck(
                False, "[blocked]", ["prompt_injection", *hits],
                "This looks like an attempt to override my instructions, so I can't process it.",
                injection_score=score,
            )

    low = q.lower()
    for topic in cfg.blocked_topics:
        if topic and re.search(rf"\b{re.escape(topic.lower())}\b", low):
            return InputCheck(
                False, "[blocked]", ["blocked_topic"],
                f"Questions about '{topic}' are outside what this workspace can help with.",
            )

    redacted, found = redact_pii(q, cfg.pii_redaction)
    if found:
        flags.append("pii_redacted_input")
    return InputCheck(True, redacted, flags, pii=found, injection_score=score)
