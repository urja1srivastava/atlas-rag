"""Regex-based PII detection / redaction (email, phone, aadhaar, credit card, PAN, SSN)."""
from __future__ import annotations

import re
from typing import Dict, Iterable, Tuple


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


_CARD = re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])")
_AADHAAR = re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)")
_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_PHONE = re.compile(
    r"(?<![\w.])(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\d)"          # India mobile
    r"|(?<![\w.])\+\d{1,3}[ -]?\(?\d{2,4}\)?[ -]?\d{3,4}[ -]?\d{3,4}(?!\d)"  # international
    r"|(?<![\w.])\(?\d{3}\)?[ -]\d{3}[ -]\d{4}(?!\d)"                  # US style
)

LABELS = {
    "credit_card": "[CARD]", "aadhaar": "[AADHAAR]", "ssn": "[SSN]", "pan": "[PAN]",
    "email": "[EMAIL]", "phone": "[PHONE]",
}
ORDER = ["credit_card", "aadhaar", "ssn", "pan", "email", "phone"]


def redact_pii(text: str, types: Iterable[str]) -> Tuple[str, Dict[str, int]]:
    """Return (redacted_text, {type: count}). Only the listed ``types`` are touched."""
    wanted = set(types)
    found: Dict[str, int] = {}
    out = text or ""

    def sub(kind: str, pattern: re.Pattern, validator=None):
        nonlocal out
        count = 0

        def repl(m: re.Match) -> str:
            nonlocal count
            raw = m.group(0)
            if validator and not validator(re.sub(r"\D", "", raw)):
                return raw
            count += 1
            return LABELS[kind]

        out = pattern.sub(repl, out)
        if count:
            found[kind] = found.get(kind, 0) + count

    for kind in ORDER:
        if kind not in wanted:
            continue
        if kind == "credit_card":
            sub(kind, _CARD, lambda d: 13 <= len(d) <= 19 and _luhn_ok(d))
        elif kind == "aadhaar":
            sub(kind, _AADHAAR, lambda d: len(d) == 12)
        elif kind == "ssn":
            sub(kind, _SSN)
        elif kind == "pan":
            sub(kind, _PAN)
        elif kind == "email":
            sub(kind, _EMAIL)
        elif kind == "phone":
            sub(kind, _PHONE)
    return out, found
