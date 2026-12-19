"""Auto-generate extra eval cases from the ingested documents.

* Table rows -> deterministic questions ("In pricing / Plans, what is the Storage GB where Plan is Pro?")
* Prose chunks -> questions written by the local LLM (skipped with the mock provider)
"""
from __future__ import annotations

import json
import random
import re
from typing import List, Optional

from ..config import get_workspace, settings
from ..db import db, rows
from ..generation.llm import LLMUnavailable, get_llm
from .judge import _json

_PROMPT = """Read the passage and write ONE question that can be answered using ONLY this passage, plus a short answer.
Passage:
{text}

Reply with ONLY JSON like {{"question": "...", "answer": "..."}}"""


def _human(col: str) -> str:
    return re.sub(r"\s+", " ", col.replace("_", " ")).strip()


def _role_for(cfg, level: str) -> str:
    for role, levels in cfg.roles.items():
        if level in levels:
            return role
    return cfg.default_role


def generate_synthetic(workspace: str, n_table: int = 10, n_prose: int = 10, seed: int = 7,
                       write: bool = True) -> List[dict]:
    cfg = get_workspace(workspace)
    rnd = random.Random(seed)
    with db() as conn:
        chunks = rows(conn.execute(
            "SELECT id, text, source, doc_type, access_level FROM chunks WHERE workspace=?", (workspace,)))
    if not chunks:
        raise ValueError("No documents ingested in this workspace yet.")

    cases: List[dict] = []
    table_chunks = [c for c in chunks if c["doc_type"] == "table"]
    rnd.shuffle(table_chunks)
    for c in table_chunks:
        if len([x for x in cases if x["id"].startswith("syn-tbl")]) >= n_table:
            break
        parts = c["text"].split(" | ")
        pairs = [p.split(": ", 1) for p in parts[2:] if ": " in p]
        if len(pairs) < 3:
            continue
        id_col, id_val = pairs[0]
        tcol, tval = rnd.choice(pairs[1:])
        if len(tval) > 40 or not tval.strip():
            continue
        cases.append({
            "id": f"syn-tbl-{len(cases) + 1:02d}", "category": "synthetic_table",
            "question": f"In {parts[0]}, what is the {_human(tcol)} where {_human(id_col)} is {id_val}?",
            "role": _role_for(cfg, c["access_level"]), "expected_sources": [c["source"]],
            "must_include": [tval.strip()], "source_chunk": c["id"],
        })

    prose = [c for c in chunks if c["doc_type"] != "table" and len(c["text"]) > 120]
    rnd.shuffle(prose)
    if n_prose and prose and get_llm(cfg).model != "mock-extractive":
        llm = get_llm(cfg, model=cfg.llm.judge_model)
        made = 0
        for c in prose:
            if made >= n_prose:
                break
            try:
                out = _json(llm.chat([{"role": "user", "content": _PROMPT.format(text=c["text"][:900])}],
                                     temperature=0.2, max_tokens=200).text)
            except LLMUnavailable:
                break
            if not out or not out.get("question") or not out.get("answer"):
                continue
            made += 1
            cases.append({
                "id": f"syn-prs-{made:02d}", "category": "synthetic_prose", "question": out["question"].strip(),
                "role": _role_for(cfg, c["access_level"]), "expected_sources": [c["source"]],
                "must_include": [], "reference_answer": str(out["answer"]).strip(), "source_chunk": c["id"],
            })

    if write:
        settings.golden_dir.mkdir(parents=True, exist_ok=True)
        path = settings.golden_dir / f"{workspace}.synthetic.jsonl"
        path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8")
    return cases
