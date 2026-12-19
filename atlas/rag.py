"""The RAG orchestrator: guardrails -> rewrite -> retrieve -> gate -> generate -> validate -> trace."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .config import WorkspaceConfig, get_workspace
from .generation import LLMUnavailable, get_llm, prompt_manager
from .generation.citations import is_refusal, process_citations
from .generation.llm import REFUSAL_TEXT
from .guardrails import check_input, groundedness, redact_pii, sanitize_passage, scan_injection
from .observability import Trace, save_trace
from .retrieval import RetrievedChunk, retrieve
from .text_utils import truncate

NO_CONTEXT_MSG = (
    f"{REFUSAL_TEXT} Try rephrasing the question, or check that the relevant document has been added "
    "to this workspace (and that your role can access it)."
)


def _citation_dict(n: int, c: RetrievedChunk) -> dict:
    return {
        "n": n, "chunk_id": c.id, "doc_id": c.doc_id, "source": c.source, "page": c.page,
        "section": c.section, "text": c.text, "score": round(c.score, 3),
        "access_level": c.access_level,
    }


def ask(
    workspace: str,
    question: str,
    role: Optional[str] = None,
    history: Optional[List[dict]] = None,
    prompt_version: Optional[str] = None,
    overrides: Optional[dict] = None,
    save: bool = True,
    cfg: Optional[WorkspaceConfig] = None,
) -> Dict[str, Any]:
    """Answer ``question`` from the workspace's documents. Always returns a result dict
    (status: answered | refused | blocked | error) and, when ``save``, persists a trace."""
    cfg = cfg or get_workspace(workspace)
    role = role or cfg.default_role
    if role not in cfg.roles:
        raise ValueError(f"Unknown role '{role}'. Available: {', '.join(cfg.roles)}")
    version = prompt_version or cfg.prompt_version
    g = cfg.guardrails
    tr = Trace(workspace, question, role)

    flags: List[str] = []
    status = "answered"
    answer = ""
    citations: List[dict] = []
    retrieved: List[RetrievedChunk] = []
    standalone = question
    ground_score: Optional[float] = None
    ground_detail: List[dict] = []
    relevance = 0.0
    p_tok = c_tok = 0
    model_name = ""

    def finish() -> Dict[str, Any]:
        top = max((c.score for c in retrieved), default=0.0)
        payload = {
            "retrieved": [c.to_dict(text_chars=300) for c in retrieved],
            "citations": [{k: v for k, v in c.items() if k != "text"} for c in citations],
            "groundedness": ground_score, "groundedness_detail": ground_detail, "relevance": relevance,
        }
        if save:
            save_trace(
                tr, answer=answer, status=status, flags=flags, prompt_version=version, model=model_name,
                rewritten_query=standalone, prompt_tokens=p_tok, completion_tokens=c_tok, top_score=top, payload=payload,
            )
        return {
            "answer": answer, "status": status, "citations": citations, "flags": flags, "trace_id": tr.id,
            "prompt_version": version, "model": model_name, "groundedness": ground_score,
            "relevance": round(relevance, 3), "rewritten_query": standalone, "timings": tr.stage_ms(),
            "total_ms": round(tr.total_ms, 1), "tokens": {"prompt": p_tok, "completion": c_tok},
            "retrieved": [c.to_dict(text_chars=400) for c in retrieved],
        }

    # ---- 1. input guardrails -------------------------------------------------
    with tr.span("input_guardrails"):
        chk = check_input(question, g)
    flags += chk.flags
    tr.question = chk.question if chk.question else question  # never store raw PII in traces
    if not chk.allowed:
        status, answer = "blocked", chk.reason
        return finish()
    q = chk.question

    # ---- 2. query rewrite (follow-ups) --------------------------------------
    llm = get_llm(cfg)
    model_name = llm.model
    standalone = q
    clean_hist = [
        {"role": m["role"], "content": redact_pii(m["content"], g.pii_redaction)[0]}
        for m in (history or []) if m.get("role") in ("user", "assistant") and m.get("content")
    ][-4:]
    if cfg.retrieval.query_rewrite and clean_hist:
        with tr.span("rewrite"):
            try:
                standalone = llm.rewrite_query(q, clean_hist)
            except LLMUnavailable as exc:
                status, answer = "error", str(exc)
                flags.append("llm_unavailable")
                return finish()

    # ---- 3. retrieve --------------------------------------------------------
    with tr.span("retrieve") as sp:
        t_start = tr.now_ms()
        rr = retrieve(cfg, standalone, role, overrides)
        sp["n_chunks"] = len(rr.chunks)
    for name, ms in rr.timings.items():
        tr.add_child(t_start, name.replace("_ms", ""), ms)
    flags += rr.flags
    relevance = rr.relevance
    retrieved = rr.chunks

    # indirect-injection defence: strip instruction-like sentences from retrieved text
    if g.injection_detection:
        cleaned: List[RetrievedChunk] = []
        for c in retrieved:
            text, removed = sanitize_passage(c.text)
            if removed:
                flags.append("indirect_injection_sanitized")
                c.text = text
            if c.text.strip():
                cleaned.append(c)
        retrieved = cleaned
        flags = list(dict.fromkeys(flags))

    # ---- 4. relevance gate --------------------------------------------------
    min_score = (overrides or {}).get("min_score", cfg.retrieval.min_score)
    if not retrieved or relevance < min_score:
        status, answer = "refused", NO_CONTEXT_MSG
        flags.append("no_relevant_context")
        return finish()

    # ---- 5/6. generate + validate (one strict retry) ------------------------
    min_ground = g.groundedness_threshold
    final_text: Optional[str] = None
    for attempt in (0, 1):
        strict = attempt == 1
        messages = prompt_manager.render(version, cfg, q if standalone == q else standalone, retrieved, clean_hist, strict=strict)
        with tr.span("generate_retry" if strict else "generate") as sp:
            try:
                res = llm.chat(messages, meta={"passages": [c.text for c in retrieved], "question": standalone})
            except LLMUnavailable as exc:
                status, answer = "error", str(exc)
                flags.append("llm_unavailable")
                return finish()
            sp["tokens"] = res.prompt_tokens + res.completion_tokens
        p_tok += res.prompt_tokens
        c_tok += res.completion_tokens

        with tr.span("output_guardrails") as sp:
            text, used, invalid = process_citations(res.text, len(retrieved))
            if invalid:
                flags.append("invalid_citation_removed")
            if is_refusal(text):
                final_text, status = text, "refused"
                break
            problem = None
            if g.require_citations and not used:
                problem = "missing_citations"
            else:
                passages = {new: retrieved[old - 1].text for new, old in enumerate(used, start=1)}
                rep = groundedness(text, passages or {i: c.text for i, c in enumerate(retrieved, 1)})
                ground_score, ground_detail = round(rep.score, 3), rep.details
                if rep.score < min_ground:
                    problem = "low_groundedness"
            sp["problem"] = problem
        if problem is None or (problem == "low_groundedness" and g.groundedness_action == "warn"):
            if problem:
                flags.append("low_groundedness_warning")
            final_text = text
            citations = [_citation_dict(new, retrieved[old - 1]) for new, old in enumerate(used, start=1)]
            break
        flags.append(problem)
        if strict:  # second failure -> safe fallback
            flags.append("ungrounded_answer_blocked" if problem == "low_groundedness" else "citation_enforced_refusal")
            status, answer = "refused", NO_CONTEXT_MSG
            return finish()

    if final_text is None:  # defensive
        status, answer = "refused", NO_CONTEXT_MSG
        return finish()

    # ---- 7. output PII scan ---------------------------------------------------
    final_text, found = redact_pii(final_text, g.pii_redaction)
    if found:
        flags.append("pii_redacted_output")
    answer = final_text
    if status == "refused":
        citations = []
    flags = list(dict.fromkeys(flags))
    return finish()
