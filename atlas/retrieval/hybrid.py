"""Hybrid retrieval: dense vectors + BM25, score fusion, optional rerank, relevance gate."""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from rank_bm25 import BM25Okapi

from ..config import RetrievalConfig, WorkspaceConfig
from ..db import db, rows
from ..embeddings import get_embedder
from ..text_utils import content_tokens, coverage
from ..vectorstore import get_store
from . import reranker as reranker_mod


@dataclass
class RetrievedChunk:
    id: str
    doc_id: str
    text: str
    source: str
    page: Optional[int]
    section: Optional[str]
    access_level: str
    vec_score: float = 0.0      # calibrated 0..1
    bm25_score: float = 0.0     # normalised by best hit, 0..1
    score: float = 0.0          # fused
    rerank_score: Optional[float] = None
    coverage: float = 0.0       # query-term coverage, 0..1

    def to_dict(self, text_chars: Optional[int] = None) -> dict:
        d = asdict(self)
        if text_chars is not None:
            d["text"] = self.text[:text_chars]
        return d


@dataclass
class RetrievalResult:
    chunks: List[RetrievedChunk] = field(default_factory=list)
    relevance: float = 0.0
    timings: Dict[str, float] = field(default_factory=dict)
    flags: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# BM25 cache
# --------------------------------------------------------------------------- #
_bm25_cache: Dict[tuple, Tuple[tuple, BM25Okapi, List[str]]] = {}
_bm25_lock = threading.Lock()


def _signature(workspace: str) -> tuple:
    with db() as conn:
        r = conn.execute(
            "SELECT COUNT(*) c, COALESCE(MAX(rowid),0) m, COALESCE(SUM(rowid),0) s FROM chunks WHERE workspace=?",
            (workspace,),
        ).fetchone()
    return (r["c"], r["m"], r["s"])


def _searchable(r: dict) -> str:
    """Text used for lexical matching: the section heading plus the chunk (rows already carry their table name)."""
    if r.get("section") and r.get("doc_type") != "table":
        return f"{r['section']} {r['text']}"
    return r["text"]


def _bm25_for(workspace: str, levels: Sequence[str]) -> Tuple[Optional[BM25Okapi], List[str]]:
    key = (workspace, tuple(sorted(levels)))
    sig = _signature(workspace)
    with _bm25_lock:
        hit = _bm25_cache.get(key)
        if hit and hit[0] == sig:
            return hit[1], hit[2]
    qmarks = ",".join("?" * len(levels))
    with db() as conn:
        recs = rows(conn.execute(
            f"SELECT id, text, section, doc_type FROM chunks WHERE workspace=? AND access_level IN ({qmarks})",
            (workspace, *levels),
        ))
    if not recs:
        return None, []
    ids = [r["id"] for r in recs]
    index = BM25Okapi([content_tokens(_searchable(r)) or ["_"] for r in recs])
    with _bm25_lock:
        _bm25_cache[key] = (sig, index, ids)
    return index, ids


def clear_bm25_cache() -> None:
    with _bm25_lock:
        _bm25_cache.clear()


def _fetch_chunks(ids: Sequence[str]) -> Dict[str, dict]:
    if not ids:
        return {}
    with db() as conn:
        recs = rows(conn.execute(
            f"SELECT * FROM chunks WHERE id IN ({','.join('?' * len(ids))})", tuple(ids)
        ))
    return {r["id"]: r for r in recs}


# --------------------------------------------------------------------------- #
def retrieve(
    cfg: WorkspaceConfig,
    query: str,
    role: str,
    overrides: Optional[dict] = None,
) -> RetrievalResult:
    """Return the top ``final_k`` chunks the given role is allowed to see."""
    rc: RetrievalConfig = cfg.retrieval.model_copy(update=(overrides or {}))
    levels = cfg.allowed_levels(role)
    res = RetrievalResult()
    embedder = get_embedder(cfg.embedding)
    store = get_store(cfg.id, embedder.tag)

    n_cand = max(rc.top_k * 2, rc.top_k)

    t0 = time.perf_counter()
    q_emb = embedder.embed_query(query)
    vec_hits = store.query(q_emb, n_cand, levels)
    res.timings["vector_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    q_tokens = content_tokens(query)
    bm25_hits: List[Tuple[str, float]] = []
    index, ids = _bm25_for(cfg.id, levels)
    if index is not None and q_tokens:
        scores = index.get_scores(q_tokens)
        order = sorted(range(len(ids)), key=lambda i: -scores[i])[:n_cand]
        bm25_hits = [(ids[i], float(scores[i])) for i in order if scores[i] > 0]
    res.timings["bm25_ms"] = (time.perf_counter() - t0) * 1000

    vec_map = {cid: embedder.calibrate(sim) for cid, sim in vec_hits}
    best_bm25 = max((s for _, s in bm25_hits), default=0.0)
    bm_map = {cid: (s / best_bm25 if best_bm25 > 0 else 0.0) for cid, s in bm25_hits}

    candidate_ids = list(dict.fromkeys([*vec_map.keys(), *bm_map.keys()]))
    records = _fetch_chunks(candidate_ids)

    a = rc.hybrid_alpha
    cands: List[RetrievedChunk] = []
    for cid in candidate_ids:
        r = records.get(cid)
        if not r:
            continue
        ch = RetrievedChunk(
            id=cid, doc_id=r["doc_id"], text=r["text"], source=r["source"], page=r["page"],
            section=r["section"], access_level=r["access_level"],
            vec_score=vec_map.get(cid, 0.0), bm25_score=bm_map.get(cid, 0.0),
        )
        ch.score = a * ch.vec_score + (1 - a) * ch.bm25_score
        ch.coverage = coverage(q_tokens, content_tokens(_searchable(r)))
        cands.append(ch)
    cands.sort(key=lambda c: -c.score)
    cands = cands[: rc.top_k]

    if rc.reranker and cands:
        t0 = time.perf_counter()
        try:
            rr = reranker_mod.get_reranker(rc.reranker_model)
            for ch, s in zip(cands, rr.score(query, [c.text for c in cands])):
                ch.rerank_score = s
            cands.sort(key=lambda c: -(c.rerank_score or 0.0))
        except Exception:  # model missing/offline: degrade gracefully, say so in the trace
            res.flags.append("reranker_unavailable")
        res.timings["rerank_ms"] = (time.perf_counter() - t0) * 1000

    res.chunks = cands[: rc.final_k]
    res.relevance = max(
        (max(c.vec_score, c.coverage, c.rerank_score or 0.0) for c in res.chunks), default=0.0
    )
    return res
