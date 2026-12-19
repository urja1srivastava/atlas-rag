"""Per-request tracing (stage spans, tokens, flags) + aggregate metrics, all in SQLite."""
from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from ..db import db, dumps, loads, rows


class Trace:
    def __init__(self, workspace: str, question: str, role: str):
        self.id = uuid.uuid4().hex[:12]
        self.workspace = workspace
        self.question = question
        self.role = role
        self.created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._t0 = time.perf_counter()
        self.spans: List[Dict[str, Any]] = []

    def now_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000

    @contextmanager
    def span(self, name: str, **meta):
        start = self.now_ms()
        info: Dict[str, Any] = dict(meta)
        try:
            yield info
        finally:
            self.spans.append({"name": name, "start_ms": start, "duration_ms": self.now_ms() - start, "meta": info})

    def add_child(self, parent_start_ms: float, name: str, duration_ms: float, **meta) -> None:
        """Record a sub-stage whose duration was measured elsewhere (e.g. vector vs BM25)."""
        self.spans.append({"name": name, "start_ms": parent_start_ms, "duration_ms": duration_ms, "meta": meta})

    @property
    def total_ms(self) -> float:
        return self.now_ms()

    def stage_ms(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for s in self.spans:
            out[s["name"]] = out.get(s["name"], 0.0) + s["duration_ms"]
        return {k: round(v, 1) for k, v in out.items()}


def save_trace(trace: Trace, *, answer: str, status: str, flags: List[str], prompt_version: str, model: str,
               rewritten_query: str, prompt_tokens: int, completion_tokens: int, top_score: float,
               payload: Dict[str, Any]) -> None:
    with db() as conn:
        conn.execute(
            "INSERT INTO traces(id, created_at, workspace, role, question, rewritten_query, answer, prompt_version,"
            " model, status, flags, total_ms, prompt_tokens, completion_tokens, top_score, payload)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (trace.id, trace.created_at, trace.workspace, trace.role, trace.question, rewritten_query, answer,
             prompt_version, model, status, dumps(flags), trace.total_ms, prompt_tokens, completion_tokens,
             top_score, dumps(payload)),
        )
        conn.executemany(
            "INSERT INTO spans(trace_id, name, start_ms, duration_ms, meta) VALUES (?,?,?,?,?)",
            [(trace.id, s["name"], s["start_ms"], s["duration_ms"], dumps(s["meta"])) for s in trace.spans],
        )


def get_trace(trace_id: str) -> Optional[dict]:
    with db() as conn:
        r = conn.execute("SELECT * FROM traces WHERE id=?", (trace_id,)).fetchone()
        if not r:
            return None
        t = dict(r)
        t["flags"] = loads(t["flags"], [])
        t["payload"] = loads(t["payload"], {})
        spans = rows(conn.execute("SELECT name, start_ms, duration_ms, meta FROM spans WHERE trace_id=? ORDER BY start_ms", (trace_id,)))
        for s in spans:
            s["meta"] = loads(s["meta"], {})
        t["spans"] = spans
        fb = rows(conn.execute("SELECT rating, comment, created_at FROM feedback WHERE trace_id=?", (trace_id,)))
        t["feedback"] = fb
    return t


def list_traces(workspace: Optional[str] = None, limit: int = 50, status: Optional[str] = None) -> List[dict]:
    q = ("SELECT id, created_at, workspace, role, question, status, flags, total_ms, prompt_version, model,"
         " prompt_tokens, completion_tokens, top_score FROM traces")
    where, args = [], []
    if workspace:
        where.append("workspace=?"); args.append(workspace)
    if status:
        where.append("status=?"); args.append(status)
    if where:
        q += " WHERE " + " AND ".join(where)
    q += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
    args.append(limit)
    with db() as conn:
        out = rows(conn.execute(q, args))
    for r in out:
        r["flags"] = loads(r["flags"], [])
    return out


def add_feedback(trace_id: str, rating: int, comment: str = "") -> bool:
    with db() as conn:
        if not conn.execute("SELECT 1 FROM traces WHERE id=?", (trace_id,)).fetchone():
            return False
        conn.execute(
            "INSERT INTO feedback(trace_id, rating, comment, created_at) VALUES (?,?,?,?)",
            (trace_id, 1 if rating > 0 else -1, comment, datetime.now(timezone.utc).isoformat(timespec="seconds")),
        )
    return True


def metrics_summary(workspace: Optional[str] = None, hours: int = 24 * 7) -> dict:
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="seconds")
    where, args = "created_at >= ?", [since]
    if workspace:
        where += " AND workspace=?"; args.append(workspace)
    with db() as conn:
        traces = rows(conn.execute(
            f"SELECT id, created_at, status, flags, total_ms, prompt_tokens, completion_tokens FROM traces WHERE {where} ORDER BY created_at", args))
        spans = rows(conn.execute(
            f"SELECT s.name, s.duration_ms FROM spans s JOIN traces t ON t.id=s.trace_id WHERE t.{where.replace('created_at', 'created_at')}", args))
        fb = rows(conn.execute(
            f"SELECT f.rating FROM feedback f JOIN traces t ON t.id=f.trace_id WHERE t.{where}", args))

    n = len(traces)
    lat = np.array([t["total_ms"] for t in traces]) if n else np.array([])
    status_counts: Dict[str, int] = {}
    flag_counts: Dict[str, int] = {}
    for t in traces:
        status_counts[t["status"]] = status_counts.get(t["status"], 0) + 1
        for f in loads(t["flags"], []):
            flag_counts[f] = flag_counts.get(f, 0) + 1
    stage: Dict[str, List[float]] = {}
    for s in spans:
        stage.setdefault(s["name"], []).append(s["duration_ms"])
    up = sum(1 for f in fb if f["rating"] > 0)
    down = sum(1 for f in fb if f["rating"] < 0)
    answerable = status_counts.get("answered", 0) + status_counts.get("refused", 0)
    return {
        "window_hours": hours,
        "n_requests": n,
        "latency_ms": {
            "p50": round(float(np.percentile(lat, 50)), 1) if n else 0.0,
            "p95": round(float(np.percentile(lat, 95)), 1) if n else 0.0,
            "mean": round(float(lat.mean()), 1) if n else 0.0,
        },
        "stage_avg_ms": {k: round(float(np.mean(v)), 1) for k, v in stage.items()},
        "status_counts": status_counts,
        "flag_counts": dict(sorted(flag_counts.items(), key=lambda kv: -kv[1])),
        "refusal_rate": round(status_counts.get("refused", 0) / answerable, 3) if answerable else 0.0,
        "blocked_count": status_counts.get("blocked", 0),
        "tokens": {
            "prompt": int(sum(t["prompt_tokens"] or 0 for t in traces)),
            "completion": int(sum(t["completion_tokens"] or 0 for t in traces)),
        },
        "feedback": {"up": up, "down": down, "ratio": round(up / (up + down), 3) if (up + down) else None},
        "timeseries": [{"created_at": t["created_at"], "total_ms": t["total_ms"], "status": t["status"]} for t in traces[-300:]],
    }
