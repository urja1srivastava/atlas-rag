"""SQLite persistence: documents, chunk metadata, traces, feedback, eval runs."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional

from .config import settings

_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    workspace TEXT NOT NULL,
    filename TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    access_level TEXT NOT NULL DEFAULT 'public',
    content_hash TEXT NOT NULL,
    n_chunks INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ready',
    error TEXT,
    ingested_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_docs_ws ON documents(workspace);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    workspace TEXT NOT NULL,
    text TEXT NOT NULL,
    source TEXT NOT NULL,
    page INTEGER,
    section TEXT,
    doc_type TEXT,
    access_level TEXT NOT NULL DEFAULT 'public',
    FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_chunks_ws ON chunks(workspace);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);

CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    workspace TEXT NOT NULL,
    role TEXT,
    question TEXT,
    rewritten_query TEXT,
    answer TEXT,
    prompt_version TEXT,
    model TEXT,
    status TEXT,              -- answered | refused | blocked | error
    flags TEXT,               -- json list of guardrail flags
    total_ms REAL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    top_score REAL,
    payload TEXT              -- json: retrieved chunks, citations, groundedness
);
CREATE INDEX IF NOT EXISTS idx_traces_ws ON traces(workspace, created_at);

CREATE TABLE IF NOT EXISTS spans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL,
    name TEXT NOT NULL,
    start_ms REAL NOT NULL,
    duration_ms REAL NOT NULL,
    meta TEXT,
    FOREIGN KEY(trace_id) REFERENCES traces(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL,
    rating INTEGER NOT NULL,   -- 1 up, -1 down
    comment TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    workspace TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    label TEXT,
    config TEXT,               -- json (reranker on/off, model, ...)
    n_cases INTEGER,
    metrics TEXT,              -- json summary
    status TEXT NOT NULL DEFAULT 'done',   -- running | done | error
    error TEXT
);

CREATE TABLE IF NOT EXISTS eval_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    case_id TEXT,
    category TEXT,
    question TEXT,
    answer TEXT,
    passed INTEGER,
    scores TEXT,               -- json
    detail TEXT,               -- json (retrieved ids, citations, ...)
    FOREIGN KEY(run_id) REFERENCES eval_runs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_evalres_run ON eval_results(run_id);
"""


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(settings.db_path), timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db() -> None:
    with _lock:
        conn = _connect()
        try:
            conn.executescript(SCHEMA)
            conn.commit()
        finally:
            conn.close()


@contextmanager
def db():
    init_db_once()
    conn = _connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


_initialised: Dict[str, bool] = {}


def init_db_once() -> None:
    key = str(settings.db_path)
    if not _initialised.get(key):
        init_db()
        _initialised[key] = True


def rows(cursor: sqlite3.Cursor) -> List[Dict[str, Any]]:
    return [dict(r) for r in cursor.fetchall()]


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def loads(text: Optional[str], default: Any = None) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return default


def chunked(seq: Iterable[Any], n: int):
    buf: List[Any] = []
    for x in seq:
        buf.append(x)
        if len(buf) >= n:
            yield buf
            buf = []
    if buf:
        yield buf
