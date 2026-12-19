"""Ingestion: parse -> chunk -> embed -> store (SQLite metadata + vector store)."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from ..config import WorkspaceConfig, get_workspace
from ..db import db, rows
from ..embeddings import get_embedder
from ..vectorstore import get_store
from .chunking import split_text
from .parsers import parse


@dataclass
class IngestResult:
    filename: str
    status: str            # ingested | replaced | skipped_duplicate | unchanged | failed
    n_chunks: int = 0
    doc_id: str = ""
    message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _doc_id(workspace: str, filename: str) -> str:
    return hashlib.sha1(f"{workspace}::{filename}".encode()).hexdigest()[:12]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _levels(cfg: WorkspaceConfig) -> List[str]:
    out: List[str] = []
    for lv in cfg.roles.values():
        for x in lv:
            if x not in out:
                out.append(x)
    return out


def ingest_bytes(workspace: str, filename: str, data: bytes, access_level: str = "public") -> IngestResult:
    cfg = get_workspace(workspace)
    filename = Path(filename).name
    if access_level not in _levels(cfg):
        return IngestResult(filename, "failed", message=f"Unknown access level '{access_level}'. Use one of {_levels(cfg)}.")

    content_hash = hashlib.sha256(data).hexdigest()
    doc_id = _doc_id(workspace, filename)

    with db() as conn:
        same_name = conn.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        dup = conn.execute(
            "SELECT filename FROM documents WHERE workspace=? AND content_hash=? AND id!=?",
            (workspace, content_hash, doc_id),
        ).fetchone()
    if same_name and same_name["content_hash"] == content_hash and same_name["access_level"] == access_level:
        return IngestResult(filename, "unchanged", same_name["n_chunks"], doc_id, "Already ingested, content identical.")
    if dup:
        return IngestResult(filename, "skipped_duplicate", 0, "", f"Same content already ingested as '{dup['filename']}'.")

    try:
        doc_type, blocks = parse(data, filename)
    except Exception as exc:  # parser errors are user-facing
        return IngestResult(filename, "failed", message=str(exc))

    texts: List[str] = []
    meta: List[dict] = []
    for b in blocks:
        if b.kind == "row":
            pieces = [b.text]
        else:
            pieces = split_text(b.text, cfg.chunking.prose.size, cfg.chunking.prose.overlap)
        for piece in pieces:
            texts.append(piece)
            meta.append({"page": b.page, "section": b.section, "kind": b.kind})
    if not texts:
        return IngestResult(filename, "failed", message="No text chunks produced.")

    embedder = get_embedder(cfg.embedding)
    store = get_store(workspace, embedder.tag)
    try:
        # contextual chunk headers: the section heading is embedded with the chunk (not stored in its text)
        embeddings = embedder.embed_documents(
            [f"{m['section']}\n{t}" if (m["section"] and m["kind"] != "row") else t for t, m in zip(texts, meta)]
        )
    except Exception as exc:
        return IngestResult(filename, "failed", message=f"Embedding failed: {exc}")

    replaced = same_name is not None
    if replaced:
        _remove(workspace, doc_id, store)

    chunk_ids = [f"{doc_id}:{i}" for i in range(len(texts))]
    with db() as conn:
        conn.execute(
            "INSERT INTO documents(id, workspace, filename, doc_type, access_level, content_hash, n_chunks, status, ingested_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (doc_id, workspace, filename, doc_type, access_level, content_hash, len(texts), "ready", _now()),
        )
        conn.executemany(
            "INSERT INTO chunks(id, doc_id, workspace, text, source, page, section, doc_type, access_level)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (cid, doc_id, workspace, t, filename, m["page"], m["section"], doc_type, access_level)
                for cid, t, m in zip(chunk_ids, texts, meta)
            ],
        )
    store.add(
        chunk_ids,
        embeddings,
        [{"doc_id": doc_id, "access_level": access_level, "source": filename} for _ in chunk_ids],
    )
    return IngestResult(filename, "replaced" if replaced else "ingested", len(texts), doc_id)


def ingest_file(workspace: str, path: Path, access_level: str = "public") -> IngestResult:
    path = Path(path)
    return ingest_bytes(workspace, path.name, path.read_bytes(), access_level)


def ingest_directory(workspace: str, directory: Path) -> List[IngestResult]:
    """Ingest every supported file. An optional ``access.yaml`` maps filename -> access level."""
    directory = Path(directory)
    levels: Dict[str, str] = {}
    manifest = directory / "access.yaml"
    if manifest.exists():
        levels = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    results = []
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix.lower() in {".pdf", ".docx", ".txt", ".md", ".html", ".htm", ".csv", ".xlsx", ".json"}:
            results.append(ingest_file(workspace, p, levels.get(p.name, "public")))
    return results


def _remove(workspace: str, doc_id: str, store=None) -> None:
    if store is None:
        cfg = get_workspace(workspace)
        store = get_store(workspace, get_embedder(cfg.embedding).tag)
    store.delete_doc(doc_id)
    with db() as conn:
        conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))


def delete_document(doc_id: str) -> bool:
    with db() as conn:
        row = conn.execute("SELECT workspace FROM documents WHERE id=?", (doc_id,)).fetchone()
    if not row:
        return False
    _remove(row["workspace"], doc_id)
    return True


def list_documents(workspace: Optional[str] = None) -> List[dict]:
    with db() as conn:
        if workspace:
            cur = conn.execute("SELECT * FROM documents WHERE workspace=? ORDER BY filename", (workspace,))
        else:
            cur = conn.execute("SELECT * FROM documents ORDER BY workspace, filename")
        return rows(cur)
