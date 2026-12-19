"""Vector stores. Chroma (persistent) is the default; a NumPy store is used for tests.

Chunk text lives in SQLite; the vector store only holds ids, embeddings and the
metadata needed for filtering (access level, doc id).
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import settings


class VectorStore:
    def add(self, ids: Sequence[str], embeddings: np.ndarray, metadatas: Sequence[dict]) -> None: ...
    def delete_doc(self, doc_id: str) -> None: ...
    def query(self, embedding: np.ndarray, k: int, allowed_levels: Sequence[str]) -> List[Tuple[str, float]]: ...
    def count(self) -> int: ...
    def reset(self) -> None: ...


# --------------------------------------------------------------------------- #
class NumpyStore(VectorStore):
    """Brute-force cosine search, persisted to storage/numpy/<name>.{npy,json}."""

    def __init__(self, name: str):
        self.dir = settings.storage_dir / "numpy"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self._lock = threading.Lock()
        self.ids: List[str] = []
        self.meta: List[dict] = []
        self.mat = np.zeros((0, 0), dtype=np.float32)
        self._load()

    @property
    def _npy(self) -> Path:
        return self.dir / f"{self.name}.npy"

    @property
    def _json(self) -> Path:
        return self.dir / f"{self.name}.json"

    def _load(self) -> None:
        if self._npy.exists() and self._json.exists():
            self.mat = np.load(self._npy)
            blob = json.loads(self._json.read_text(encoding="utf-8"))
            self.ids, self.meta = blob["ids"], blob["meta"]

    def _save(self) -> None:
        np.save(self._npy, self.mat)
        self._json.write_text(json.dumps({"ids": self.ids, "meta": self.meta}), encoding="utf-8")

    def add(self, ids, embeddings, metadatas) -> None:
        with self._lock:
            emb = np.asarray(embeddings, dtype=np.float32)
            self.mat = emb if self.mat.size == 0 else np.vstack([self.mat, emb])
            self.ids.extend(ids)
            self.meta.extend(metadatas)
            self._save()

    def delete_doc(self, doc_id: str) -> None:
        with self._lock:
            keep = [i for i, m in enumerate(self.meta) if m.get("doc_id") != doc_id]
            self.ids = [self.ids[i] for i in keep]
            self.meta = [self.meta[i] for i in keep]
            self.mat = self.mat[keep] if keep else np.zeros((0, 0), dtype=np.float32)
            self._save()

    def query(self, embedding, k, allowed_levels):
        with self._lock:
            if not self.ids:
                return []
            mask = np.array([m.get("access_level") in allowed_levels for m in self.meta])
            if not mask.any():
                return []
            sims = self.mat @ np.asarray(embedding, dtype=np.float32)
            sims = np.where(mask, sims, -np.inf)
            order = np.argsort(-sims)[:k]
            return [(self.ids[i], float(sims[i])) for i in order if np.isfinite(sims[i])]

    def count(self) -> int:
        return len(self.ids)

    def reset(self) -> None:
        with self._lock:
            self.ids, self.meta, self.mat = [], [], np.zeros((0, 0), dtype=np.float32)
            self._save()


# --------------------------------------------------------------------------- #
class ChromaStore(VectorStore):
    def __init__(self, name: str):
        import chromadb

        path = settings.storage_dir / "chroma"
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(path))
        self._col = self._client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
        self._name = name

    def add(self, ids, embeddings, metadatas) -> None:
        for s in range(0, len(ids), 256):
            self._col.add(
                ids=list(ids[s : s + 256]),
                embeddings=np.asarray(embeddings[s : s + 256]).tolist(),
                metadatas=list(metadatas[s : s + 256]),
            )

    def delete_doc(self, doc_id: str) -> None:
        self._col.delete(where={"doc_id": doc_id})

    def query(self, embedding, k, allowed_levels):
        n = self._col.count()
        if n == 0:
            return []
        res = self._col.query(
            query_embeddings=[np.asarray(embedding).tolist()],
            n_results=min(k, n),
            where={"access_level": {"$in": list(allowed_levels)}},
        )
        ids = res["ids"][0]
        dists = res["distances"][0]
        return [(i, 1.0 - float(d)) for i, d in zip(ids, dists)]  # cosine distance -> similarity

    def count(self) -> int:
        return self._col.count()

    def reset(self) -> None:
        self._client.delete_collection(self._name)
        self._col = self._client.get_or_create_collection(name=self._name, metadata={"hnsw:space": "cosine"})


# --------------------------------------------------------------------------- #
_stores: Dict[str, VectorStore] = {}
_lock = threading.Lock()


def collection_name(workspace: str, embedder_tag: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", workspace)
    return f"atlas_{safe}_{embedder_tag}"[:63]


def get_store(workspace: str, embedder_tag: str) -> VectorStore:
    """One collection per (workspace, embedding model) so dimensions never clash."""
    name = collection_name(workspace, embedder_tag)
    key = f"{settings.storage_dir}:{settings.vector_backend}:{name}"
    with _lock:
        if key not in _stores:
            if settings.vector_backend == "numpy":
                _stores[key] = NumpyStore(name)
            else:
                _stores[key] = ChromaStore(name)
        return _stores[key]


def clear_cache() -> None:
    with _lock:
        _stores.clear()
