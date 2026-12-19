"""Embedding models.

* ``SentenceTransformerEmbedder`` - the real, local model (default: bge-small).
* ``HashEmbedder`` - deterministic feature-hashing embedder. It needs no download and
  is used for unit tests / CI (``embedding.model: hash`` or ``ATLAS_EMBEDDER=hash``).
"""
from __future__ import annotations

import hashlib
import threading
from typing import Dict, List

import numpy as np

from .config import EmbeddingConfig, settings
from .text_utils import content_tokens


class Embedder:
    name: str = "base"
    dim: int = 0
    # cosine values that map to relevance 0 and 1 (embedder specific calibration)
    sim_floor: float = 0.0
    sim_ceil: float = 1.0

    def embed_documents(self, texts: List[str]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def calibrate(self, cosine: float) -> float:
        span = max(self.sim_ceil - self.sim_floor, 1e-6)
        return float(min(1.0, max(0.0, (cosine - self.sim_floor) / span)))

    @property
    def tag(self) -> str:
        return hashlib.md5(self.name.encode()).hexdigest()[:8]


class HashEmbedder(Embedder):
    """Bag of stemmed unigrams + bigrams hashed into a fixed-size, L2-normalised vector."""

    name = "hash"
    sim_floor = 0.05
    sim_ceil = 0.55

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = content_tokens(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            sign = 1.0 if (h >> 64) & 1 else -1.0
            v[h % self.dim] += sign
        v = np.sign(v) * np.sqrt(np.abs(v))  # sublinear tf
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str, query_prefix: str = ""):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "sentence-transformers is not installed. Run `pip install -r requirements.txt` "
                "or set `embedding.model: hash` in the workspace YAML for a download-free demo."
            ) from exc
        try:
            self._model = SentenceTransformer(model_name, device="cpu")  # keep VRAM free for the LLM
        except Exception as exc:  # pragma: no cover - needs network on first run
            raise RuntimeError(
                f"Could not load embedding model '{model_name}'. The first run needs internet access "
                f"to download it (~130 MB for bge-small). Original error: {exc}"
            ) from exc
        self.name = model_name
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.query_prefix = query_prefix if "bge" in model_name.lower() else ""
        # bge-style models give compressed cosine ranges (unrelated ~0.3-0.5)
        if "bge" in model_name.lower():
            self.sim_floor, self.sim_ceil = 0.40, 0.80
        else:  # MiniLM and friends
            self.sim_floor, self.sim_ceil = 0.10, 0.65

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return np.asarray(
            self._model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([self.query_prefix + text])[0]


_cache: Dict[str, Embedder] = {}
_lock = threading.Lock()


def get_embedder(cfg: EmbeddingConfig) -> Embedder:
    model = settings.embedder_override or cfg.model
    with _lock:
        if model not in _cache:
            if model == "hash":
                _cache[model] = HashEmbedder()
            else:
                _cache[model] = SentenceTransformerEmbedder(model, cfg.query_prefix)
        return _cache[model]
