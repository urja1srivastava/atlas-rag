"""Optional cross-encoder reranker (CPU). Toggle with ``retrieval.reranker: true``."""
from __future__ import annotations

import math
import threading
from typing import Dict, List


class Reranker:
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("sentence-transformers is required for the reranker") from exc
        self._model = CrossEncoder(model_name, device="cpu", max_length=512)
        self.name = model_name

    def score(self, query: str, texts: List[str]) -> List[float]:
        if not texts:
            return []
        raw = self._model.predict([(query, t) for t in texts], show_progress_bar=False)
        return [1.0 / (1.0 + math.exp(-float(x))) for x in raw]  # logits -> 0..1


_cache: Dict[str, Reranker] = {}
_lock = threading.Lock()


def get_reranker(model_name: str) -> Reranker:
    with _lock:
        if model_name not in _cache:
            _cache[model_name] = Reranker(model_name)
        return _cache[model_name]
