"""LLM clients behind one small interface.

* ``OllamaClient`` - local models via the Ollama HTTP API (the default).
* ``MockLLM``      - deterministic *extractive* answerer used by tests/CI so the whole
  pipeline can be exercised with no model installed. It is a test double, not a model:
  it ignores the prompt text and copies the best-matching sentences from the retrieved
  passages (passed to it out-of-band via ``meta``).
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional

import httpx

from ..config import WorkspaceConfig, settings
from ..text_utils import content_tokens, split_sentences

REFUSAL_TEXT = "I couldn't find this in the available documents."


class LLMUnavailable(RuntimeError):
    """Raised when the model backend can't be reached / model isn't installed."""


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


class LLMClient:
    model: str = ""

    def chat(self, messages: List[dict], *, temperature: Optional[float] = None,
             max_tokens: Optional[int] = None, meta: Optional[dict] = None) -> LLMResult:
        raise NotImplementedError

    def health(self) -> dict:
        return {"ok": True, "provider": type(self).__name__, "models": [self.model]}

    def rewrite_query(self, question: str, history: List[dict]) -> str:
        """Turn a follow-up into a standalone search query."""
        if not history:
            return question
        convo = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-4:])
        prompt = (
            "Rewrite the user's last question so it is fully self-contained, using the conversation for "
            "context. Output ONLY the rewritten question, nothing else.\n\n"
            f"Conversation:\n{convo}\n\nLast question: {question}\n\nRewritten question:"
        )
        out = self.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=80).text.strip()
        out = out.splitlines()[0].strip().strip('"') if out else ""
        return out if 3 <= len(out) <= 400 else question


# --------------------------------------------------------------------------- #
class OllamaClient(LLMClient):
    def __init__(self, model: str, temperature: float = 0.1, num_ctx: int = 4096, max_tokens: int = 400,
                 base_url: Optional[str] = None):
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.max_tokens = max_tokens
        self.base_url = (base_url or settings.ollama_url).rstrip("/")

    def chat(self, messages, *, temperature=None, max_tokens=None, meta=None) -> LLMResult:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "num_ctx": self.num_ctx,
                "num_predict": max_tokens or self.max_tokens,
            },
        }
        try:
            r = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=300)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise LLMUnavailable(
                f"Cannot reach Ollama at {self.base_url}. Start it (`ollama serve`) and make sure the model is "
                f"installed: `ollama pull {self.model}`."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"Ollama request failed: {exc}") from exc
        if r.status_code == 404:
            raise LLMUnavailable(f"Model '{self.model}' is not installed. Run: ollama pull {self.model}")
        if r.status_code >= 400:
            raise LLMUnavailable(f"Ollama error {r.status_code}: {r.text[:200]}")
        data = r.json()
        return LLMResult(
            text=(data.get("message") or {}).get("content", "").strip(),
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            model=self.model,
        )

    def health(self) -> dict:
        try:
            r = httpx.get(f"{self.base_url}/api/tags", timeout=3)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
            installed = any(m == self.model or m.split(":")[0] == self.model.split(":")[0] and ":" not in self.model
                            for m in models)
            return {"ok": True, "provider": "ollama", "models": models, "model_installed": installed}
        except Exception as exc:
            return {"ok": False, "provider": "ollama", "models": [], "error": str(exc)}


# --------------------------------------------------------------------------- #
class MockLLM(LLMClient):
    model = "mock-extractive"

    def chat(self, messages, *, temperature=None, max_tokens=None, meta=None) -> LLMResult:
        meta = meta or {}
        passages: List[str] = meta.get("passages") or []
        question: str = meta.get("question") or ""
        if not passages:  # generic call (e.g. rewrite) - echo the last user message
            return LLMResult(messages[-1]["content"][-200:], 10, 5, self.model)
        q = set(content_tokens(question))
        scored = []
        for i, p in enumerate(passages, start=1):
            for sent in split_sentences(p):
                st = set(content_tokens(sent))
                if not q or not st:
                    continue
                hit = len(q & st)
                scored.append((hit / len(q), hit, i, sent))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        picked = [s for s in scored if s[0] >= 0.5 and s[1] >= 2][:2] or [s for s in scored if s[0] >= 0.8][:1]
        if not picked:
            return LLMResult(REFUSAL_TEXT, 50, 10, self.model)
        bullet = re.compile(r"^[-*]\s*")
        text = " ".join("%s [%d]" % (bullet.sub("", s[3]).strip(), s[2]) for s in picked)
        return LLMResult(text, 50 + len(question), len(text) // 4, self.model)

    def rewrite_query(self, question, history):
        if not history:
            return question
        last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        pronouns = {"it", "that", "this", "they", "them", "those", "these", "there"}
        words = set(re.findall(r"[a-z]+", question.lower()))
        if len(content_tokens(question)) < 4 or words & pronouns:
            return f"{last_user} {question}".strip()
        return question


# --------------------------------------------------------------------------- #
_cache: Dict[tuple, LLMClient] = {}
_lock = threading.Lock()


def get_llm(cfg: WorkspaceConfig, model: Optional[str] = None) -> LLMClient:
    provider = settings.llm_override or cfg.llm.provider
    if provider == "mock":
        return MockLLM()
    name = model or cfg.llm.model
    key = (provider, name, cfg.llm.temperature, cfg.llm.num_ctx, cfg.llm.max_tokens, settings.ollama_url)
    with _lock:
        if key not in _cache:
            _cache[key] = OllamaClient(name, cfg.llm.temperature, cfg.llm.num_ctx, cfg.llm.max_tokens)
        return _cache[key]
