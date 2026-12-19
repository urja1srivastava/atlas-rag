"""Workspace configuration and global settings.

Domain behaviour lives in YAML files under ``workspaces/`` - not in code.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent


class Settings:
    """Process-wide settings, overridable with environment variables."""

    @property
    def storage_dir(self) -> Path:
        p = Path(os.getenv("ATLAS_STORAGE", ROOT / "storage"))
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def workspaces_dir(self) -> Path:
        return Path(os.getenv("ATLAS_WORKSPACES", ROOT / "workspaces"))

    @property
    def prompts_dir(self) -> Path:
        return Path(os.getenv("ATLAS_PROMPTS", ROOT / "prompts"))

    @property
    def golden_dir(self) -> Path:
        return Path(os.getenv("ATLAS_GOLDEN", ROOT / "data" / "golden"))

    @property
    def sample_docs_dir(self) -> Path:
        return Path(os.getenv("ATLAS_SAMPLE_DOCS", ROOT / "data" / "sample_docs"))

    @property
    def db_path(self) -> Path:
        return self.storage_dir / "atlas.sqlite"

    @property
    def ollama_url(self) -> str:
        return os.getenv("OLLAMA_URL", "http://localhost:11434")

    @property
    def api_url(self) -> str:
        return os.getenv("ATLAS_API_URL", "http://localhost:8000")

    @property
    def embedder_override(self) -> Optional[str]:
        """Force an embedder: 'hash' (no downloads, used by tests/CI) or None."""
        return os.getenv("ATLAS_EMBEDDER")

    @property
    def llm_override(self) -> Optional[str]:
        """Force an LLM provider: 'mock' (extractive, used by tests/CI) or None."""
        return os.getenv("ATLAS_LLM")

    @property
    def vector_backend(self) -> str:
        return os.getenv("ATLAS_VECTOR_BACKEND", "chroma")  # chroma | numpy


settings = Settings()


# --------------------------------------------------------------------------- #
# Workspace schema
# --------------------------------------------------------------------------- #
class LLMConfig(BaseModel):
    provider: str = "ollama"  # ollama | mock
    model: str = "qwen2.5:3b-instruct"
    temperature: float = 0.1
    num_ctx: int = 4096
    max_tokens: int = 400
    judge_model: str = "qwen2.5:7b-instruct"  # used by the evaluation harness


class EmbeddingConfig(BaseModel):
    model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "


class ProseChunking(BaseModel):
    size: int = 500       # characters
    overlap: int = 80


class TableChunking(BaseModel):
    strategy: str = "row"
    include_headers: bool = True


class ChunkingConfig(BaseModel):
    prose: ProseChunking = ProseChunking()
    table: TableChunking = TableChunking()


class RetrievalConfig(BaseModel):
    top_k: int = 8
    final_k: int = 4
    hybrid_alpha: float = 0.6   # weight of vector score vs BM25 (0..1)
    reranker: bool = False
    reranker_model: str = "BAAI/bge-reranker-base"
    min_score: float = 0.30     # relevance gate; below this we refuse early
    query_rewrite: bool = True


class GuardrailConfig(BaseModel):
    injection_detection: bool = True
    pii_redaction: List[str] = ["email", "phone", "aadhaar", "credit_card"]
    require_citations: bool = True
    groundedness_threshold: float = 0.5   # min fraction of answer sentences supported by the passages
    groundedness_action: str = "enforce"   # enforce (retry, then refuse) | warn (flag only)
    blocked_topics: List[str] = []
    max_question_chars: int = 1000


class WorkspaceConfig(BaseModel):
    id: str = ""
    name: str
    assistant_name: str = "Atlas"
    description: str = ""
    tone: str = "professional and concise"
    extra_rules: List[str] = []
    example_questions: List[str] = []   # shown as one-click suggestions in the chat UI
    prompt_version: str = "v3"
    llm: LLMConfig = LLMConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    guardrails: GuardrailConfig = GuardrailConfig()
    # role -> list of access levels that role may read
    roles: Dict[str, List[str]] = Field(
        default_factory=lambda: {"employee": ["public"], "admin": ["public", "confidential"]}
    )
    default_role: str = "employee"

    def allowed_levels(self, role: str) -> List[str]:
        return self.roles.get(role, self.roles.get(self.default_role, ["public"]))


def load_workspace(path: Path) -> WorkspaceConfig:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    cfg = WorkspaceConfig(**data)
    if not cfg.id:
        cfg.id = path.stem
    return cfg


def list_workspaces() -> Dict[str, WorkspaceConfig]:
    out: Dict[str, WorkspaceConfig] = {}
    d = settings.workspaces_dir
    if d.exists():
        for p in sorted(d.glob("*.yaml")):
            cfg = load_workspace(p)
            out[cfg.id] = cfg
    return out


def get_workspace(ws_id: str) -> WorkspaceConfig:
    spaces = list_workspaces()
    if ws_id not in spaces:
        raise KeyError(f"Unknown workspace '{ws_id}'. Available: {', '.join(spaces) or 'none'}")
    return spaces[ws_id]


def save_workspace_yaml(ws_id: str, yaml_text: str) -> WorkspaceConfig:
    """Validate and persist an edited workspace config (used by the Settings page)."""
    data = yaml.safe_load(yaml_text) or {}
    cfg = WorkspaceConfig(**data)
    cfg.id = ws_id
    path = settings.workspaces_dir / f"{ws_id}.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    return cfg
