"""Test fixtures: every test gets an isolated storage dir, a copy of the workspace/prompt files,
the download-free hash embedder and the extractive mock LLM - so the suite runs offline in seconds."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

WS = "company_handbook"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "workspaces", tmp_path / "workspaces")
    shutil.copytree(ROOT / "prompts", tmp_path / "prompts")
    monkeypatch.setenv("ATLAS_STORAGE", str(tmp_path / "storage"))
    monkeypatch.setenv("ATLAS_WORKSPACES", str(tmp_path / "workspaces"))
    monkeypatch.setenv("ATLAS_PROMPTS", str(tmp_path / "prompts"))
    monkeypatch.setenv("ATLAS_GOLDEN", str(ROOT / "data" / "golden"))
    monkeypatch.setenv("ATLAS_SAMPLE_DOCS", str(ROOT / "data" / "sample_docs"))
    monkeypatch.setenv("ATLAS_EMBEDDER", "hash")
    monkeypatch.setenv("ATLAS_LLM", "mock")
    monkeypatch.setenv("ATLAS_VECTOR_BACKEND", "numpy")
    from atlas import vectorstore
    from atlas.retrieval.hybrid import clear_bm25_cache

    vectorstore.clear_cache()
    clear_bm25_cache()
    yield tmp_path
    vectorstore.clear_cache()
    clear_bm25_cache()


@pytest.fixture()
def loaded(env):
    """Environment with the sample corpus already ingested."""
    from atlas.config import settings
    from atlas.ingestion import ingest_directory

    results = ingest_directory(WS, settings.sample_docs_dir)
    assert all(r.status == "ingested" for r in results), [r.to_dict() for r in results]
    return env
