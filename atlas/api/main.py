"""FastAPI service. Run:  uvicorn atlas.api.main:app --port 8000   (docs at /docs)"""
from __future__ import annotations

import re
import threading
from typing import Any, Dict, List, Optional

import yaml
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .. import __version__
from ..config import WorkspaceConfig, get_workspace, list_workspaces, save_workspace_yaml, settings
from ..db import db, rows
from ..evaluation import (generate_synthetic, get_run, list_runs, promote_prompt, suggest_prompt)
from ..evaluation.runner import create_run, execute_run
from ..generation import LLMUnavailable, get_llm, prompt_manager
from ..ingestion import delete_document, ingest_bytes, ingest_directory, list_documents
from ..observability import add_feedback, get_trace, list_traces, metrics_summary
from ..rag import ask as rag_ask

app = FastAPI(title="Atlas RAG API", version=__version__,
              description="Enterprise knowledge assistant: ingestion, hybrid RAG, citations, guardrails, evaluation, observability.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ helpers
def _ws(ws_id: str) -> WorkspaceConfig:
    try:
        return get_workspace(ws_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc).strip("'\""))


def _counts(ws_id: str) -> Dict[str, int]:
    with db() as conn:
        d = conn.execute("SELECT COUNT(*) c FROM documents WHERE workspace=?", (ws_id,)).fetchone()["c"]
        c = conn.execute("SELECT COUNT(*) c FROM chunks WHERE workspace=?", (ws_id,)).fetchone()["c"]
    return {"documents": d, "chunks": c}


# ------------------------------------------------------------------ models
class Message(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    workspace: str
    question: str
    role: Optional[str] = None
    history: List[Message] = Field(default_factory=list)
    prompt_version: Optional[str] = None
    overrides: Optional[Dict[str, Any]] = None   # e.g. {"reranker": true, "final_k": 6}


class FeedbackRequest(BaseModel):
    trace_id: str
    rating: int                      # 1 = helpful, -1 = not helpful
    comment: str = ""


class YamlBody(BaseModel):
    yaml: str


class CreateWorkspace(BaseModel):
    id: str
    name: Optional[str] = None
    yaml: Optional[str] = None


class PromoteBody(BaseModel):
    workspace: str
    version: str


class EvalRunRequest(BaseModel):
    workspace: str
    prompt_versions: List[str] = Field(default_factory=list)   # empty -> workspace default
    reranker: Optional[bool] = None
    use_llm_judge: bool = False
    include_synthetic: bool = False
    label: Optional[str] = None


class SyntheticRequest(BaseModel):
    workspace: str
    n_table: int = 10
    n_prose: int = 10


class SuggestRequest(BaseModel):
    workspace: str
    base_version: str
    run_id: str


# ------------------------------------------------------------------ health / config
@app.get("/health")
def health():
    spaces = list_workspaces()
    first = next(iter(spaces.values()), None)
    llm = get_llm(first).health() if first else {"ok": False, "error": "no workspaces"}
    return {"status": "ok", "version": __version__, "workspaces": list(spaces), "llm": llm,
            "embedder_override": settings.embedder_override, "llm_override": settings.llm_override}


@app.get("/workspaces")
def workspaces():
    out = []
    for ws_id, cfg in list_workspaces().items():
        out.append({"id": ws_id, "name": cfg.name, "description": cfg.description, "roles": list(cfg.roles),
                    "default_role": cfg.default_role, "prompt_version": cfg.prompt_version,
                    "model": cfg.llm.model, "provider": cfg.llm.provider, **_counts(ws_id)})
    return out


@app.get("/workspaces/{ws_id}")
def workspace_detail(ws_id: str):
    cfg = _ws(ws_id)
    path = settings.workspaces_dir / f"{ws_id}.yaml"
    return {"config": cfg.model_dump(), "yaml": path.read_text(encoding="utf-8"), **_counts(ws_id)}


@app.put("/workspaces/{ws_id}")
def update_workspace(ws_id: str, body: YamlBody):
    _ws(ws_id)
    try:
        cfg = save_workspace_yaml(ws_id, body.yaml)
    except Exception as exc:
        raise HTTPException(422, f"Invalid workspace config: {exc}")
    return {"ok": True, "config": cfg.model_dump()}


@app.post("/workspaces")
def create_workspace(body: CreateWorkspace):
    if not re.fullmatch(r"[a-z0-9_-]{2,40}", body.id):
        raise HTTPException(422, "id must be 2-40 chars of a-z, 0-9, _ or -")
    if body.id in list_workspaces():
        raise HTTPException(409, f"Workspace '{body.id}' already exists")
    text = body.yaml or yaml.safe_dump({"name": body.name or body.id, "description": ""}, sort_keys=False)
    settings.workspaces_dir.mkdir(parents=True, exist_ok=True)
    try:
        cfg = save_workspace_yaml(body.id, text)
    except Exception as exc:
        (settings.workspaces_dir / f"{body.id}.yaml").unlink(missing_ok=True)
        raise HTTPException(422, f"Invalid workspace config: {exc}")
    return {"ok": True, "config": cfg.model_dump()}


@app.get("/prompts")
def prompts():
    return prompt_manager.list_versions()


@app.get("/prompts/{version}")
def prompt_detail(version: str):
    try:
        return prompt_manager.load(version)
    except KeyError as exc:
        raise HTTPException(404, str(exc).strip("'\""))


@app.post("/prompts/promote")
def promote(body: PromoteBody):
    _ws(body.workspace)
    try:
        cfg = promote_prompt(body.workspace, body.version)
    except KeyError as exc:
        raise HTTPException(404, str(exc).strip("'\""))
    return {"ok": True, "prompt_version": cfg.prompt_version}


# ------------------------------------------------------------------ ingestion
@app.post("/ingest")
def ingest(workspace: str = Form(...), access_level: str = Form("public"), files: List[UploadFile] = File(...)):
    _ws(workspace)
    results = [ingest_bytes(workspace, f.filename or "upload", f.file.read(), access_level).to_dict() for f in files]
    return {"results": results, **_counts(workspace)}


@app.post("/ingest/samples")
def ingest_samples(workspace: str = Query(...)):
    _ws(workspace)
    d = settings.sample_docs_dir
    if not d.exists():
        raise HTTPException(404, f"Sample docs folder not found: {d}. Run `python scripts/make_sample_data.py`.")
    return {"results": [r.to_dict() for r in ingest_directory(workspace, d)], **_counts(workspace)}


@app.get("/documents")
def documents(workspace: Optional[str] = None):
    return list_documents(workspace)


@app.get("/documents/{doc_id}/chunks")
def document_chunks(doc_id: str, limit: int = 50):
    with db() as conn:
        if not conn.execute("SELECT 1 FROM documents WHERE id=?", (doc_id,)).fetchone():
            raise HTTPException(404, "Document not found")
        return rows(conn.execute(
            "SELECT id, text, page, section FROM chunks WHERE doc_id=? ORDER BY rowid LIMIT ?", (doc_id, min(limit, 500))))


@app.delete("/documents/{doc_id}")
def remove_document(doc_id: str):
    if not delete_document(doc_id):
        raise HTTPException(404, "Document not found")
    return {"ok": True}


# ------------------------------------------------------------------ ask
@app.post("/ask")
def ask(req: AskRequest):
    _ws(req.workspace)
    try:
        return rag_ask(req.workspace, req.question, role=req.role, history=[m.model_dump() for m in req.history],
                       prompt_version=req.prompt_version, overrides=req.overrides)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except KeyError as exc:
        raise HTTPException(404, str(exc).strip("'\""))


@app.post("/feedback")
def feedback(body: FeedbackRequest):
    if not add_feedback(body.trace_id, body.rating, body.comment):
        raise HTTPException(404, "Trace not found")
    return {"ok": True}


# ------------------------------------------------------------------ observability
@app.get("/traces")
def traces(workspace: Optional[str] = None, limit: int = 50, status: Optional[str] = None):
    return list_traces(workspace, min(limit, 500), status)


@app.get("/traces/{trace_id}")
def trace_detail(trace_id: str):
    t = get_trace(trace_id)
    if not t:
        raise HTTPException(404, "Trace not found")
    return t


@app.get("/metrics")
def metrics(workspace: Optional[str] = None, hours: int = 24 * 7):
    return metrics_summary(workspace, hours)


# ------------------------------------------------------------------ evaluation
def _run_many(run_ids: List[str]) -> None:
    for rid in run_ids:
        try:
            execute_run(rid)
        except Exception:  # error already recorded on the run row
            pass


@app.post("/eval/run")
def eval_run(req: EvalRunRequest):
    cfg = _ws(req.workspace)
    versions = req.prompt_versions or [cfg.prompt_version]
    overrides = {"reranker": req.reranker} if req.reranker is not None else None
    try:
        ids = [create_run(req.workspace, v, req.label or (v + (" +rerank" if req.reranker else "")), overrides,
                          req.use_llm_judge, req.include_synthetic) for v in versions]
    except (ValueError, FileNotFoundError, KeyError) as exc:
        raise HTTPException(400, str(exc).strip("'\""))
    threading.Thread(target=_run_many, args=(ids,), daemon=True).start()
    return {"run_ids": ids}


@app.get("/eval/runs")
def eval_runs(workspace: Optional[str] = None, limit: int = 50):
    return list_runs(workspace, limit)


@app.get("/eval/runs/{run_id}")
def eval_run_detail(run_id: str):
    r = get_run(run_id)
    if not r:
        raise HTTPException(404, "Run not found")
    return r


@app.post("/eval/synthetic")
def eval_synthetic(req: SyntheticRequest):
    _ws(req.workspace)
    try:
        cases = generate_synthetic(req.workspace, req.n_table, req.n_prose)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"n_cases": len(cases), "cases": cases}


@app.post("/eval/suggest-prompt")
def eval_suggest(req: SuggestRequest):
    _ws(req.workspace)
    try:
        version = suggest_prompt(req.workspace, req.base_version, req.run_id)
    except (ValueError, LLMUnavailable) as exc:
        raise HTTPException(400, str(exc))
    if not version:
        return {"version": None, "message": "No failures to learn from, or the model's suggestion was unusable."}
    return {"version": version}
