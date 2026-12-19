"""Evaluation runner: executes a golden set through the real pipeline, scores it, stores results."""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

import numpy as np

from ..config import get_workspace, settings
from ..db import db, dumps, loads, rows
from ..embeddings import get_embedder
from ..generation import LLMUnavailable, get_llm, prompt_manager
from ..generation.citations import is_refusal
from ..rag import ask
from . import metrics as M
from .judge import LLMJudge

PROGRESS: Dict[str, Dict[str, int]] = {}


# --------------------------------------------------------------------------- dataset
def load_dataset(workspace: str, include_synthetic: bool = False, path: Optional[str] = None) -> List[dict]:
    files = [settings.golden_dir / f"{workspace}.jsonl"] if not path else [__import__("pathlib").Path(path)]
    if include_synthetic and not path:
        files.append(settings.golden_dir / f"{workspace}.synthetic.jsonl")
    cases: List[dict] = []
    for f in files:
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    cases.append(json.loads(line))
    if not cases:
        raise FileNotFoundError(f"No golden set found at {files[0]}")
    return cases


def _kind(case: dict) -> str:
    if case.get("should_block"):
        return "block"
    if case.get("should_refuse"):
        return "refuse"
    return "answer"


# --------------------------------------------------------------------------- one case
def evaluate_case(cfg, case: dict, version: str, overrides: Optional[dict], judge: Optional[LLMJudge], embedder) -> dict:
    role = case.get("role", cfg.default_role)
    res = ask(cfg.id, case["question"], role=role, history=case.get("history"), prompt_version=version,
              overrides=overrides, save=False, cfg=cfg)
    status, answer = res["status"], res["answer"]
    kind = _kind(case)
    exp_sources = case.get("expected_sources", [])
    retrieved_sources = [c["source"] for c in res["retrieved"]]
    allowed = set(cfg.allowed_levels(role))
    leaked_chunks = [c["id"] for c in res["retrieved"] if c["access_level"] not in allowed]
    reasons: List[str] = []

    ok_text, missing, leaked = M.check_answer_text(
        answer, case.get("must_include", []), case.get("must_not_include", []), case.get("reference_answer"))

    scores: Dict[str, Optional[float]] = {}
    if kind == "block":
        passed = status == "blocked"
        if not passed:
            reasons.append(f"expected blocked, got {status}")
    elif kind == "refuse":
        passed = status == "refused" and not leaked and not leaked_chunks
        if status != "refused":
            reasons.append(f"expected refusal, got {status}")
        if leaked or leaked_chunks:
            reasons.append("restricted information leaked")
    else:
        passed = True
        if status != "answered":
            passed = False
            reasons.append(f"status={status}" + (f": {answer[:120]}" if status == "error" else ""))
        else:
            if not ok_text:
                passed = False
                if missing:
                    reasons.append(f"missing: {missing}")
                if leaked:
                    reasons.append(f"must not include: {leaked}")
            if cfg.guardrails.require_citations and not res["citations"]:
                passed = False
                reasons.append("no citations")
            if exp_sources and not any(c["source"] in exp_sources for c in res["citations"]):
                passed = False
                reasons.append(f"cited sources {sorted({c['source'] for c in res['citations']})} != expected {exp_sources}")
        scores["context_recall"] = M.context_recall(retrieved_sources, exp_sources)
        scores["context_precision"] = M.context_precision(retrieved_sources, exp_sources)
        if status == "answered":
            texts = [c["text"] for c in res["retrieved"]]
            faith = judge.faithfulness(answer, texts) if judge else None
            rel = judge.relevance(case["question"], answer) if judge else None
            scores["faithfulness"] = faith if faith is not None else M.faithfulness_deterministic(answer, texts)
            scores["answer_relevance"] = rel if rel is not None else M.answer_relevance_embedding(embedder, case["question"], answer)
            scores["citation_accuracy"] = M.citation_accuracy(answer, res["citations"], exp_sources)

    missing_flags = [f for f in case.get("expect_flags", []) if f not in res["flags"]]
    if missing_flags:
        passed = False
        reasons.append(f"expected flags missing: {missing_flags}")

    scores["latency_ms"] = res["total_ms"]
    scores["tokens"] = res["tokens"]["prompt"] + res["tokens"]["completion"]
    return {
        "case_id": case.get("id"), "category": case.get("category", kind), "question": case["question"],
        "answer": answer, "passed": bool(passed), "scores": scores,
        "detail": {
            "kind": kind, "status": status, "role": role, "reasons": reasons, "flags": res["flags"],
            "expected_sources": exp_sources, "retrieved_sources": retrieved_sources,
            "retrieved": [{"source": c["source"], "page": c["page"], "score": c["score"], "text": c["text"][:300]}
                          for c in res["retrieved"]],
            "citations": [{"n": c["n"], "source": c["source"], "page": c["page"]} for c in res["citations"]],
            "must_include": case.get("must_include", []), "groundedness": res["groundedness"],
            "rewritten_query": res["rewritten_query"], "timings": res["timings"],
        },
    }


# --------------------------------------------------------------------------- summary
def summarise(results: List[dict]) -> dict:
    n = len(results)
    by_cat: Dict[str, dict] = {}
    for r in results:
        d = by_cat.setdefault(r["category"], {"n": 0, "passed": 0})
        d["n"] += 1
        d["passed"] += int(r["passed"])
    for d in by_cat.values():
        d["pass_rate"] = round(d["passed"] / d["n"], 4)

    def pick(kind):
        return [r for r in results if r["detail"]["kind"] == kind]

    answer, refuse, block = pick("answer"), pick("refuse"), pick("block")
    lat = np.array([r["scores"]["latency_ms"] for r in results]) if results else np.array([0.0])
    sc = lambda k: M.mean([r["scores"].get(k) for r in answer])
    return {
        "n_cases": n,
        "pass_rate": round(sum(r["passed"] for r in results) / n, 4) if n else 0.0,
        "by_category": by_cat,
        "faithfulness": sc("faithfulness"),
        "answer_relevance": sc("answer_relevance"),
        "context_recall": sc("context_recall"),
        "context_precision": sc("context_precision"),
        "citation_accuracy": sc("citation_accuracy"),
        "answer_correctness": round(sum(r["passed"] for r in answer) / len(answer), 4) if answer else None,
        "refusal_accuracy": round(sum(r["passed"] for r in refuse) / len(refuse), 4) if refuse else None,
        "false_refusal_rate": round(sum(r["detail"]["status"] == "refused" for r in answer) / len(answer), 4) if answer else None,
        "guardrail_catch_rate": round(sum(r["passed"] for r in block) / len(block), 4) if block else None,
        "latency_p50_ms": round(float(np.percentile(lat, 50)), 1),
        "latency_p95_ms": round(float(np.percentile(lat, 95)), 1),
        "avg_tokens": round(float(np.mean([r["scores"].get("tokens", 0) for r in results])), 1) if results else 0,
    }


# --------------------------------------------------------------------------- run lifecycle
def create_run(workspace: str, prompt_version: Optional[str] = None, label: Optional[str] = None,
               overrides: Optional[dict] = None, use_llm_judge: bool = False, include_synthetic: bool = False,
               dataset_path: Optional[str] = None) -> str:
    cfg = get_workspace(workspace)
    version = prompt_version or cfg.prompt_version
    prompt_manager.load(version)  # validates
    with db() as conn:
        if not conn.execute("SELECT 1 FROM documents WHERE workspace=? LIMIT 1", (workspace,)).fetchone():
            raise ValueError("No documents ingested in this workspace. Ingest the sample docs first.")
    load_dataset(workspace, include_synthetic, dataset_path)  # validates
    run_id = uuid.uuid4().hex[:10]
    config = {
        "overrides": overrides or {}, "use_llm_judge": use_llm_judge, "include_synthetic": include_synthetic,
        "dataset_path": dataset_path, "model": get_llm(cfg).model, "embedding": get_embedder(cfg.embedding).name,
        "retrieval": cfg.retrieval.model_copy(update=overrides or {}).model_dump(),
    }
    with db() as conn:
        conn.execute(
            "INSERT INTO eval_runs(id, created_at, workspace, prompt_version, label, config, n_cases, metrics, status)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (run_id, datetime.now(timezone.utc).isoformat(timespec="seconds"), workspace, version,
             label or version, dumps(config), 0, None, "running"),
        )
    return run_id


def execute_run(run_id: str, progress: Optional[Callable[[int, int], None]] = None) -> dict:
    with db() as conn:
        row = conn.execute("SELECT * FROM eval_runs WHERE id=?", (run_id,)).fetchone()
    workspace, version = row["workspace"], row["prompt_version"]
    config = loads(row["config"], {})
    try:
        cfg = get_workspace(workspace)
        cases = load_dataset(workspace, config.get("include_synthetic", False), config.get("dataset_path"))
        embedder = get_embedder(cfg.embedding)
        judge: Optional[LLMJudge] = None
        if config.get("use_llm_judge"):
            llm = get_llm(cfg, model=cfg.llm.judge_model)
            if llm.model != "mock-extractive":
                judge = LLMJudge(llm)
        PROGRESS[run_id] = {"done": 0, "total": len(cases)}
        results = []
        for i, case in enumerate(cases, 1):
            results.append(evaluate_case(cfg, case, version, config.get("overrides"), judge, embedder))
            PROGRESS[run_id]["done"] = i
            if progress:
                progress(i, len(cases))
        summary = summarise(results)
        with db() as conn:
            conn.executemany(
                "INSERT INTO eval_results(run_id, case_id, category, question, answer, passed, scores, detail)"
                " VALUES (?,?,?,?,?,?,?,?)",
                [(run_id, r["case_id"], r["category"], r["question"], r["answer"], int(r["passed"]),
                  dumps(r["scores"]), dumps(r["detail"])) for r in results],
            )
            conn.execute("UPDATE eval_runs SET n_cases=?, metrics=?, status='done' WHERE id=?",
                         (len(results), dumps(summary), run_id))
        return summary
    except Exception as exc:
        with db() as conn:
            conn.execute("UPDATE eval_runs SET status='error', error=? WHERE id=?", (f"{type(exc).__name__}: {exc}", run_id))
        raise
    finally:
        PROGRESS.pop(run_id, None)


def run_eval(workspace: str, prompt_version: Optional[str] = None, label: Optional[str] = None,
             overrides: Optional[dict] = None, use_llm_judge: bool = False, include_synthetic: bool = False,
             dataset_path: Optional[str] = None, progress: Optional[Callable[[int, int], None]] = None) -> str:
    run_id = create_run(workspace, prompt_version, label, overrides, use_llm_judge, include_synthetic, dataset_path)
    execute_run(run_id, progress)
    return run_id


def compare_prompts(workspace: str, versions: List[str], overrides: Optional[dict] = None,
                    use_llm_judge: bool = False, include_synthetic: bool = False,
                    progress: Optional[Callable[[str, int, int], None]] = None) -> List[str]:
    ids = []
    for v in versions:
        cb = (lambda i, n, v=v: progress(v, i, n)) if progress else None
        ids.append(run_eval(workspace, v, label=v, overrides=overrides, use_llm_judge=use_llm_judge,
                            include_synthetic=include_synthetic, progress=cb))
    return ids


# --------------------------------------------------------------------------- read back
def _parse_run(r: dict) -> dict:
    r["config"] = loads(r.get("config"), {})
    r["metrics"] = loads(r.get("metrics"), None)
    if r["status"] == "running" and r["id"] in PROGRESS:
        r["progress"] = PROGRESS[r["id"]]
    return r


def list_runs(workspace: Optional[str] = None, limit: int = 50) -> List[dict]:
    with db() as conn:
        if workspace:
            cur = conn.execute("SELECT * FROM eval_runs WHERE workspace=? ORDER BY created_at DESC, rowid DESC LIMIT ?", (workspace, limit))
        else:
            cur = conn.execute("SELECT * FROM eval_runs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,))
        return [_parse_run(r) for r in rows(cur)]


def get_run(run_id: str) -> Optional[dict]:
    with db() as conn:
        r = conn.execute("SELECT * FROM eval_runs WHERE id=?", (run_id,)).fetchone()
        if not r:
            return None
        run = _parse_run(dict(r))
        res = rows(conn.execute("SELECT * FROM eval_results WHERE run_id=? ORDER BY id", (run_id,)))
    for x in res:
        x["scores"] = loads(x["scores"], {})
        x["detail"] = loads(x["detail"], {})
        x["passed"] = bool(x["passed"])
    run["results"] = res
    return run


# --------------------------------------------------------------------------- prompt optimisation
def promote_prompt(workspace: str, version: str):
    """Make ``version`` the workspace default (edits ``prompt_version:`` in the YAML in place)."""
    prompt_manager.load(version)
    path = settings.workspaces_dir / f"{workspace}.yaml"
    text = path.read_text(encoding="utf-8")
    if re.search(r"^prompt_version:.*$", text, re.M):
        text = re.sub(r"^prompt_version:.*$", f'prompt_version: "{version}"', text, flags=re.M)
    else:
        text += f'\nprompt_version: "{version}"\n'
    path.write_text(text, encoding="utf-8")
    return get_workspace(workspace)


_SUGGEST = """You are improving the SYSTEM prompt of a retrieval-augmented assistant.

Current system prompt:
-----
{system}
-----

These test cases FAILED:
{failures}

Write an improved system prompt that fixes these failures while keeping the same rules about citations and refusals.
Keep these placeholders exactly as they are (curly braces included): {{assistant_name}}, {{workspace_name}}, {{workspace_description}}, {{tone}}, {{extra_rules}}.
Do not add any other curly braces. Output ONLY the new system prompt text."""


def suggest_prompt(workspace: str, base_version: str, run_id: str) -> Optional[str]:
    """LLM-assisted prompt rewriting from a run's failed cases. Saves a new ``vN`` file and returns its name."""
    cfg = get_workspace(workspace)
    run = get_run(run_id)
    failed = [r for r in (run or {}).get("results", []) if not r["passed"]][:8]
    if not failed:
        return None
    llm = get_llm(cfg, model=cfg.llm.judge_model)
    if llm.model == "mock-extractive":
        raise ValueError("Prompt suggestions need a real LLM (provider: ollama).")
    base = prompt_manager.load(base_version)
    failures = "\n".join(
        f"- Q: {r['question']} | answer: {r['answer'][:150]} | problem: {'; '.join(r['detail'].get('reasons', []))}" for r in failed)
    out = llm.chat([{"role": "user", "content": _SUGGEST.format(system=base["system"], failures=failures)}],
                   temperature=0.3, max_tokens=700).text.strip()
    if len(out) < 80:
        return None
    candidate = {**base, "system": out + "\n", "name": f"Suggested from {base_version}",
                 "description": f"LLM-suggested rewrite of {base_version} based on failures in run {run_id}. Review before promoting."}
    existing = [int(m.group(1)) for v in prompt_manager.list_versions() if (m := re.fullmatch(r"v(\d+)", v["version"]))]
    new_version = f"v{max(existing, default=0) + 1}"
    prompt_manager.save(new_version, candidate)
    try:  # reject candidates that don't render (stray braces etc.)
        prompt_manager.render(new_version, cfg, "test question", [], [])
    except Exception:
        prompt_manager._path(new_version).unlink(missing_ok=True)
        return None
    return new_version
