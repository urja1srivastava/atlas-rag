"""Command line interface.

    python -m atlas.cli doctor                      # check Ollama, models, embeddings
    python -m atlas.cli ingest --samples            # ingest data/sample_docs
    python -m atlas.cli ask "How many leave days?"  # one-off question
    python -m atlas.cli eval --prompts v1,v2,v3     # compare prompt versions (exit 1 if below --min-pass)
    python -m atlas.cli calibrate                   # pick retrieval.min_score from your own data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

from .config import get_workspace, list_workspaces, settings

DEFAULT_WS = "company_handbook"


def _pct(x):
    return "   –  " if x is None else f"{x * 100:5.1f}%"


def cmd_doctor(args) -> int:
    import platform

    print(f"Python {platform.python_version()} on {platform.system()}")
    cfg = get_workspace(args.workspace)
    from .generation import get_llm

    llm = get_llm(cfg)
    h = llm.health()
    if cfg.llm.provider == "mock" or settings.llm_override == "mock":
        print("LLM       : mock provider (test double)")
    elif h.get("ok"):
        print(f"LLM       : Ollama OK, models: {', '.join(h['models']) or 'none installed'}")
        if not h.get("model_installed"):
            print(f"            ! '{cfg.llm.model}' not installed -> ollama pull {cfg.llm.model}")
    else:
        print(f"LLM       : Ollama NOT reachable ({h.get('error')}) -> ollama serve")
    try:
        from .embeddings import get_embedder

        e = get_embedder(cfg.embedding)
        print(f"Embedding : {e.name} (dim {e.dim}) loaded")
    except Exception as exc:
        print(f"Embedding : FAILED to load ({exc})")
    try:
        import chromadb  # noqa: F401

        print("Vector DB : chromadb OK")
    except Exception as exc:
        print(f"Vector DB : chromadb import failed ({exc}) -> set ATLAS_VECTOR_BACKEND=numpy")
    print(f"Storage   : {settings.storage_dir}")
    return 0


def cmd_ingest(args) -> int:
    from .ingestion import ingest_directory, ingest_file

    paths: List[Path] = [Path(p) for p in args.paths]
    results = []
    if args.samples:
        results += ingest_directory(args.workspace, settings.sample_docs_dir)
    for p in paths:
        results += ingest_directory(args.workspace, p) if p.is_dir() else [ingest_file(args.workspace, p, args.access)]
    for r in results:
        print(f"{r.status:<18} {r.filename:<28} {r.n_chunks:>4} chunks  {r.message}")
    return 1 if any(r.status == "failed" for r in results) else 0


def cmd_ask(args) -> int:
    from .rag import ask

    r = ask(args.workspace, args.question, role=args.role, prompt_version=args.prompt)
    print(f"[{r['status']}] {r['answer']}\n")
    for c in r["citations"]:
        print(f"  [{c['n']}] {c['source']}" + (f" p.{c['page']}" if c["page"] else "") + f"  (score {c['score']})")
    print(f"\nflags={r['flags']}  groundedness={r['groundedness']}  total={r['total_ms']} ms  trace={r['trace_id']}")
    return 0


def cmd_eval(args) -> int:
    from .evaluation import get_run, run_eval

    versions = [v.strip() for v in args.prompts.split(",")] if args.prompts else [get_workspace(args.workspace).prompt_version]
    overrides = {"reranker": True} if args.rerank else None
    rows, worst = [], 1.0
    for v in versions:
        tty = sys.stderr.isatty()

        def prog(i, n, v=v):
            if tty:
                print(f"\r  {v}: {i}/{n}", end="", file=sys.stderr, flush=True)
        run_id = run_eval(args.workspace, v, label=v + (" +rerank" if args.rerank else ""), overrides=overrides,
                          use_llm_judge=args.judge, include_synthetic=args.synthetic, progress=prog)
        if tty:
            print(file=sys.stderr)
        run = get_run(run_id)
        m = run["metrics"]
        rows.append((run["label"], m))
        worst = min(worst, m["pass_rate"])
        if args.verbose:
            for r in run["results"]:
                if not r["passed"]:
                    print(f"  FAIL [{r['category']}] {r['question']}\n       -> {'; '.join(r['detail']['reasons'])}")
    head = f"{'run':<16}{'pass':>7}{'correct':>9}{'faithful':>9}{'relev.':>8}{'ctx rec':>8}{'ctx prec':>9}{'cite acc':>9}{'refusal':>8}{'guard':>7}{'p50 ms':>8}"
    print(head + "\n" + "-" * len(head))
    for label, m in rows:
        print(f"{label:<16}{_pct(m['pass_rate']):>7}{_pct(m['answer_correctness']):>9}{_pct(m['faithfulness']):>9}"
              f"{_pct(m['answer_relevance']):>8}{_pct(m['context_recall']):>8}{_pct(m['context_precision']):>9}"
              f"{_pct(m['citation_accuracy']):>9}{_pct(m['refusal_accuracy']):>8}{_pct(m['guardrail_catch_rate']):>7}"
              f"{m['latency_p50_ms']:>8.0f}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({label: m for label, m in rows}, indent=2), encoding="utf-8")
    if worst < args.min_pass:
        print(f"\nFAIL: pass rate {worst:.1%} is below the required {args.min_pass:.0%}")
        return 1
    return 0


def cmd_calibrate(args) -> int:
    """Retrieval-only: how separable are answerable vs unanswerable questions by relevance score?"""
    from .evaluation import load_dataset
    from .retrieval import retrieve

    cfg = get_workspace(args.workspace)
    ans, unans = [], []
    for case in load_dataset(args.workspace):
        if case.get("should_block"):
            continue
        rel = retrieve(cfg, case["question"], case.get("role", cfg.default_role)).relevance
        (unans if case.get("should_refuse") else ans).append(rel)
    if not ans or not unans:
        print("Need both answerable and unanswerable cases in the golden set.")
        return 1
    ans.sort(); unans.sort()
    print(f"answerable   (n={len(ans):>2}): min {ans[0]:.2f}  p10 {ans[len(ans) // 10]:.2f}  median {ans[len(ans) // 2]:.2f}")
    print(f"unanswerable (n={len(unans):>2}): median {unans[len(unans) // 2]:.2f}  max {unans[-1]:.2f}")
    best = (0.0, 0.0)
    print("\n min_score   answerable kept   unanswerable refused")
    for t in [x / 100 for x in range(10, 71, 5)]:
        keep, refuse = sum(a >= t for a in ans) / len(ans), sum(u < t for u in unans) / len(unans)
        bal = (keep + refuse) / 2
        best = max(best, (bal, t))
        print(f"   {t:.2f}        {keep:6.0%}             {refuse:6.0%}")
    print(f"\nSuggested retrieval.min_score ≈ {best[1]:.2f}  (current: {cfg.retrieval.min_score})")
    print("The final decision still goes through the LLM + groundedness check, so lean slightly LOW to avoid false refusals.")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="atlas", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-w", "--workspace", default=DEFAULT_WS if DEFAULT_WS in list_workspaces() else next(iter(list_workspaces()), DEFAULT_WS))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor").set_defaults(fn=cmd_doctor)
    s = sub.add_parser("ingest")
    s.add_argument("paths", nargs="*"); s.add_argument("--samples", action="store_true"); s.add_argument("--access", default="public")
    s.set_defaults(fn=cmd_ingest)
    s = sub.add_parser("ask")
    s.add_argument("question"); s.add_argument("--role"); s.add_argument("--prompt")
    s.set_defaults(fn=cmd_ask)
    s = sub.add_parser("eval")
    s.add_argument("--prompts", help="comma-separated versions, e.g. v1,v2,v3")
    s.add_argument("--rerank", action="store_true"); s.add_argument("--judge", action="store_true")
    s.add_argument("--synthetic", action="store_true"); s.add_argument("--verbose", "-v", action="store_true")
    s.add_argument("--min-pass", type=float, default=0.0); s.add_argument("--json")
    s.set_defaults(fn=cmd_eval)
    sub.add_parser("calibrate").set_defaults(fn=cmd_calibrate)
    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except Exception as exc:  # friendly errors for the common setup problems
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
