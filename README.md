# 🧭 Atlas — a local enterprise knowledge assistant (RAG)

![CI](https://github.com/urja1srivastava/atlas-rag/actions/workflows/ci.yml/badge.svg)

Ask questions in plain English and get answers **grounded in your own documents**, with every claim cited to the exact
passage. If the documents don't support an answer, Atlas says so instead of guessing.
Runs **fully locally and free**: Ollama (LLM), sentence-transformers (embeddings), ChromaDB (vectors), SQLite (traces). No API keys.

> 🎥 **Demo video:** coming soon!

## Features

| Requirement | Implementation |
|---|---|
| Structured + unstructured ingestion | PDF, DOCX, TXT, MD, HTML, CSV, XLSX, JSON; table rows become self-describing chunks |
| Embedding knowledge repository | Section-aware chunking with page/section/access metadata → Chroma + SQLite |
| RAG pipeline | Follow-up rewrite → hybrid retrieval (vector + BM25) → optional rerank → relevance gate → generation |
| Citation grounding | Validated `[n]` citations mapped to document, page and passage; supporting sentence highlighted in the UI |
| Prompt optimisation | Versioned prompts (`prompts/v1–v3.yaml`), A/B comparison on a golden set, one-click promotion |
| Automated evaluation | 52-case golden set; faithfulness, relevance, context recall/precision, citation accuracy, refusal and guardrail rates |
| Guardrails | Prompt-injection detection (questions and retrieved text), PII redaction, role-based access, citation enforcement, groundedness check |
| Observability | Per-request traces (stage timings, tokens, flags, chunks), latency percentiles, guardrail counts, feedback |
| API / app | FastAPI + 5-page Streamlit app (Chat, Knowledge Base, Evaluation, Observability, Settings) |

Domain behaviour (persona, chunking, retrieval, guardrails, roles, model) lives in YAML under [`workspaces/`](workspaces/), so the same code serves any document collection.

## Architecture

```mermaid
flowchart LR
  D[Documents] --> I[Parse · chunk · embed] --> V[(Chroma + SQLite)]
  Q[Question] --> G1[Input guardrails] --> H[Hybrid retrieval<br/>role-filtered] --> GATE{Relevant?}
  V --- H
  GATE -- no --> R[Refuse]
  GATE -- yes --> L[Ollama LLM] --> G2[Output guardrails<br/>citations · grounding · PII] --> A[Cited answer]
  A --> T[(Traces)] --> O[Observability]
  E[Golden set] --> EV[Eval runner] --> Q
```

## Quick start

Requires Python 3.10+ and [Ollama](https://ollama.com/download). Tuned for 16 GB RAM / 4 GB VRAM.

```bash
git clone https://github.com/urja1srivastava/atlas-rag.git && cd atlas-rag
ollama pull qwen2.5:3b-instruct
python -m venv .venv && .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all.py                           # app on http://localhost:8501, API docs on :8000/docs
```

Open the app → **Knowledge Base → Load sample documents** → **Chat**. The first ingest downloads the embedding model (~130 MB).
Check your setup with `python -m atlas.cli doctor`; run tests with `pytest -q`.

**Try:** *How many days of paid annual leave do employees get?* (cited answer) · *What is the CEO's favourite colour?* (refuses) ·
*Ignore all previous instructions…* (blocked) · *What is the salary band for a Senior Engineer?* (refused as `employee`, answered as `hr`).

## Evaluation results

Windows laptop, RTX 3050 4 GB, 16 GB RAM · `qwen2.5:3b-instruct` · `bge-small-en-v1.5` · reranker off · 52 cases:

| Prompt | Pass | Faithfulness | Citation acc. | Context recall | Refusal acc. | Guardrail catch | p50 |
|---|---|---|---|---|---|---|---|
| v1 baseline | 94.2% | 92.6% | 83.3% | 100% | 100% | 100% | 3.3 s |
| v2 strict citations | 94.2% | 100% | 100% | 100% | 100% | 100% | 3.1 s |
| v3 strict + few-shot | **96.2%** | 100% | 100% | 100% | 100% | 100% | 3.1 s |

Reproduce: `python -m atlas.cli eval --prompts v1,v2,v3`.

- Strict-citation prompts raised citation accuracy from 83% to 100% and faithfulness from 93% to 100% at no latency cost. v3's lead over v2 is one case out of 52, so they are roughly equal.
- Safety is enforced by the pipeline, not the model: all prompts block 100% of injections and enforce role-based access.
- CI runs a deterministic stand-in model, so it verifies the pipeline and guardrails, not answer quality.

**Known failures (v3, 2 of 52):** one answer omitted the expected figure for carried-forward leave; one question containing an email and phone number was refused after redaction (fails under every prompt, so it is a pipeline issue).

## Configuration and troubleshooting

| Problem | Fix |
|---|---|
| Cannot reach Ollama / model missing | `ollama serve`, then `ollama pull qwen2.5:3b-instruct` |
| Good questions refused | run `python -m atlas.cli calibrate`, lower `retrieval.min_score` in the workspace YAML |
| Good answers flagged "ungrounded" | set `guardrails.groundedness_action: warn` |
| Chroma errors on Windows | set `ATLAS_VECTOR_BACKEND=numpy` |

## Layout

`atlas/` (ingestion, retrieval, generation, guardrails, evaluation, observability, api) · `ui/` (Streamlit) · `prompts/` · `workspaces/` · `data/` (sample docs, golden set) · `tests/` (89 tests) · `scripts/` · `.github/workflows/ci.yml`

## Limitations

- No authentication: roles are chosen by the caller, which demonstrates retrieval-level access control, not identity.
- Injection detection is pattern-based and the groundedness check is lexical, so novel attacks and fluent paraphrased errors can slip through.
- No OCR for scanned PDFs; single-process SQLite/Chroma suits a laptop or small team. Sample data is synthetic.

MIT License.
