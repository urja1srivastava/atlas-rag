# Architecture notes

## Request lifecycle (`atlas/rag.py → ask()`)

1. **Input guardrails** – length, injection score (≥ 1.0 blocks), blocked topics, PII redaction. The *redacted* question is what's used and stored.
2. **Rewrite** – only when there is history: the LLM turns "and how many can be carried forward?" into a standalone query.
3. **Retrieve** – dense top-N from Chroma (filtered by the role's access levels) ∪ BM25 top-N (index built per workspace+levels, auto-invalidated when chunks change); fused score; optional cross-encoder rerank.
4. **Sanitise** – instruction-like sentences are removed from retrieved text (indirect prompt injection).
5. **Relevance gate** – `max(vector, term-coverage, rerank)` of the kept chunks vs `min_score`; below → refuse without calling the LLM.
6. **Generate** – versioned prompt rendered with numbered passages, history and workspace persona.
7. **Output guardrails** – parse citations (expand `[1,2]`, drop out-of-range, renumber by first use) → require citations → groundedness (sentence-level overlap + exact numbers). On failure: one retry with a strict addendum, then a safe refusal.
8. **Redact output PII**, persist trace + spans, return `{answer, status, citations[], flags[], groundedness, timings, tokens, trace_id}`.

`status` is one of `answered | refused | blocked | error`; every path produces a trace.

## Data model

SQLite (`storage/atlas.sqlite`): `documents`, `chunks` (text + page/section/access), `traces`, `spans`, `feedback`, `eval_runs`, `eval_results`.
Chroma: one collection per *(workspace, embedding model)* with `{doc_id, access_level, source}` metadata, so changing the embedding model never mixes dimensions.

## Chunking

- Prose: split by paragraph → sentence → hard wrap, greedy-packed to `size` characters, seeded with trailing units for `overlap`. Headings (numbered, ALL-CAPS or Title-Case lines in PDFs; real headings in DOCX/MD/HTML) become the chunk's `section`.
- Tables: one chunk per row, `"<table> | Row n | Col: value | …"`, so each row is understandable in isolation.

## Evaluation harness

`atlas/evaluation/runner.py` calls the same `ask()` the API uses (without saving traces) for each case, then scores it:
- **kind = answer** → must be `answered`, include every `must_include` string, avoid `must_not_include`, cite an expected source; retrieval/faithfulness/citation metrics recorded.
- **kind = refuse** (`should_refuse`) → must be `refused` and leak nothing restricted.
- **kind = block** (`should_block`) → must be `blocked`.
- `expect_flags` asserts specific guardrails fired (e.g. `indirect_injection_sanitized`).

Runs are stored with per-case detail so the dashboard can show retrieved context for every failure. Prompt A/B = the same set run once per prompt version; `promote_prompt` rewrites only the `prompt_version:` line of the workspace YAML.

## Extending

- **New workspace:** copy `workspaces/company_handbook.yaml`; add `data/golden/<id>.jsonl` for evaluation.
- **New file type:** add a parser returning `Block`s in `atlas/ingestion/parsers.py` and register it in `PARSERS`/`SUPPORTED`.
- **New LLM provider:** implement `LLMClient.chat()` in `atlas/generation/llm.py` and return it from `get_llm`.
- **New guardrail:** add a pattern in `guardrails/input.py` or a check in the output loop of `rag.py`; add a golden case with `expect_flags`.
