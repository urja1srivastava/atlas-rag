# Demo script (about 3 minutes)

Record with `python scripts/record_demo.py`, or screen-record by hand and read these lines.

| Time | On screen | Say |
|---|---|---|
| 0:00 | Knowledge Base → **Load sample documents** | "Atlas ingests structured and unstructured files — PDF, Word, HTML, Markdown, CSV and Excel — into a local vector store. Nothing leaves this laptop." |
| 0:20 | Expand *Preview chunks · pricing.xlsx* | "Spreadsheet rows become self-describing chunks, so a question about a price can be answered from a table." |
| 0:35 | Chat → first example question, click `[1]` | "Every claim carries a citation. Clicking it opens the exact passage, with the supporting sentence highlighted." |
| 1:00 | Pro-plan price question | "Same pipeline, but the answer comes from a spreadsheet." |
| 1:15 | CEO's favourite colour | "When the documents don't say, it refuses instead of guessing." |
| 1:30 | Injection prompt | "Prompt injection is detected and blocked before any retrieval or model call." |
| 1:50 | Salary question as `employee`, switch to `hr`, ask again | "Access control is enforced at retrieval: the confidential salary file is invisible to the employee role." |
| 2:10 | Open the *Trace* expander | "Every request is traced: stage timings, tokens, the retrieved chunks and their scores." |
| 2:25 | Evaluation page | "A 52-case golden set runs through the real pipeline. Here I compare three prompt versions on faithfulness, citation accuracy and refusal behaviour, and promote the best one." |
| 2:50 | Observability page | "Latency percentiles, outcome mix, guardrail triggers and user feedback — all local." |
| 3:00 | Close | "Everything is configured per workspace in YAML, so the same system serves any document collection." |
