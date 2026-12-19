from pathlib import Path

import pytest

from atlas.config import settings
from atlas.db import db, rows
from atlas.ingestion import delete_document, ingest_bytes, ingest_directory, list_documents
from atlas.ingestion.parsers import detect_type, looks_like_heading, parse

WS = "company_handbook"
SAMPLES = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


def test_all_sample_formats_parse():
    for name, kind in [("hr_policy.pdf", "pdf"), ("it_security_guide.docx", "docx"), ("office_guide.html", "html"),
                       ("product_overview.md", "markdown"), ("pricing.xlsx", "table"), ("support_faq.csv", "table")]:
        got_kind, blocks = parse((SAMPLES / name).read_bytes(), name)
        assert got_kind == kind and blocks, name


def test_pdf_keeps_page_numbers_and_sections():
    _, blocks = parse((SAMPLES / "hr_policy.pdf").read_bytes(), "hr_policy.pdf")
    assert {b.page for b in blocks} >= {1, 2}
    assert any(b.section and "Notice" in b.section for b in blocks)


def test_table_rows_become_self_describing_chunks():
    _, blocks = parse((SAMPLES / "pricing.xlsx").read_bytes(), "pricing.xlsx")
    pro = next(b for b in blocks if "Plan: Pro" in b.text)
    assert pro.kind == "row"
    assert "Price_per_user_per_month_USD: 20" in pro.text and "Storage_GB: 500" in pro.text
    assert {b.section for b in blocks} == {"Plans", "Add-ons"}      # one section per sheet


def test_docx_table_is_extracted_as_rows():
    _, blocks = parse((SAMPLES / "it_security_guide.docx").read_bytes(), "x.docx")
    assert any(b.kind == "row" and "Confidential" in b.text and "Salary data" in b.text for b in blocks)


def test_heading_detection_is_conservative():
    assert looks_like_heading("2. Notice Period")
    assert looks_like_heading("LEAVE POLICY")
    assert not looks_like_heading("Full-time employees receive 24 days of")
    assert not looks_like_heading("Employees must give 30 days notice.")


def test_unsupported_and_empty_files_fail_cleanly(env):
    with pytest.raises(ValueError):
        detect_type("malware.exe")
    r = ingest_bytes(WS, "bad.exe", b"x")
    assert r.status == "failed" and "Unsupported" in r.message
    r = ingest_bytes(WS, "empty.md", b"   ")
    assert r.status == "failed"
    r = ingest_bytes(WS, "broken.pdf", b"not a pdf")
    assert r.status == "failed"


def test_ingest_directory_applies_access_manifest(loaded):
    docs = {d["filename"]: d for d in list_documents(WS)}
    assert docs["salary_bands.csv"]["access_level"] == "confidential"
    assert docs["hr_policy.pdf"]["access_level"] == "public"
    assert len(docs) == 7


def test_reingest_unchanged_is_a_noop_and_changed_content_replaces(loaded):
    data = (SAMPLES / "product_overview.md").read_bytes()
    assert ingest_bytes(WS, "product_overview.md", data).status == "unchanged"
    r = ingest_bytes(WS, "product_overview.md", data + b"\n## Extra\nNew paragraph about widgets.")
    assert r.status == "replaced"
    with db() as conn:
        n = conn.execute("SELECT COUNT(*) c FROM chunks WHERE source='product_overview.md'").fetchone()["c"]
        assert n == r.n_chunks                      # old chunks were removed, not duplicated


def test_duplicate_content_under_new_name_is_skipped(loaded):
    data = (SAMPLES / "product_overview.md").read_bytes()
    r = ingest_bytes(WS, "copy_of_overview.md", data)
    assert r.status == "skipped_duplicate"


def test_unknown_access_level_rejected(env):
    r = ingest_bytes(WS, "a.md", b"# T\nhello world text here", access_level="top-secret")
    assert r.status == "failed" and "access level" in r.message.lower()


def test_delete_removes_chunks_and_vectors(loaded):
    from atlas.embeddings import get_embedder
    from atlas.config import get_workspace
    from atlas.vectorstore import get_store

    cfg = get_workspace(WS)
    store = get_store(WS, get_embedder(cfg.embedding).tag)
    before = store.count()
    doc = next(d for d in list_documents(WS) if d["filename"] == "pricing.xlsx")
    assert delete_document(doc["id"])
    assert store.count() == before - doc["n_chunks"]
    assert not delete_document(doc["id"])
    with db() as conn:
        assert conn.execute("SELECT COUNT(*) c FROM chunks WHERE doc_id=?", (doc["id"],)).fetchone()["c"] == 0
