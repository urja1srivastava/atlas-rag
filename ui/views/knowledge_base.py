"""Knowledge base: upload, ingest, inspect, delete."""
import pandas as pd
import streamlit as st

from common import ApiError, current_workspace, get_client

client = get_client()
ws, role = current_workspace()

st.subheader("📚 Knowledge Base")
try:
    detail = client.get(f"/workspaces/{ws}")
    docs = client.get("/documents", workspace=ws)
except ApiError as exc:
    st.error(str(exc))
    st.stop()
cfg = detail["config"]
levels = list(dict.fromkeys(lv for ls in cfg["roles"].values() for lv in ls))

m1, m2, m3 = st.columns(3)
m1.metric("Documents", detail["documents"])
m2.metric("Chunks (embedded)", detail["chunks"])
m3.metric("Embedding model", cfg["embedding"]["model"].split("/")[-1])

S = st.session_state
ICON = {"ingested": "✅", "replaced": "🔄", "unchanged": "⏭️", "skipped_duplicate": "♻️", "failed": "❌"}


def show_results(results):
    st.dataframe(pd.DataFrame([{"": ICON.get(r["status"], ""), "File": r["filename"], "Result": r["status"].replace("_", " "),
                                "Chunks": r["n_chunks"], "Note": r["message"]} for r in results]),
                 hide_index=True, use_container_width=True)


if S.get("kb_results"):
    with st.container(border=True):
        st.markdown("**Last ingestion**")
        show_results(S.pop("kb_results"))

up, samples = st.columns([3, 2], gap="large")
with up:
    st.markdown("##### Add documents")
    files = st.file_uploader("PDF, DOCX, TXT, MD, HTML, CSV, XLSX or JSON", accept_multiple_files=True,
                             type=["pdf", "docx", "txt", "md", "html", "htm", "csv", "xlsx", "json"])
    level = st.selectbox("Access level", levels, help="Only roles that include this level can retrieve these documents.")
    if st.button("Ingest files", type="primary", disabled=not files):
        with st.spinner("Parsing, chunking and embedding…"):
            try:
                S["kb_results"] = client.upload(ws, level, [(f.name, f.getvalue()) for f in files])["results"]
            except ApiError as exc:
                st.error(str(exc))
            else:
                st.rerun()
with samples:
    st.markdown("##### Demo corpus")
    st.caption("A synthetic company (Northwind Labs): HR policy PDF, IT guide DOCX, pricing XLSX, FAQ and salary CSVs, "
               "a product MD page, and an HTML page containing a hidden prompt-injection payload. "
               "`salary_bands.csv` is marked **confidential**.")
    if st.button("Load sample documents"):
        with st.spinner("Ingesting sample set…"):
            try:
                S["kb_results"] = client.post("/ingest/samples", workspace=ws)["results"]
            except ApiError as exc:
                st.error(str(exc))
            else:
                st.rerun()

st.divider()
st.markdown("##### Documents")
if not docs:
    st.caption("Nothing ingested yet.")
for d in docs:
    c = st.columns([4, 1.2, 1.4, 1, 1.6, 0.9])
    c[0].markdown(f"**{d['filename']}**")
    c[1].caption(d["doc_type"])
    c[2].caption(("🔒 " if d["access_level"] != "public" else "") + d["access_level"])
    c[3].caption(f"{d['n_chunks']} chunks")
    c[4].caption(d["ingested_at"][:16].replace("T", " "))
    if c[5].button("Delete", key=f"del_{d['id']}"):
        try:
            client.delete(f"/documents/{d['id']}")
            st.rerun()
        except ApiError as exc:
            st.error(str(exc))
    with st.expander(f"Preview chunks · {d['filename']}", expanded=False):
        try:
            for ch in client.get(f"/documents/{d['id']}/chunks", limit=8):
                where = " · ".join(x for x in [f"p.{ch['page']}" if ch["page"] else "", ch["section"] or ""] if x)
                st.caption(where or "—")
                st.code(ch["text"], language=None)
        except ApiError as exc:
            st.error(str(exc))
