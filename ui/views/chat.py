"""Chat: cited answers, clickable sources, feedback, per-answer trace."""
import streamlit as st

from common import (ApiError, current_workspace, flag_pills, fmt_ms, get_client, highlight_support, loc, md_safe,
                    pill, status_pill)

client = get_client()
ws, role = current_workspace()

# ------------------------------------------------------------------ state
S = st.session_state
S.setdefault("messages", [])
S.setdefault("selected_source", None)
S.setdefault("pending", None)
S.setdefault("feedback_given", {})
if S.get("chat_key") != (ws, role):          # switching workspace or role starts a fresh conversation
    S.update(chat_key=(ws, role), messages=[], selected_source=None, pending=None)

try:
    detail = client.get(f"/workspaces/{ws}")
    health = client.get("/health")
    prompts = client.get("/prompts")
except ApiError as exc:
    st.error(str(exc))
    st.stop()
cfg = detail["config"]


def select_source(c: dict, answer: str) -> None:
    S.selected_source = {**c, "_answer": answer}


def send_feedback(trace_id: str, rating: int) -> None:
    try:
        client.post("/feedback", json={"trace_id": trace_id, "rating": rating})
        S.feedback_given[trace_id] = rating
    except ApiError as exc:
        st.toast(str(exc), icon="⚠️")


def queue(q: str) -> None:
    S.messages.append({"role": "user", "content": q})
    S.pending = q


# ------------------------------------------------------------------ header + controls
head, ctl = st.columns([3, 2])
with head:
    st.subheader(f"💬 {cfg['name']}")
    st.caption(cfg["description"])
with ctl:
    with st.popover("⚙️ Query options", use_container_width=True):
        versions = [p["version"] for p in prompts]
        pv = st.selectbox("Prompt version", versions, index=versions.index(cfg["prompt_version"])
                          if cfg["prompt_version"] in versions else 0, key="chat_prompt",
                          format_func=lambda v: f"{v} · " + next(p["name"] for p in prompts if p["version"] == v))
        rerank = st.toggle("Cross-encoder reranker", value=cfg["retrieval"]["reranker"],
                           help="More precise, slower on CPU. Downloads a ~1 GB model on first use.")
        if st.button("🗑️ Clear conversation", use_container_width=True):
            S.update(messages=[], selected_source=None, pending=None)
            st.rerun()

if not health["llm"].get("ok", True) and cfg["llm"]["provider"] == "ollama":
    st.warning(
        "**The local model isn't reachable.** Start Ollama and pull the model:\n\n"
        f"`ollama serve` &nbsp;·&nbsp; `ollama pull {cfg['llm']['model']}`\n\n"
        "Retrieval still works, but answers need the model.", icon="🔌")
elif cfg["llm"]["provider"] == "ollama" and health["llm"].get("model_installed") is False:
    st.warning(f"Model `{cfg['llm']['model']}` is not installed. Run `ollama pull {cfg['llm']['model']}`.", icon="📦")
if detail["documents"] == 0:
    st.info("This workspace has no documents yet. Open **Knowledge Base** and upload files or load the sample set.", icon="📚")

chat_col, src_col = st.columns([5, 3], gap="large")


# ------------------------------------------------------------------ rendering
def render_assistant(i: int, m: dict) -> None:
    r = m["meta"]
    status = r["status"]
    if status == "blocked":
        st.warning(f"🛡️ {m['content']}")
    elif status == "error":
        st.error(m["content"])
    elif status == "refused":
        st.info(m["content"], icon="🔎")
    else:
        st.markdown(md_safe(m["content"]))
    badges = flag_pills(r["flags"])
    if badges:
        st.markdown(badges, unsafe_allow_html=True)

    if r["citations"]:
        cols = st.columns(min(len(r["citations"]), 4))
        for j, c in enumerate(r["citations"]):
            cols[j % len(cols)].button(f"[{c['n']}] {loc(c)}", key=f"cite_{i}_{c['n']}", on_click=select_source,
                                       args=(c, m["content"]), use_container_width=True)
    if r.get("trace_id"):
        tid = r["trace_id"]
        fb = st.columns([1, 1, 8])
        given = S.feedback_given.get(tid)
        fb[0].button("👍", key=f"up_{tid}", on_click=send_feedback, args=(tid, 1), disabled=given is not None,
                     type="primary" if given == 1 else "secondary")
        fb[1].button("👎", key=f"dn_{tid}", on_click=send_feedback, args=(tid, -1), disabled=given is not None,
                     type="primary" if given == -1 else "secondary")
        with st.expander("Trace · " + " · ".join(x for x in [fmt_ms(r["total_ms"]), r["prompt_version"], r["model"]] if x)):
            st.markdown(status_pill(status) + (pill(f"grounded {r['groundedness']:.0%}", "ok")
                                              if r.get("groundedness") is not None else "")
                        + pill(f"relevance {r['relevance']:.2f}", "info"), unsafe_allow_html=True)
            if r["rewritten_query"] and r["rewritten_query"] != m.get("question"):
                st.caption(f"Search query after rewriting: _{r['rewritten_query']}_")
            if r["timings"]:
                st.caption(" · ".join(f"**{k}** {fmt_ms(v)}" for k, v in r["timings"].items()))
            st.caption(f"Tokens: {r['tokens']['prompt']} prompt + {r['tokens']['completion']} completion · trace `{tid}`")
            for k, c in enumerate(r["retrieved"], 1):
                st.markdown(f"**{k}. {loc(c)}** · fused {c['score']:.2f} (vector {c['vec_score']:.2f} · "
                            f"BM25 {c['bm25_score']:.2f})")
                st.code(c["text"][:300], language=None)


with chat_col:
    if not S.messages:
        st.markdown("##### Ask anything about the documents in this workspace")
        st.caption("Every claim in an answer links to the passage it came from. If the documents don't say, Atlas says so.")
        examples = cfg.get("example_questions") or []
        for k, q in enumerate(examples[:6]):
            st.button(q, key=f"ex_{k}", on_click=queue, args=(q,), use_container_width=True)

    for i, m in enumerate(S.messages):
        with st.chat_message(m["role"], avatar="🧑‍💼" if m["role"] == "user" else "🧭"):
            if m["role"] == "user":
                st.markdown(md_safe(m["content"]))
            else:
                render_assistant(i, m)

    if S.pending:
        q, S.pending = S.pending, None
        history = [{"role": m["role"], "content": m["content"]} for m in S.messages[:-1]][-6:]
        with st.chat_message("assistant", avatar="🧭"):
            with st.spinner("Searching documents and drafting an answer…"):
                try:
                    res = client.post("/ask", json={
                        "workspace": ws, "question": q, "role": role, "history": history,
                        "prompt_version": S.get("chat_prompt"), "overrides": {"reranker": rerank},
                    })
                except ApiError as exc:
                    res = {"status": "error", "answer": str(exc), "citations": [], "flags": [], "trace_id": None,
                           "retrieved": [], "timings": {}, "total_ms": 0, "prompt_version": "", "model": "",
                           "tokens": {"prompt": 0, "completion": 0}, "relevance": 0, "rewritten_query": q,
                           "groundedness": None}
        S.messages.append({"role": "assistant", "content": res["answer"], "meta": res, "question": q})
        S.selected_source = {**res["citations"][0], "_answer": res["answer"]} if res["citations"] else None
        st.rerun()

# ------------------------------------------------------------------ source viewer
with src_col:
    st.markdown("##### 📄 Source viewer")
    c = S.selected_source
    if c:
        meta = [f"<b>{c['source'].replace('<', '&lt;')}</b>"]
        if c.get("page"):
            meta.append(f"page {c['page']}")
        if c.get("section"):
            meta.append(f"section: {c['section']}")
        meta.append(f"access: {c.get('access_level', 'public')}")
        meta.append(f"match {c['score']:.2f}")
        st.markdown(f'<div class="src-card"><div class="src-meta">[{c["n"]}] · ' + " · ".join(meta) + "</div>"
                    f'<div class="src-text">{highlight_support(c["text"], c.get("_answer", ""), c["n"])}</div></div>',
                    unsafe_allow_html=True)
        st.caption("Highlighted: the sentence(s) that support the claim you clicked.")
    else:
        st.caption("Click a citation chip under an answer to see the exact passage it came from.")
        docs = client.get("/documents", workspace=ws)
        if docs:
            st.markdown("**Documents in this workspace**")
            for d in docs:
                lock = " 🔒" if d["access_level"] != "public" else ""
                st.caption(f"• {d['filename']}{lock} — {d['n_chunks']} chunks")

if prompt := st.chat_input(f"Ask {cfg['assistant_name']} a question…"):
    queue(prompt)
    st.rerun()
