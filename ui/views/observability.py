"""Observability: latency, stage breakdown, guardrail triggers, feedback, trace explorer."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (ApiError, current_workspace, flag_pills, fmt_ms, get_client, loc, status_pill)

client = get_client()
ws, role = current_workspace()

hd, rf = st.columns([5, 1])
hd.subheader("📈 Observability")
if rf.button("🔄 Refresh", use_container_width=True):
    st.rerun()

hours = {"Last hour": 1, "Last 24 hours": 24, "Last 7 days": 24 * 7, "Last 30 days": 24 * 30}
choice = st.radio("Window", list(hours), index=2, horizontal=True, label_visibility="collapsed")
try:
    m = client.get("/metrics", workspace=ws, hours=hours[choice])
    traces = client.get("/traces", workspace=ws, limit=100)
except ApiError as exc:
    st.error(str(exc))
    st.stop()

if not m["n_requests"]:
    st.info("No requests in this window. Ask something on the Chat page and come back.", icon="📭")
    st.stop()

a, b, c, d, e = st.columns(5)
a.metric("Requests", m["n_requests"])
b.metric("Latency p50", fmt_ms(m["latency_ms"]["p50"]))
c.metric("Latency p95", fmt_ms(m["latency_ms"]["p95"]))
d.metric("Refusal rate", f"{m['refusal_rate']:.0%}", help="Refused ÷ (answered + refused). Blocked requests are counted separately.")
fb = m["feedback"]
e.metric("Helpful feedback", "–" if fb["ratio"] is None else f"{fb['ratio']:.0%}", help=f"👍 {fb['up']} · 👎 {fb['down']}")

c1, c2 = st.columns(2)
with c1:
    st.markdown("##### Latency per request")
    ts = pd.DataFrame(m["timeseries"])
    colors = {"answered": "#10b981", "refused": "#6366f1", "blocked": "#ef4444", "error": "#f59e0b"}
    fig = go.Figure()
    for s, grp in ts.groupby("status"):
        fig.add_trace(go.Scatter(x=pd.to_datetime(grp["created_at"]), y=grp["total_ms"], mode="markers", name=s,
                                 marker=dict(color=colors.get(s, "#999"), size=8)))
    fig.update_layout(height=300, margin=dict(t=10, b=10), yaxis_title="ms", template="plotly_white",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)
with c2:
    st.markdown("##### Average time per pipeline stage")
    order = ["input_guardrails", "rewrite", "retrieve", "vector", "bm25", "rerank", "generate", "generate_retry", "output_guardrails"]
    st_ms = {k: v for k, v in m["stage_avg_ms"].items()}
    names = [k for k in order if k in st_ms] + [k for k in st_ms if k not in order]
    top = [n for n in names if n not in ("vector", "bm25", "rerank")]   # children are inside "retrieve"
    fig = go.Figure(go.Bar(y=top[::-1], x=[st_ms[n] for n in top][::-1], orientation="h", marker_color="#6366f1",
                           text=[fmt_ms(st_ms[n]) for n in top][::-1], textposition="outside", cliponaxis=False))
    fig.update_layout(height=300, margin=dict(t=10, b=10, r=90), xaxis_title="ms", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    st.markdown("##### Outcomes")
    sc = m["status_counts"]
    fig = go.Figure(go.Pie(labels=list(sc), values=list(sc.values()), hole=.55,
                           marker=dict(colors=[{"answered": "#10b981", "refused": "#6366f1", "blocked": "#ef4444",
                                                "error": "#f59e0b"}.get(k, "#999") for k in sc])))
    fig.update_layout(height=280, margin=dict(t=10, b=10), legend=dict(orientation="h", y=-0.1))
    st.plotly_chart(fig, use_container_width=True)
with c4:
    st.markdown("##### Guardrail triggers")
    fc = m["flag_counts"]
    if fc:
        fig = go.Figure(go.Bar(y=list(fc)[::-1], x=list(fc.values())[::-1], orientation="h", marker_color="#f59e0b"))
        fig.update_layout(height=280, margin=dict(t=10, b=10), template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption("No guardrail has fired in this window.")
tk = m["tokens"]
st.caption(f"Tokens in window: {tk['prompt']:,} prompt + {tk['completion']:,} completion. "
           "Cost is $0 - everything runs locally - so tokens are the usage proxy.")

st.divider()
st.markdown("##### Trace explorer")
status_filter = st.selectbox("Filter by outcome", ["all", "answered", "refused", "blocked", "error"], label_visibility="collapsed")
rows = [t for t in traces if status_filter == "all" or t["status"] == status_filter]
for t in rows[:40]:
    head = f"{t['created_at'][11:19]} · {t['status']} · {fmt_ms(t['total_ms'])} · {t['question'][:80]}"
    with st.expander(head):
        full = client.get(f"/traces/{t['id']}")
        st.markdown(status_pill(full["status"]) + flag_pills(full["flags"]), unsafe_allow_html=True)
        st.markdown(f"**Question:** {full['question']}  \n**Role:** {full['role']} · **Prompt:** {full['prompt_version']} · "
                    f"**Model:** {full['model']}")
        if full["rewritten_query"] and full["rewritten_query"] != full["question"]:
            st.caption(f"Rewritten query: {full['rewritten_query']}")
        st.markdown("**Answer:** " + (full["answer"] or "–").replace("$", "\\$"))

        spans = full["spans"]
        if spans:
            fig = go.Figure()
            for s in spans:
                child = s["name"] in ("vector", "bm25", "rerank")
                fig.add_trace(go.Bar(y=[s["name"]], x=[max(s["duration_ms"], 0.05)], base=[s["start_ms"]], orientation="h",
                                     marker_color="#a5b4fc" if child else "#6366f1", showlegend=False,
                                     hovertemplate=f"{s['name']}: {s['duration_ms']:.1f} ms<extra></extra>"))
            fig.update_layout(height=60 + 34 * len(spans), margin=dict(t=5, b=5, l=0), xaxis_title="ms since request start",
                              yaxis=dict(autorange="reversed"), template="plotly_white")
            st.plotly_chart(fig, use_container_width=True, key=f"tl_{t['id']}")
        p = full["payload"]
        if p.get("groundedness") is not None:
            st.caption(f"Groundedness {p['groundedness']:.0%} · top relevance {p.get('relevance', 0):.2f} · "
                       f"tokens {full['prompt_tokens']}+{full['completion_tokens']}")
        for k, ch in enumerate(p.get("retrieved", []), 1):
            st.caption(f"{k}. {loc(ch)} · fused {ch['score']:.2f} (vec {ch['vec_score']:.2f}, bm25 {ch['bm25_score']:.2f})"
                       + (f", rerank {ch['rerank_score']:.2f}" if ch.get("rerank_score") is not None else ""))
        for f in full["feedback"]:
            st.caption(("👍" if f["rating"] > 0 else "👎") + f" {f['comment'] or ''} ({f['created_at'][:16]})")
