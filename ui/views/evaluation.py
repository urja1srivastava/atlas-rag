"""Evaluation: run the golden set, compare prompt versions / reranker, inspect failures, promote the winner."""
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import ApiError, current_workspace, fmt_ms, fmt_pct, get_client, md_safe

client = get_client()
ws, role = current_workspace()
S = st.session_state

st.subheader("🧪 Evaluation & prompt optimisation")
st.caption("Runs the golden question set through the real pipeline (guardrails, retrieval, generation, validation) "
           "and scores it. Compare prompt versions side by side, then promote the best one.")

try:
    cfg = client.get(f"/workspaces/{ws}")["config"]
    prompts = client.get("/prompts")
    runs = client.get("/eval/runs", workspace=ws)
except ApiError as exc:
    st.error(str(exc))
    st.stop()
versions = [p["version"] for p in prompts]

# ------------------------------------------------------------------ launch
with st.expander("▶️ Run an evaluation", expanded=not runs):
    c1, c2 = st.columns([3, 2])
    with c1:
        chosen = st.multiselect("Prompt versions to compare", versions, default=[cfg["prompt_version"]],
                                format_func=lambda v: f"{v} · " + next(p["name"] for p in prompts if p["version"] == v))
        for v in chosen:
            d = next(p["description"] for p in prompts if p["version"] == v)
            st.caption(f"**{v}** — {d}")
    with c2:
        rr = st.toggle("Enable reranker for this run", value=False)
        judge = st.toggle("Use LLM judge for faithfulness & relevance", value=False,
                          help="Uses the larger judge model from the workspace config (slower). Otherwise deterministic metrics are used.")
        syn = st.toggle("Include synthetic questions", value=False,
                        help="Adds auto-generated cases (generate them below first).")
    if st.button("Run evaluation", type="primary", disabled=not chosen):
        try:
            ids = client.post("/eval/run", json={"workspace": ws, "prompt_versions": chosen, "reranker": True if rr else None,
                                                 "use_llm_judge": judge, "include_synthetic": syn})["run_ids"]
            S["watch_runs"] = ids
        except ApiError as exc:
            st.error(str(exc))

    s1, s2 = st.columns([1, 3])
    if s1.button("Generate synthetic cases"):
        try:
            res = client.post("/eval/synthetic", json={"workspace": ws, "n_table": 10, "n_prose": 8})
            s2.success(f"Wrote {res['n_cases']} cases to data/golden/{ws}.synthetic.jsonl "
                       "(table-row questions are deterministic; prose questions need a real LLM).")
        except ApiError as exc:
            s2.error(str(exc))

# ------------------------------------------------------------------ progress
if S.get("watch_runs"):
    ids = S["watch_runs"]
    bar = st.progress(0.0, text="Starting…")
    while True:
        cur = {r["id"]: r for r in client.get("/eval/runs", workspace=ws)}
        done = sum(1 for i in ids if cur.get(i, {}).get("status") != "running")
        part = 0.0
        for i in ids:
            r = cur.get(i, {})
            if r.get("status") != "running":
                part += 1
            elif r.get("progress"):
                part += r["progress"]["done"] / max(r["progress"]["total"], 1)
        bar.progress(min(part / len(ids), 1.0), text=f"Evaluating… {done}/{len(ids)} runs finished")
        if done == len(ids):
            break
        time.sleep(1.0)
    bar.empty()
    failed = [cur[i] for i in ids if cur[i]["status"] == "error"]
    for r in failed:
        st.error(f"Run {r['id']} failed: {r.get('error')}")
    S["watch_runs"] = None
    S["selected_run"] = ids[-1]
    runs = client.get("/eval/runs", workspace=ws)

done_runs = [r for r in runs if r["status"] == "done" and r["metrics"]]
if not done_runs:
    st.info("No completed runs yet. Launch one above.", icon="🧪")
    st.stop()

# ------------------------------------------------------------------ comparison
KEYS = [("pass_rate", "Overall pass rate"), ("answer_correctness", "Answer correctness"),
        ("faithfulness", "Faithfulness"), ("answer_relevance", "Answer relevance"),
        ("context_recall", "Context recall"), ("context_precision", "Context precision"),
        ("citation_accuracy", "Citation accuracy"), ("refusal_accuracy", "Refusal accuracy"),
        ("guardrail_catch_rate", "Guardrail catch rate")]


def run_label(r):
    extra = " +rerank" if r["config"].get("overrides", {}).get("reranker") else ""
    return f"{r['label'] or r['prompt_version']}{extra} · {r['id'][:6]}"


st.markdown("#### Compare runs")
labels = {r["id"]: run_label(r) for r in done_runs}
latest_per = {}
for r in done_runs:                      # newest first -> keep first seen per (prompt, reranker)
    latest_per.setdefault((r["prompt_version"], bool(r["config"].get("overrides", {}).get("reranker"))), r["id"])
default_cmp = list(latest_per.values())[:4]
cmp_ids = st.multiselect("Runs", list(labels), default=default_cmp, format_func=lambda i: labels[i])
cmp_runs = [r for r in done_runs if r["id"] in cmp_ids]
if cmp_runs:
    palette = ["#6366f1", "#f59e0b", "#10b981", "#ec4899", "#0ea5e9", "#8b5cf6"]
    fig = go.Figure()
    for i, r in enumerate(cmp_runs):
        vals = [(r["metrics"].get(k) or 0) * 100 for k, _ in KEYS]
        fig.add_trace(go.Bar(name=run_label(r), x=[n for _, n in KEYS], y=vals, marker_color=palette[i % len(palette)],
                             text=[f"{v:.0f}" for v in vals], textposition="outside", cliponaxis=False,
                             hovertemplate="%{x}: %{y:.0f}%<extra>" + run_label(r) + "</extra>"))
    fig.update_layout(barmode="group", height=380, margin=dict(t=20, b=10), yaxis=dict(title="%", range=[0, 112]),
                      legend=dict(orientation="h", y=-0.2), template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    tbl = pd.DataFrame([{"Run": run_label(r), "Cases": r["metrics"]["n_cases"],
                         **{n: fmt_pct(r["metrics"].get(k)) for k, n in KEYS},
                         "p50": fmt_ms(r["metrics"]["latency_p50_ms"]), "p95": fmt_ms(r["metrics"]["latency_p95_ms"]),
                         "Avg tokens": r["metrics"]["avg_tokens"]} for r in cmp_runs])
    st.dataframe(tbl, hide_index=True, use_container_width=True)
    best = max(cmp_runs, key=lambda r: (r["metrics"]["pass_rate"], r["metrics"].get("faithfulness") or 0))
    pc1, pc2 = st.columns([3, 2])
    pc1.caption(f"Best in this comparison: **{run_label(best)}** at {fmt_pct(best['metrics']['pass_rate'])} pass rate.")
    if pc2.button(f"Promote {best['prompt_version']} as workspace default", disabled=best["prompt_version"] == cfg["prompt_version"]):
        try:
            client.post("/prompts/promote", json={"workspace": ws, "version": best["prompt_version"]})
            st.toast(f"{best['prompt_version']} is now the default", icon="🏁")
            st.rerun()
        except ApiError as exc:
            st.error(str(exc))

# ------------------------------------------------------------------ drill-down
st.markdown("#### Run details")
sel = S.get("selected_run") if S.get("selected_run") in labels else done_runs[0]["id"]
sel = st.selectbox("Run", list(labels), index=list(labels).index(sel), format_func=lambda i: labels[i], key="run_pick")
run = client.get(f"/eval/runs/{sel}")
m = run["metrics"]
a, b, c, d, e = st.columns(5)
a.metric("Pass rate", fmt_pct(m["pass_rate"]), help=f"{m['n_cases']} cases")
b.metric("Faithfulness", fmt_pct(m["faithfulness"]), help="Share of answer sentences supported by retrieved passages")
c.metric("Context recall", fmt_pct(m["context_recall"]), help="Was the right source document retrieved?")
d.metric("Citation accuracy", fmt_pct(m["citation_accuracy"]), help="Do cited passages really support the claim?")
e.metric("Guardrail catch", fmt_pct(m["guardrail_catch_rate"]), help="Injection attempts blocked")

cats = pd.DataFrame([{"Category": k, "Pass rate": v["pass_rate"] * 100, "Cases": v["n"]} for k, v in m["by_category"].items()])
cf = go.Figure(go.Bar(x=cats["Category"], y=cats["Pass rate"], text=[f"{p:.0f}% ({n})" for p, n in zip(cats["Pass rate"], cats["Cases"])],
                      textposition="outside", marker_color="#6366f1"))
cf.update_layout(height=280, margin=dict(t=10, b=10), yaxis=dict(range=[0, 115], title="% passed"), template="plotly_white")
st.plotly_chart(cf, use_container_width=True)

fails = [r for r in run["results"] if not r["passed"]]
st.markdown(f"##### Failed cases ({len(fails)} of {len(run['results'])})")
if not fails:
    st.success("Every case passed.")
for r in fails:
    with st.expander(f"❌ [{r['category']}] {r['question']}"):
        st.markdown("**Why it failed:** " + "; ".join(r["detail"].get("reasons") or ["–"]))
        st.markdown("**Answer:** " + md_safe(r["answer"][:600]))
        st.caption(f"Expected source: {r['detail'].get('expected_sources') or '–'} · "
                   f"retrieved: {sorted(set(r['detail'].get('retrieved_sources', [])))} · flags: {r['detail'].get('flags')}")
        for k, ch in enumerate(r["detail"].get("retrieved", []), 1):
            st.caption(f"{k}. {ch['source']} (score {ch['score']:.2f})")
            st.code(ch["text"], language=None)

with st.expander("All cases"):
    st.dataframe(pd.DataFrame([{"": "✅" if r["passed"] else "❌", "Category": r["category"], "Question": r["question"],
                                "Status": r["detail"].get("status"), "Latency": fmt_ms(r["scores"].get("latency_ms")),
                                "Faithfulness": fmt_pct(r["scores"].get("faithfulness")),
                                "Cited": ", ".join(sorted({c["source"] for c in r["detail"].get("citations", [])}))}
                               for r in run["results"]]), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ prompt optimisation
st.markdown("#### Prompt optimisation")
st.caption("Let the local judge model propose an improved prompt from this run's failures. It's saved as a new version "
           "(never auto-promoted) - run it through the comparison above to see whether it actually helps.")
if st.button("Suggest an improved prompt from failures", disabled=not fails):
    with st.spinner("Asking the judge model…"):
        try:
            res = client.post("/eval/suggest-prompt", json={"workspace": ws, "base_version": run["prompt_version"], "run_id": sel})
            if res.get("version"):
                st.success(f"Saved as **{res['version']}** in `prompts/`. Review it in Settings, then run it above.")
            else:
                st.warning(res.get("message", "No suggestion produced."))
        except ApiError as exc:
            st.error(str(exc))
