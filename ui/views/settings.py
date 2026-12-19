"""Settings: workspace YAML editor, model/runtime status, prompt viewer, new workspace."""
import json

import streamlit as st

from common import ApiError, current_workspace, get_client

client = get_client()
ws, role = current_workspace()

st.subheader("⚙️ Settings")

try:
    detail = client.get(f"/workspaces/{ws}")
    health = client.get("/health")
    prompts = client.get("/prompts")
except ApiError as exc:
    st.error(str(exc))
    st.stop()

t1, t2, t3, t4 = st.tabs(["Workspace config", "Model & runtime", "Prompts", "New workspace"])

with t1:
    st.caption("Everything domain-specific - persona, tone, chunking, retrieval, guardrails, roles, model - lives in this file. "
               "Changing the embedding model or chunking means re-ingesting your documents.")
    text = st.text_area("YAML", detail["yaml"], height=560, key=f"yaml_{ws}", label_visibility="collapsed")
    if st.button("Save configuration", type="primary"):
        try:
            client.put(f"/workspaces/{ws}", json={"yaml": text})
            st.success("Saved. New settings apply to the next request.")
        except ApiError as exc:
            st.error(f"Not saved - {exc}")

with t2:
    llm = health["llm"]
    cfg = detail["config"]
    if cfg["llm"]["provider"] == "mock" or health.get("llm_override") == "mock":
        st.info("This workspace uses the **mock** provider: a deterministic extractive stand-in for tests and CI. "
                "Set `llm.provider: ollama` for real answers.", icon="🧪")
    elif llm.get("ok"):
        st.success(f"Ollama is running · {len(llm.get('models', []))} models installed", icon="✅")
        st.write(", ".join(f"`{m}`" for m in llm.get("models", [])) or "No models pulled yet.")
        if llm.get("model_installed") is False:
            st.warning(f"Configured model `{cfg['llm']['model']}` is missing: `ollama pull {cfg['llm']['model']}`")
    else:
        st.error(f"Ollama is not reachable ({llm.get('error', 'unknown error')}).", icon="🔌")
        st.code(f"ollama serve\nollama pull {cfg['llm']['model']}\nollama pull {cfg['llm']['judge_model']}   # optional: eval judge",
                language="bash")
    st.json({"workspace": ws, "llm": cfg["llm"], "embedding": cfg["embedding"], "retrieval": cfg["retrieval"],
             "overrides": {"ATLAS_EMBEDDER": health["embedder_override"], "ATLAS_LLM": health["llm_override"]}}, expanded=False)

with t3:
    pick = st.selectbox("Version", [p["version"] for p in prompts], format_func=lambda v: f"{v} · " + next(p["name"] for p in prompts if p["version"] == v))
    pr = client.get(f"/prompts/{pick}")
    st.caption(pr.get("description", ""))
    st.markdown("**System prompt**")
    st.code(pr["system"], language="markdown")
    st.markdown("**User prompt**")
    st.code(pr["user"], language="markdown")
    st.caption("Placeholders: `{assistant_name} {workspace_name} {workspace_description} {tone} {extra_rules} {context} {history} {question}`. "
               "Prompt files live in `prompts/*.yaml`; add `v4.yaml` to create a new version.")

with t4:
    st.caption("Create another knowledge domain. It starts from sensible defaults; edit its YAML afterwards.")
    wid = st.text_input("Workspace id", placeholder="research_papers", help="lowercase letters, digits, - and _")
    wname = st.text_input("Display name", placeholder="Research Papers")
    if st.button("Create workspace", disabled=not wid):
        try:
            client.post("/workspaces", json={"id": wid, "name": wname or wid})
            st.session_state["workspace"] = wid
            st.success(f"Created '{wid}'. Switching to it…")
            st.rerun()
        except ApiError as exc:
            st.error(str(exc))
