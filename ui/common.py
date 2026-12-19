"""Shared Streamlit helpers: API client, styling, formatting, sidebar."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

API_URL = os.getenv("ATLAS_API_URL", "http://localhost:8000").rstrip("/")


class ApiError(Exception):
    pass


class Client:
    """Talks to the FastAPI server if one is running, otherwise runs the same app in-process.

    That means ``streamlit run ui/app.py`` works on its own, and the UI is still a pure
    API client when you start the server separately (``uvicorn atlas.api.main:app``).
    """

    def __init__(self) -> None:
        self.remote = False
        try:
            self.remote = requests.get(f"{API_URL}/health", timeout=1.5).ok
        except Exception:
            self.remote = False
        if self.remote:
            self.http: Any = requests.Session()
            self.base = API_URL
            self._kw = {"timeout": 900}
        else:
            from fastapi.testclient import TestClient

            from atlas.api.main import app

            self.http = TestClient(app)
            self.base = ""
            self._kw = {}

    @property
    def label(self) -> str:
        return f"API server · {API_URL}" if self.remote else "Embedded API (in-process)"

    def _call(self, method: str, path: str, **kw) -> Any:
        try:
            r = getattr(self.http, method)(self.base + path, **self._kw, **kw)
        except requests.ConnectionError as exc:
            raise ApiError(f"Cannot reach the API at {API_URL}. Is it still running?") from exc
        except Exception as exc:
            raise ApiError(f"{type(exc).__name__}: {exc}") from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except Exception:
                detail = r.text
            raise ApiError(str(detail))
        return r.json()

    def get(self, path: str, **params) -> Any:
        return self._call("get", path, params={k: v for k, v in params.items() if v is not None})

    def post(self, path: str, json: Optional[dict] = None, **params) -> Any:
        return self._call("post", path, json=json, params=params or None)

    def put(self, path: str, json: dict) -> Any:
        return self._call("put", path, json=json)

    def delete(self, path: str) -> Any:
        return self._call("delete", path)

    def upload(self, workspace: str, access_level: str, files: List[Tuple[str, bytes]]) -> Any:
        payload = [("files", (name, data, "application/octet-stream")) for name, data in files]
        return self._call("post", "/ingest", data={"workspace": workspace, "access_level": access_level}, files=payload)


@st.cache_resource(show_spinner="Starting Atlas…")
def get_client() -> Client:
    return Client()


# --------------------------------------------------------------------------- styling
CSS = """
<style>
.block-container {padding-top: 4rem; max-width: 1400px;}
.atlas-brand {font-size: 1.35rem; font-weight: 700; letter-spacing: -0.01em;}
.atlas-sub {opacity: .65; font-size: .85rem; margin-top: -.3rem;}
.src-card {border: 1px solid rgba(128,128,128,.28); border-radius: 12px; padding: 14px 16px;
           background: rgba(128,128,128,.06);}
.src-meta {font-size: .8rem; opacity: .75; margin-bottom: 8px;}
.src-text mark {background: rgba(250,204,21,.45); color: inherit; padding: 1px 2px; border-radius: 3px;}
.src-text {white-space: pre-wrap; line-height: 1.55; border-left: 4px solid #6366f1; padding-left: 12px;
           background: rgba(99,102,241,.08); border-radius: 4px; padding-top: 6px; padding-bottom: 6px;}
.pill {display:inline-block; padding: 1px 9px; border-radius: 999px; font-size: .72rem; font-weight: 600;
       border: 1px solid rgba(128,128,128,.35); margin-right: 6px;}
.pill-ok {background: rgba(16,185,129,.15); color: #059669; border-color: rgba(16,185,129,.4);}
.pill-warn {background: rgba(245,158,11,.15); color: #b45309; border-color: rgba(245,158,11,.4);}
.pill-bad {background: rgba(239,68,68,.13); color: #dc2626; border-color: rgba(239,68,68,.4);}
.pill-info {background: rgba(99,102,241,.13); color: #4f46e5; border-color: rgba(99,102,241,.4);}
div[data-testid="stMetric"] {background: rgba(128,128,128,.06); border: 1px solid rgba(128,128,128,.2);
                             padding: 10px 14px; border-radius: 12px;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def pill(text: str, kind: str = "info") -> str:
    return f'<span class="pill pill-{kind}">{text}</span>'


FLAG_LABELS = {
    "prompt_injection": ("Prompt injection blocked", "bad"),
    "override_instructions": ("Instruction override attempt", "bad"),
    "prompt_extraction": ("System-prompt extraction attempt", "bad"),
    "jailbreak": ("Jailbreak attempt", "bad"),
    "bypass_safety": ("Safety-bypass attempt", "bad"),
    "blocked_topic": ("Blocked topic", "bad"),
    "pii_redacted_input": ("PII removed from your question", "warn"),
    "pii_redacted_output": ("PII removed from the answer", "warn"),
    "indirect_injection_sanitized": ("Instruction-like text stripped from a source", "warn"),
    "no_relevant_context": ("No relevant passages found", "info"),
    "low_groundedness": ("Answer failed grounding check", "warn"),
    "ungrounded_answer_blocked": ("Ungrounded answer withheld", "warn"),
    "missing_citations": ("Answer had no citations", "warn"),
    "citation_enforced_refusal": ("Citation rule enforced", "warn"),
    "invalid_citation_removed": ("Invalid citation removed", "warn"),
    "reranker_unavailable": ("Reranker unavailable (skipped)", "warn"),
    "llm_unavailable": ("Model unavailable", "bad"),
}


def flag_pills(flags: List[str]) -> str:
    out, seen = [], set()
    for f in flags:
        label, kind = FLAG_LABELS.get(f, (f.replace("_", " "), "info"))
        if label not in seen:
            seen.add(label)
            out.append(pill(label, kind))
    return "".join(out)


STATUS_PILL = {"answered": ("Answered", "ok"), "refused": ("No evidence", "info"),
               "blocked": ("Blocked", "bad"), "error": ("Error", "bad")}


def status_pill(status: str) -> str:
    label, kind = STATUS_PILL.get(status, (status, "info"))
    return pill(label, kind)


def md_safe(text: str) -> str:
    """Escape `$` (Streamlit would render $...$ as LaTeX) and bold the [n] citation markers."""
    text = (text or "").replace("$", "\\$")
    return re.sub(r"\[(\d+)\]", r"**[\1]**", text)


def fmt_pct(x: Optional[float]) -> str:
    return "–" if x is None else f"{x * 100:.0f}%"


def fmt_ms(x: Optional[float]) -> str:
    if x is None:
        return "–"
    if x < 10:
        return f"{x:.1f} ms"
    return f"{x:.0f} ms" if x < 1000 else f"{x / 1000:.1f} s"


def loc(c: dict) -> str:
    s = c.get("source", "")
    if c.get("page"):
        s += f" · p.{c['page']}"
    elif c.get("section"):
        s += f" · {c['section']}"
    return s


def highlight_support(chunk_text: str, answer: str, n: int) -> str:
    """HTML-escape a passage and <mark> the sentence(s) that support the claim(s) citing [n]."""
    import html

    from atlas.text_utils import content_tokens, split_sentences, strip_citations

    claims = [set(content_tokens(strip_citations(x))) for x in split_sentences(answer or "") if f"[{n}]" in x]
    spans, cursor = [], 0
    for sent in split_sentences(chunk_text):
        st_toks = set(content_tokens(sent))
        pos = chunk_text.find(sent, cursor)
        if pos < 0 or not st_toks:
            continue
        cursor = pos + len(sent)
        if any(c and len(st_toks & c) / min(len(st_toks), len(c)) >= 0.6 for c in claims):
            spans.append((pos, pos + len(sent)))
    out, last = [], 0
    for a, b in spans:
        out += [html.escape(chunk_text[last:a]), "<mark>", html.escape(chunk_text[a:b]), "</mark>"]
        last = b
    out.append(html.escape(chunk_text[last:]))
    return "".join(out)


# --------------------------------------------------------------------------- sidebar
def sidebar() -> Tuple[str, str]:
    """Render the shared sidebar (workspace + role); return (workspace_id, role)."""
    client = get_client()
    with st.sidebar:
        st.markdown('<div class="atlas-brand">🧭 Atlas</div><div class="atlas-sub">Enterprise knowledge assistant</div>',
                    unsafe_allow_html=True)
        st.write("")
        try:
            spaces = client.get("/workspaces")
        except ApiError as exc:
            st.error(str(exc))
            st.stop()
        if not spaces:
            st.error("No workspaces found. Add a YAML file under `workspaces/`.")
            st.stop()
        ids = [s["id"] for s in spaces]
        names = {s["id"]: s["name"] for s in spaces}
        prev = st.session_state.get("workspace", ids[0])
        ws = st.selectbox("Workspace", ids, index=ids.index(prev) if prev in ids else 0,
                          format_func=lambda i: names[i], key="workspace")
        info = next(s for s in spaces if s["id"] == ws)
        roles = info["roles"]
        prev_role = st.session_state.get("role", info["default_role"])
        role = st.selectbox("Acting as role", roles, index=roles.index(prev_role) if prev_role in roles else 0,
                            key="role", help="Role-based access: each role may only retrieve documents at its access levels.")
        st.caption(f"{info['documents']} documents · {info['chunks']} chunks · model `{info['model']}`")
        st.divider()
        st.caption(f"🔌 {client.label}")
    return ws, role


def current_workspace() -> Tuple[str, str]:
    """For view scripts: the sidebar's selection (falls back to the first workspace when run standalone)."""
    if "workspace" in st.session_state:
        return st.session_state["workspace"], st.session_state.get("role", "employee")
    spaces = get_client().get("/workspaces")
    return spaces[0]["id"], spaces[0]["default_role"]
