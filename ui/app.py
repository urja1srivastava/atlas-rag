"""Atlas - Streamlit front end.   Run:  streamlit run ui/app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

st.set_page_config(page_title="Atlas · Knowledge Assistant", page_icon="🧭", layout="wide")

from common import inject_css, sidebar  # noqa: E402

inject_css()
sidebar()

pages = [
    st.Page("views/chat.py", title="Chat", default=True),
    st.Page("views/knowledge_base.py", title="Knowledge Base"),
    st.Page("views/evaluation.py", title="Evaluation"),
    st.Page("views/observability.py", title="Observability"),
    st.Page("views/settings.py", title="Settings"),
]
st.navigation(pages).run()
