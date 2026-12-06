"""ECOVIA AI - Streamlit entry point.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

import config
from ui.state import get_agent
from ui.theme import inject_css

st.set_page_config(
    page_title=config.APP_NAME,
    page_icon=str(config.BASE_DIR / "assets" / "logo" / "favicon.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()
st.logo(str(config.LOGO_PATH), size="large", icon_image=str(config.LOGO_MARK_PATH))

get_agent()  # warm the model once so the first analysis is instant

pages = [
    st.Page("pages/dashboard.py", title="Dashboard", icon=":material/space_dashboard:", default=True),
    st.Page("pages/analyzer.py", title="Waste Analyzer", icon=":material/document_scanner:"),
    st.Page("pages/history.py", title="History", icon=":material/history:"),
    st.Page("pages/analytics.py", title="Analytics", icon=":material/monitoring:"),
    st.Page("pages/about.py", title="About ECOVIA", icon=":material/info:"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.caption("Text-based waste classification agent. Guidance is general: follow your local "
               "collection rules.")

nav.run()
