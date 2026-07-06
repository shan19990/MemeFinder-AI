"""Sidebar component: branding, navigation and system status."""
from __future__ import annotations

import streamlit as st

from utils import embedder
from utils.backend import count_memes
from utils.config import (
    APP_ICON,
    APP_NAME,
    APP_VERSION,
    PAGES,
    VECTOR_INDEX,
)


def render_sidebar() -> str:
    """Render the sidebar and return the currently selected navigation page."""
    with st.sidebar:
        st.markdown(
            f'<div class="mf-brand">{APP_ICON} {APP_NAME}</div>'
            '<div class="mf-brand-tag">AI-powered meme similarity</div>',
            unsafe_allow_html=True,
        )

        # --- Navigation ---
        selected = st.radio(
            "Navigation",
            options=PAGES,
            index=0,
            label_visibility="collapsed",
            key="nav_page",
        )

        st.divider()

        # --- System status ---
        st.markdown("#### System Status")
        clip_on = embedder.clip_available()
        pill_text = "✅ AI Model Ready" if clip_on else "⚡ Lite Mode"
        st.markdown(
            f'<span class="mf-status-pill">{pill_text}</span>',
            unsafe_allow_html=True,
        )
        _status_block("Dataset", f"{count_memes():,} Memes")
        _status_block("Embedding Model", embedder.display_name())
        _status_block("Vector Index", VECTOR_INDEX)

        st.markdown(
            f'<div class="mf-sidebar-footer">Version {APP_VERSION}</div>',
            unsafe_allow_html=True,
        )

    return selected


def _status_block(label: str, value: str) -> None:
    """Render a small labelled status block in the sidebar."""
    st.markdown(
        f'<div class="mf-status-block">'
        f'  <div class="mf-status-label">{label}</div>'
        f'  <div class="mf-status-value">{value}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
