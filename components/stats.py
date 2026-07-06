"""Statistics row rendered with ``st.metric``."""
from __future__ import annotations

import streamlit as st

from utils.backend import SearchResult


def render_stats(result: SearchResult) -> None:
    """Display headline search statistics as a row of metrics."""
    best = result.best_match
    best_score = f"{int(best.score)}%" if best else "—"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Best Match", best_score)
    col2.metric("Search Time", f"{result.search_time:.2f} sec")
    col3.metric("Database", f"{result.dataset_size:,}")
    col4.metric("Embedding Size", str(result.embedding_size))
