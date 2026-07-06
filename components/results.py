"""Results view: match cards grid, ranking table and similarity explanation."""
from __future__ import annotations

import streamlit as st

from utils.backend import MemeMatch, SearchResult
from utils.helpers import image_to_base64, load_meme_image


def render_result_cards(result: SearchResult) -> None:
    """Render the top matches as a two-column grid of image cards."""
    st.markdown('<div class="mf-section-title">Top Matches</div>', unsafe_allow_html=True)

    columns = st.columns(2, gap="large")
    for idx, match in enumerate(result.matches):
        with columns[idx % 2]:
            _render_card(match, rank=idx + 1)


def _render_card(match: MemeMatch, rank: int) -> None:
    """Render a single meme result card with score bar and action buttons."""
    meme_image = load_meme_image(match.image, match.name)
    data_uri = image_to_base64(meme_image, fmt="JPEG", max_side=400)

    st.markdown(
        f"""
        <div class="mf-result-card mf-fade">
            <img class="mf-result-img" src="{data_uri}" alt="{match.name}"/>
            <div class="mf-result-header">
                <span class="mf-result-name">#{rank} · {match.name}</span>
                <span class="mf-result-score">{int(match.score)}%</span>
            </div>
            <div class="mf-bar">
                <div class="mf-bar-fill" style="width:{match.score}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Action buttons (placeholders for now).
    b1, b2, b3 = st.columns(3)
    b1.button("👁 View", key=f"view_{rank}", use_container_width=True)
    b2.button("⬇ Download", key=f"download_{rank}", use_container_width=True)
    b3.button("📋 Copy Name", key=f"copy_{rank}", use_container_width=True)
    st.write("")


def render_ranking_table(result: SearchResult) -> None:
    """Render the ranked results as a styled HTML table.

    The HTML is emitted as a single line with no leading indentation: Streamlit's
    markdown renderer treats indented multi-line HTML as a code block, so keeping
    it compact is essential for the table to render correctly.
    """
    st.markdown('<div class="mf-section-title">Ranking</div>', unsafe_allow_html=True)

    rows = ""
    for idx, match in enumerate(result.matches, start=1):
        chip_class = _chip_class(match.confidence)
        rows += (
            "<tr>"
            f'<td><span class="mf-rank-badge">{idx}</span></td>'
            f"<td><strong>{match.name}</strong></td>"
            f'<td><span class="mf-mini-bar"><span style="width:{match.score}%;">'
            f"</span></span><strong>{int(match.score)}%</strong></td>"
            f'<td><span class="mf-chip {chip_class}">{match.confidence}</span></td>'
            "</tr>"
        )

    table_html = (
        '<table class="mf-table mf-fade">'
        '<thead><tr>'
        '<th style="width:70px;">Rank</th>'
        "<th>Meme</th>"
        '<th style="width:200px;">Similarity</th>'
        '<th style="width:150px;">Confidence</th>'
        "</tr></thead>"
        f"<tbody>{rows}</tbody>"
        "</table>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render_explanation(result: SearchResult) -> None:
    """Render the 'Why this match?' explanation card (placeholder copy)."""
    best = result.best_match
    name = best.name if best else "this meme"
    st.markdown(
        f"""
        <div class="mf-explain mf-fade">
            <div class="mf-explain-title">🤔 Why this match?</div>
            <div class="mf-explain-body">
                The AI detected similar facial expression, head position, and overall
                visual features between your uploaded image and <strong>{name}</strong>.
                Matching is based on high-dimensional image embeddings rather than exact
                pixels, so lighting and background differences are largely ignored.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _chip_class(confidence: str) -> str:
    """Return the CSS modifier class for a confidence chip."""
    lowered = confidence.lower()
    if "excellent" in lowered:
        return "excellent"
    if "high" in lowered:
        return "high"
    return ""
