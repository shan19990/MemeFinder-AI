"""Best-match comparison card: uploaded image VS the closest meme."""
from __future__ import annotations

import streamlit as st
from PIL import Image

from utils.backend import MemeMatch
from utils.helpers import image_to_base64, load_meme_image


def render_comparison(uploaded_image: Image.Image, best: MemeMatch) -> None:
    """Render the highlighted "Best Match" card comparing upload vs meme.

    The entire card is emitted as a single HTML block so the gradient wrapper
    genuinely contains its children (Streamlit widgets can't be nested inside a
    raw ``<div>`` opened via ``st.markdown``).
    """
    meme_image = load_meme_image(best.image, best.name)
    uploaded_uri = image_to_base64(uploaded_image, fmt="JPEG", max_side=420)
    meme_uri = image_to_base64(meme_image, fmt="JPEG", max_side=420)

    st.markdown(
        '<div style="display:flex;justify-content:center;margin-bottom:0.8rem;">'
        '<span class="mf-badge">🏆 Best Match</span></div>',
        unsafe_allow_html=True,
    )

    card_html = (
        '<div class="mf-best mf-fade">'
        '<div class="mf-compare-row">'
        '<div class="mf-compare-col">'
        f'<img class="mf-result-img" src="{uploaded_uri}"/>'
        '<div class="mf-compare-caption">Your Image</div>'
        "</div>"
        '<div class="mf-vs">VS</div>'
        '<div class="mf-compare-col">'
        f'<img class="mf-result-img" src="{meme_uri}"/>'
        f'<div class="mf-compare-caption">{best.name}</div>'
        "</div>"
        "</div>"
        '<div style="margin-top:1.4rem;">'
        f'<div class="mf-best-score">{int(best.score)}%</div>'
        f'<div class="mf-best-label">{_match_label(best.score)}</div>'
        "</div>"
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


def _match_label(score: float) -> str:
    """Return a qualitative label for the headline similarity score."""
    if score >= 90:
        return "Excellent Match"
    if score >= 80:
        return "Great Match"
    if score >= 70:
        return "Good Match"
    return "Possible Match"
