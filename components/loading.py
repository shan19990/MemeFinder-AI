"""Loading / processing screen with a progress bar and rotating status text."""
from __future__ import annotations

import time

import streamlit as st
from PIL import Image

from utils import embedder
from utils.backend import SearchResult, find_similar_memes
from utils.config import LOADING_MESSAGES


def run_search_animation(
    image: Image.Image,
    top_k: int = 5,
    min_score: int = 0,
    face_focus: bool = True,
    duration: float = 3.0,
) -> SearchResult:
    """Play the processing animation, then return the search results.

    The animation rotates through :data:`LOADING_MESSAGES` while advancing a
    progress bar to 100%. The real embedding + similarity search runs afterwards.

    Args:
        image: The uploaded image to search with.
        top_k: How many matches to return.
        min_score: Drop matches below this similarity percentage.
        face_focus: Whether to crop to the face before embedding.
        duration: Roughly how long the animation should last, in seconds.

    Returns:
        The :class:`SearchResult` produced by :func:`find_similar_memes`.
    """
    st.markdown(
        '<div class="mf-loading-sub">🔎 Analysing your image…</div>',
        unsafe_allow_html=True,
    )

    status_slot = st.empty()
    progress = st.progress(0)

    steps = 100
    step_delay = max(duration / steps, 0.005)
    messages = LOADING_MESSAGES
    message_every = max(steps // len(messages), 1)

    for i in range(steps + 1):
        if i % message_every == 0:
            msg = messages[min(i // message_every, len(messages) - 1)]
            status_slot.markdown(
                f'<div class="mf-loading-status">{msg}</div>',
                unsafe_allow_html=True,
            )
        progress.progress(i)
        time.sleep(step_delay)

    status_slot.markdown(
        '<div class="mf-loading-status">✅ Matches found!</div>',
        unsafe_allow_html=True,
    )

    # The real embedding/search runs here. On the very first search (or after the
    # meme set / face-focus setting changes) this also builds the index, which
    # can take a while, so we surface a spinner while it works.
    embedder.FACE_FOCUS = face_focus
    with st.spinner("Comparing with the meme database…"):
        return find_similar_memes(image, top_k=top_k, min_score=min_score)
