"""About page content."""
from __future__ import annotations

import streamlit as st

from utils.backend import count_memes


def render_about() -> None:
    """Render the About page explaining the product and its future tech."""
    st.markdown('<div class="mf-section-title">ℹ️ About MemeFinder AI</div>',
                unsafe_allow_html=True)

    meme_count = count_memes()
    st.markdown(
        f"""
        <div class="mf-card mf-fade">
            <p style="font-size:1.05rem;line-height:1.7;color:var(--mf-text);">
                <strong>MemeFinder AI</strong> uses AI image embeddings to compare your
                uploaded image against thousands of popular memes. Upload a selfie,
                reaction photo, or any image and instantly discover which internet meme
                you most resemble — ranked by visual similarity.
            </p>
            <p style="color:var(--mf-text-muted);line-height:1.7;">
                Instead of matching raw pixels, the system encodes each image into a
                high-dimensional embedding that captures expression, pose, and overall
                visual style. Your embedding is then compared against a pre-indexed
                dataset of <strong>{meme_count:,}</strong> memes to surface the closest matches.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown("#### 🚀 Technologies")

    techs = [
        ("OpenCLIP", "Vision-language model that turns images into 512-d embeddings."),
        ("FAISS", "High-performance similarity search over the meme vector index."),
        ("Pillow", "Image loading, decoding and preprocessing."),
        ("OpenCV", "Face detection and computer-vision preprocessing."),
    ]
    cols = st.columns(2, gap="large")
    for idx, (title, desc) in enumerate(techs):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="mf-card mf-fade" style="margin-bottom:1rem;">
                    <div style="font-weight:800;font-size:1.1rem;">{title}</div>
                    <div style="color:var(--mf-text-muted);margin-top:0.3rem;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.info(
        "🧪 The similarity backend is currently mocked. The UI is fully wired to a "
        "`find_similar_memes()` function so a real OpenCLIP + FAISS engine can be "
        "dropped in with zero interface changes.",
        icon="🧪",
    )
