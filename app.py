"""MemeFinder AI — Streamlit entry point.

Find the internet meme you look most like, powered by real OpenCLIP image
embeddings (see ``utils/backend.py`` and ``utils/embedder.py``).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import streamlit as st

from components import about, comparison, loading, results, sidebar, stats, upload
from utils.backend import SearchResult
from utils.config import APP_ICON, APP_NAME, STYLES_DIR
from utils.helpers import image_to_base64

# --------------------------------------------------------------------------- #
# Page configuration                                                          #
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="MemeFinder AI",
    page_icon="😂",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------- #
# Styling                                                                     #
# --------------------------------------------------------------------------- #
def load_css(path: Path) -> None:
    """Inject the custom stylesheet into the app."""
    try:
        css = path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except OSError:
        st.warning("Custom stylesheet could not be loaded; using default theme.")


# --------------------------------------------------------------------------- #
# Session state                                                               #
# --------------------------------------------------------------------------- #
def init_state() -> None:
    """Initialise session-state keys used across reruns."""
    defaults = {
        "uploaded_image": None,
        "image_meta": None,
        "searching": False,
        "search_result": None,
        "history": [],
        # --- User settings ---
        "setting_top_k": 5,
        "setting_min_score": 50,
        "setting_face_focus": True,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def reset_search() -> None:
    """Clear results/searching so the user can run a fresh search."""
    st.session_state.searching = False
    st.session_state.search_result = None


def record_history(result: SearchResult) -> None:
    """Save a completed search to the (session-scoped) history list."""
    image = st.session_state.uploaded_image
    meta = st.session_state.image_meta
    best = result.best_match
    entry = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "thumb": image_to_base64(image, fmt="JPEG", max_side=120) if image else "",
        "filename": meta.filename if meta else "image",
        "best_name": best.name if best else "—",
        "best_score": int(best.score) if best else 0,
        "count": len(result.matches),
    }
    history = st.session_state.history
    history.insert(0, entry)
    del history[12:]  # keep only the most recent 12


# --------------------------------------------------------------------------- #
# Pages                                                                        #
# --------------------------------------------------------------------------- #
def render_hero() -> None:
    """Render the top hero section on the Home page."""
    st.markdown(
        f"""
        <div class="mf-fade">
            <div class="mf-hero-title">{APP_ICON} {APP_NAME}</div>
            <div class="mf-subtitle">
                Find the meme you look like using AI-powered image similarity.
            </div>
            <div class="mf-description">
                Upload any selfie, reaction photo, or image. Our AI compares it against
                thousands of meme templates and finds the closest matches.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")


def render_results_page(result: SearchResult) -> None:
    """Render the full results experience after a successful search."""
    if not result.matches:
        upload.render_error(
            "No meme found",
            "No matches passed your similarity threshold. Try a clearer, "
            "front-facing photo — or lower the minimum threshold in Settings.",
        )
        st.button("🔄 New Search", on_click=reset_search)
        return

    st.markdown('<div class="mf-section-title">🎉 Your Matches</div>',
                unsafe_allow_html=True)

    # 1. Best match comparison
    if st.session_state.uploaded_image is not None and result.best_match:
        comparison.render_comparison(st.session_state.uploaded_image, result.best_match)

    st.write("")
    # 2. Headline statistics
    stats.render_stats(result)

    st.divider()
    # 3. Top match cards
    results.render_result_cards(result)

    st.divider()
    # 4. Ranking table
    results.render_ranking_table(result)

    st.write("")
    # 5. Similarity explanation
    results.render_explanation(result)

    st.write("")
    st.button("🔄 New Search", on_click=reset_search, type="secondary")


def render_home() -> None:
    """Render the Home page and drive the upload → search → results flow."""
    render_hero()

    # --- Results view ---
    if st.session_state.search_result is not None:
        render_results_page(st.session_state.search_result)
        return

    # --- Processing view ---
    if st.session_state.searching:
        image = st.session_state.uploaded_image
        if image is None:  # defensive: nothing to search
            upload.render_error("No image uploaded", "Please upload an image first.")
            reset_search()
            return
        try:
            result = loading.run_search_animation(
                image,
                top_k=st.session_state.setting_top_k,
                min_score=st.session_state.setting_min_score,
                face_focus=st.session_state.setting_face_focus,
            )
        except Exception:  # noqa: BLE001 - surface a clean backend error card
            upload.render_error(
                "Backend unavailable",
                "The meme-matching service is temporarily unavailable. "
                "Please try again in a moment.",
            )
            st.button("🔄 Try Again", on_click=reset_search)
            return
        st.session_state.search_result = result
        st.session_state.searching = False
        record_history(result)
        st.rerun()
        return

    # --- Upload view ---
    selection = upload.render_uploader()

    if selection is None:
        st.session_state.uploaded_image = None
        st.session_state.image_meta = None
        st.write("")
        upload.render_empty_state()
        return

    image, meta = selection
    st.session_state.uploaded_image = image
    st.session_state.image_meta = meta

    st.write("")
    upload.render_preview(image, meta)

    st.write("")
    # Full-width search button.
    if st.button("🔍 Find Similar Memes", type="primary", use_container_width=True):
        st.session_state.searching = True
        st.rerun()


def render_search_history() -> None:
    """Show past searches recorded during this session."""
    st.markdown('<div class="mf-section-title">🕑 Search History</div>',
                unsafe_allow_html=True)

    history = st.session_state.get("history", [])
    if not history:
        st.markdown(
            """
            <div class="mf-empty mf-fade">
                <div class="mf-empty-emoji">🗂️</div>
                <div class="mf-empty-title">No searches yet.</div>
                <div class="mf-empty-sub">
                    Your past meme matches will appear here once you run a search.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    top = st.columns([1, 1, 6])
    top[0].metric("Searches", len(history))
    if st.button("🗑 Clear history"):
        st.session_state.history = []
        st.rerun()

    st.write("")
    for entry in history:
        st.markdown(
            f"""
            <div class="mf-card mf-fade" style="display:flex;align-items:center;
                 gap:1rem;margin-bottom:0.8rem;padding:0.9rem 1.1rem;">
                <img src="{entry['thumb']}" style="width:64px;height:64px;
                     border-radius:12px;object-fit:cover;box-shadow:var(--mf-shadow);"/>
                <div style="flex:1;min-width:0;">
                    <div style="font-weight:800;font-size:1.02rem;">{entry['best_name']}</div>
                    <div style="color:var(--mf-text-muted);font-size:0.85rem;">
                        {entry['filename']} · {entry['count']} matches · {entry['time']}
                    </div>
                </div>
                <div class="mf-result-score" style="font-size:1.3rem;">{entry['best_score']}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_settings() -> None:
    """Functional settings that control the next search."""
    st.markdown('<div class="mf-section-title">⚙️ Settings</div>',
                unsafe_allow_html=True)
    with st.container(border=True):
        st.session_state.setting_top_k = st.slider(
            "Number of matches to return",
            min_value=1,
            max_value=10,
            value=st.session_state.setting_top_k,
            help="How many meme matches to show on the results page.",
        )
        st.session_state.setting_min_score = st.slider(
            "Minimum similarity threshold",
            min_value=50,
            max_value=95,
            step=5,
            value=st.session_state.setting_min_score,
            format="%d%%",
            help="Matches scoring below this are hidden. Raise it to only keep strong matches.",
        )
        st.session_state.setting_face_focus = st.toggle(
            "Enable face detection preprocessing",
            value=st.session_state.setting_face_focus,
            help="Crop to the face (head + shoulders) before matching. Changing this "
            "re-indexes the meme database on the next search (one-time, ~1 min).",
        )
        st.caption(
            "✅ These settings are live — they apply to your next search. "
            "Toggling face detection rebuilds the meme index once."
        )


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main() -> None:
    load_css(STYLES_DIR / "style.css")
    init_state()

    page = sidebar.render_sidebar()

    if page == "Home":
        render_home()
    elif page == "Search History":
        render_search_history()
    elif page == "Settings":
        render_settings()
    elif page == "About":
        about.render_about()


if __name__ == "__main__":
    main()
