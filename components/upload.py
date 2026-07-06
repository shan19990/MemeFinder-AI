"""Upload component: empty state, file/camera upload, preview and info card."""
from __future__ import annotations

import io
from typing import Optional

import streamlit as st
from PIL import Image, UnidentifiedImageError

from utils.config import MAX_FILE_SIZE_BYTES, MAX_FILE_SIZE_MB, SUPPORTED_FORMATS
from utils.helpers import ImageMeta, build_image_meta


def render_empty_state() -> None:
    """Show the pre-upload empty state with a large emoji and guidance."""
    formats = ", ".join(fmt.upper() for fmt in SUPPORTED_FORMATS)
    st.markdown(
        f"""
        <div class="mf-empty mf-fade">
            <div class="mf-empty-emoji">📸</div>
            <div class="mf-empty-title">Upload a selfie to begin.</div>
            <div class="mf-empty-sub">Supported formats: {formats}.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_uploader() -> Optional[tuple[Image.Image, ImageMeta]]:
    """Render the upload card (file + camera) and return (image, meta) or None.

    Validation errors (unsupported type, oversized file, unreadable image) are
    surfaced as clean warning cards and result in ``None`` being returned.
    """
    st.markdown("### Upload your image")
    st.caption(
        f"Drag & drop, browse, or use your camera • "
        f"{', '.join(f.upper() for f in SUPPORTED_FORMATS)} • Max {MAX_FILE_SIZE_MB} MB"
    )

    tab_upload, tab_camera = st.tabs(["📁  Upload File", "📷  Camera Capture"])

    uploaded_file = None
    camera_file = None

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Drag & Drop or Browse Files",
            type=list(SUPPORTED_FORMATS),
            accept_multiple_files=False,
            label_visibility="collapsed",
            key="file_uploader",
        )

    with tab_camera:
        camera_file = st.camera_input(
            "Take a photo", label_visibility="collapsed", key="camera_input"
        )

    source = uploaded_file or camera_file
    if source is None:
        return None

    return _process_source(source)


def _process_source(source) -> Optional[tuple[Image.Image, ImageMeta]]:
    """Validate + decode an uploaded/captured file into (image, meta)."""
    # --- Size guard ---
    size = getattr(source, "size", None)
    if size is not None and size > MAX_FILE_SIZE_BYTES:
        render_error(
            "File too large",
            f"Your file is {size / (1024 * 1024):.1f} MB. "
            f"The maximum allowed size is {MAX_FILE_SIZE_MB} MB.",
        )
        return None

    # --- Decode guard ---
    try:
        raw = source.getvalue()
        image = Image.open(io.BytesIO(raw))
        image.load()
        image = image.convert("RGB")
        image.format = image.format  # preserve if available
    except UnidentifiedImageError:
        render_error(
            "Unsupported file",
            "We couldn't read that image. Please upload a valid "
            f"{', '.join(f.upper() for f in SUPPORTED_FORMATS)} file.",
        )
        return None
    except Exception:  # noqa: BLE001 - defensive UI fallback
        render_error(
            "Something went wrong",
            "We couldn't process that image. Please try a different file.",
        )
        return None

    meta = build_image_meta(source, image)
    return image, meta


def render_preview(image: Image.Image, meta: ImageMeta) -> None:
    """Show a large preview of the uploaded image alongside its metadata card."""
    preview_col, info_col = st.columns([1.3, 1], gap="large")

    with preview_col:
        st.image(image, use_container_width=True, caption="Your uploaded image")

    with info_col:
        st.markdown("#### Image details")
        st.markdown(
            f"""
            <div class="mf-info-grid">
                <div class="mf-info-item">
                    <div class="mf-info-label">Filename</div>
                    <div class="mf-info-value">{meta.filename}</div>
                </div>
                <div class="mf-info-item">
                    <div class="mf-info-label">Resolution</div>
                    <div class="mf-info-value">{meta.resolution}</div>
                </div>
                <div class="mf-info-item">
                    <div class="mf-info-label">File Size</div>
                    <div class="mf-info-value">{meta.size_human}</div>
                </div>
                <div class="mf-info-item">
                    <div class="mf-info-label">Image Format</div>
                    <div class="mf-info-value">{meta.image_format}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_error(title: str, message: str) -> None:
    """Display a clean warning card for an error state."""
    st.markdown(
        f"""
        <div class="mf-card mf-fade" style="border-left:4px solid #f59e0b;">
            <div style="font-weight:800;font-size:1.05rem;color:#fbbf24;">⚠️ {title}</div>
            <div style="color:var(--mf-text-muted);margin-top:0.3rem;">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
