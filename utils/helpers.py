"""Generic helper functions: image metadata, formatting and placeholders.

These utilities are intentionally backend-agnostic so the UI keeps working
even before the real model is wired in.
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from utils.config import ASSETS_DIR


@dataclass
class ImageMeta:
    """Lightweight container describing an uploaded image."""

    filename: str
    width: int
    height: int
    size_bytes: int
    image_format: str

    @property
    def resolution(self) -> str:
        return f"{self.width} × {self.height}"

    @property
    def size_human(self) -> str:
        return human_readable_size(self.size_bytes)


def human_readable_size(num_bytes: int) -> str:
    """Convert a byte count into a friendly string (e.g. '1.4 MB')."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} {unit}"
        size /= 1024.0
    return f"{size:.1f} GB"


def build_image_meta(uploaded_file, image: Image.Image) -> ImageMeta:
    """Assemble an :class:`ImageMeta` from a Streamlit upload + PIL image."""
    name = getattr(uploaded_file, "name", "capture.png")
    size = getattr(uploaded_file, "size", None)
    if size is None:
        buffer = io.BytesIO()
        image.save(buffer, format=image.format or "PNG")
        size = buffer.tell()
    return ImageMeta(
        filename=name,
        width=image.width,
        height=image.height,
        size_bytes=size,
        image_format=(image.format or Path(name).suffix.lstrip(".").upper() or "PNG"),
    )


def image_to_base64(
    image: Image.Image, fmt: str = "PNG", max_side: Optional[int] = None
) -> str:
    """Return a base64 data URI for embedding an image directly in HTML.

    Args:
        image: The image to encode.
        fmt: Output format (``PNG`` or ``JPEG``).
        max_side: If set, the image is downscaled so its longest side is at most
            this many pixels — keeps embedded data URIs small for large memes.
    """
    img = image.convert("RGB")
    if max_side and (img.width > max_side or img.height > max_side):
        img = img.copy()
        img.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    img.save(buffer, format=fmt)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/{fmt.lower()};base64,{encoded}"


def _placeholder_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Best-effort load of a truetype font, falling back to the PIL default."""
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def generate_placeholder(name: str, size: tuple[int, int] = (512, 512)) -> Image.Image:
    """Create a purple/blue gradient placeholder card labelled with ``name``.

    Used both to pre-render assets and as a runtime fallback when a meme image
    file is missing.
    """
    width, height = size
    base = Image.new("RGB", size, "#1e1b3a")
    top = (124, 58, 237)      # violet
    bottom = (37, 99, 235)    # blue
    for y in range(height):
        ratio = y / max(height - 1, 1)
        r = int(top[0] + (bottom[0] - top[0]) * ratio)
        g = int(top[1] + (bottom[1] - top[1]) * ratio)
        b = int(top[2] + (bottom[2] - top[2]) * ratio)
        for_draw = ImageDraw.Draw(base)
        for_draw.line([(0, y), (width, y)], fill=(r, g, b))

    draw = ImageDraw.Draw(base)
    emoji_font = _placeholder_font(int(height * 0.22))
    label_font = _placeholder_font(int(height * 0.08))

    _centered_text(draw, "😂", (width / 2, height * 0.38), emoji_font)
    _centered_text(draw, name, (width / 2, height * 0.68), label_font, wrap=width * 0.85)
    return base


def _centered_text(draw, text, center, font, wrap: Optional[float] = None) -> None:
    """Draw ``text`` centred at ``center`` with optional simple word wrapping."""
    lines = [text]
    if wrap:
        lines = _wrap_text(draw, text, font, wrap)
    _, _, _, line_h = draw.textbbox((0, 0), "Ag", font=font)
    total_h = line_h * len(lines)
    cx, cy = center
    y = cy - total_h / 2
    for line in lines:
        x0, y0, x1, y1 = draw.textbbox((0, 0), line, font=font)
        w = x1 - x0
        draw.text((cx - w / 2, y), line, font=font, fill="#f8fafc")
        y += line_h


def _wrap_text(draw, text, font, max_width: float) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        x0, _, x1, _ = draw.textbbox((0, 0), trial, font=font)
        if (x1 - x0) <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def load_meme_image(image_path: str, name: str) -> Image.Image:
    """Load a meme image from disk, generating a placeholder if it's missing."""
    path = Path(image_path)
    if not path.is_absolute():
        path = ASSETS_DIR.parent / image_path
    if path.exists():
        try:
            return Image.open(path).convert("RGB")
        except OSError:
            pass
    return generate_placeholder(name)


def confidence_label(score: float) -> str:
    """Map a similarity score to a human-friendly confidence bucket."""
    if score >= 90:
        return "Excellent"
    if score >= 88:
        return "Very High"
    if score >= 80:
        return "High"
    if score >= 70:
        return "Moderate"
    return "Low"
