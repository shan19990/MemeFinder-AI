"""Semantic image embedder for MemeFinder AI.

Wraps an **OpenCLIP** model to turn images into 512-d embeddings that capture
high-level visual content — subject, pose, facial expression and overall style —
far better than raw pixels. If the AI stack can't be imported, callers fall back
to the lightweight colour/layout descriptor in ``utils.backend``.

The model is loaded lazily and cached as a process-wide singleton, so it is only
constructed once.
"""
from __future__ import annotations

import threading
from typing import Optional

import numpy as np
from PIL import Image

# OpenCLIP model configuration.
# The OpenAI-pretrained weights use QuickGELU activations, so we must use the
# matching "-quickgelu" model variant to avoid a degraded/incorrect model.
MODEL_NAME = "ViT-B-32-quickgelu"
PRETRAINED = "openai"
_EMBED_DIM = 512

# When True, images are cropped to head + shoulders (via OpenCV face detection)
# before embedding, so matching focuses on the face/expression/posture instead
# of the background scene.
FACE_FOCUS = True

_LOCK = threading.Lock()
_MODEL = None
_PREPROCESS = None
_CLIP_OK: Optional[bool] = None
_CASCADE = None


def clip_available() -> bool:
    """Return ``True`` if the OpenCLIP + torch stack can be imported."""
    global _CLIP_OK
    if _CLIP_OK is None:
        try:
            import open_clip  # noqa: F401
            import torch  # noqa: F401

            _CLIP_OK = True
        except Exception:  # noqa: BLE001 - any import problem -> use fallback
            _CLIP_OK = False
    return _CLIP_OK


def display_name() -> str:
    """Human-readable name of the active embedding method."""
    return "OpenCLIP ViT-B/32" if clip_available() else "Colour/layout (lite)"


def cache_tag() -> str:
    """Cache identifier — changes whenever the embedding method/model changes."""
    if clip_available():
        focus = "face" if FACE_FOCUS else "full"
        return f"clip-{MODEL_NAME}-{PRETRAINED}-{focus}"
    return "lite"


def embed_dim() -> int:
    """Dimensionality of the CLIP embedding."""
    return _EMBED_DIM


def _get_cascade():
    """Lazily load the OpenCV frontal-face Haar cascade (or ``None``)."""
    global _CASCADE
    if _CASCADE is None:
        try:
            import cv2

            _CASCADE = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
        except Exception:  # noqa: BLE001 - OpenCV missing/broken -> no cropping
            _CASCADE = False
    return _CASCADE or None


def _face_centered_crop(image: Image.Image) -> Image.Image:
    """Crop to head + shoulders around the largest detected face.

    Falls back to the full image when no face is found or OpenCV is unavailable,
    so non-face memes (text, objects, animals) are embedded unchanged.
    """
    rgb = image.convert("RGB")
    if not FACE_FOCUS:
        return rgb
    cascade = _get_cascade()
    if cascade is None:
        return rgb
    try:
        import cv2

        arr = np.asarray(rgb)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        faces = cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(28, 28)
        )
    except Exception:  # noqa: BLE001 - detection failed -> use full image
        return rgb

    if len(faces) == 0:
        return rgb

    x, y, w, h = max(faces, key=lambda f: int(f[2]) * int(f[3]))
    cx, cy = x + w / 2, y + h / 2
    # Generous box: include hair above and shoulders/torso below the face.
    crop_w = w * 2.6
    crop_h = h * 3.4
    left = max(0, int(cx - crop_w / 2))
    right = min(rgb.width, int(cx + crop_w / 2))
    top = max(0, int(cy - crop_h * 0.45))
    bottom = min(rgb.height, int(cy + crop_h * 0.55))
    if right - left < 10 or bottom - top < 10:
        return rgb
    return rgb.crop((left, top, right, bottom))


def _ensure_model() -> None:
    """Load the OpenCLIP model + preprocessing transform once (thread-safe)."""
    global _MODEL, _PREPROCESS
    if _MODEL is not None:
        return
    with _LOCK:
        if _MODEL is not None:
            return
        import open_clip
        import torch

        model, _, preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained=PRETRAINED
        )
        model.eval()
        torch.set_grad_enabled(False)
        _MODEL = model
        _PREPROCESS = preprocess


def embed_images(images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
    """Embed PIL images into L2-normalised CLIP vectors.

    Args:
        images: Images to embed.
        batch_size: How many images to run through the model at once.

    Returns:
        A ``(len(images), 512)`` float32 array of unit-norm embeddings.
    """
    if not images:
        return np.empty((0, _EMBED_DIM), dtype=np.float32)

    _ensure_model()
    import torch

    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            tensors = torch.stack(
                [_PREPROCESS(_face_centered_crop(im)) for im in batch]
            )
            feats = _MODEL.encode_image(tensors)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            outputs.append(feats.cpu().numpy().astype(np.float32))
    return np.vstack(outputs)


def embed_image(image: Image.Image) -> np.ndarray:
    """Embed a single image into an L2-normalised CLIP vector."""
    return embed_images([image])[0]
