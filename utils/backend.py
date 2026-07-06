"""Backend for MemeFinder AI.

Scans the local ``assets/`` folder and ranks the user's own meme images against
an uploaded photo using **real OpenCLIP embeddings** (see ``utils.embedder``),
which capture subject, pose, facial expression and overall style. If the AI
stack is unavailable it transparently falls back to a lightweight colour/layout
descriptor so the app always works.

Pipeline:
    1. Embed every meme into a 512-d CLIP vector (or a lite descriptor).
    2. Embed the uploaded image the same way.
    3. Rank memes by cosine similarity (a matrix dot-product) and return top-k.

The meme index is cached both in memory and on disk, so it is only ever
computed once per meme set + method.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from utils import embedder
from utils.config import ASSETS_DIR, EMBEDDING_SIZE, ROOT_DIR, SUPPORTED_FORMATS
from utils.helpers import confidence_label

# Size of the square patch used as the lite (fallback) image "embedding".
_FEATURE_SIDE = 16

# On-disk cache so the meme index is only ever computed once.
_CACHE_FILE = ROOT_DIR / ".cache" / "meme_index.npz"


@dataclass
class MemeMatch:
    """A single meme similarity result."""

    name: str
    score: float
    image: str
    confidence: str = field(default="")

    def __post_init__(self) -> None:
        if not self.confidence:
            self.confidence = confidence_label(self.score)


@dataclass
class SearchResult:
    """Full response returned by :func:`find_similar_memes`."""

    matches: list[MemeMatch]
    search_time: float
    dataset_size: int
    embedding_size: int

    @property
    def best_match(self) -> Optional[MemeMatch]:
        return self.matches[0] if self.matches else None


# --- Meme discovery --------------------------------------------------------
def list_meme_files() -> list[Path]:
    """Return all supported image files sitting directly in ``assets/``."""
    if not ASSETS_DIR.exists():
        return []
    exts = {f".{ext}" for ext in SUPPORTED_FORMATS}
    return sorted(
        p for p in ASSETS_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts
    )


def count_memes() -> int:
    """Return how many meme images are available in ``assets/``."""
    return len(list_meme_files())


def _display_name(path: Path) -> str:
    """Derive a readable meme name from a filename.

    The dataset uses ``_`` in place of apostrophes (e.g. ``It_s the law``), so
    we restore those for nicer display.
    """
    return path.stem.replace("_", "'").strip()


# --- Feature extraction & index --------------------------------------------
def _feature_vector(image: Image.Image) -> np.ndarray:
    """Turn an image into a small, mean-subtracted, L2-normalised vector."""
    patch = image.convert("RGB").resize((_FEATURE_SIDE, _FEATURE_SIDE))
    arr = np.asarray(patch, dtype=np.float32).flatten()
    arr -= arr.mean()  # ignore overall brightness, focus on pattern/colour
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr /= norm
    return arr.astype(np.float32)


def _embed_query(image: Image.Image) -> np.ndarray:
    """Embed the uploaded image with the active method (CLIP or lite)."""
    if embedder.clip_available():
        return embedder.embed_image(image)
    return _feature_vector(image)


# Module-level cache: persists across Streamlit reruns within one server process.
_INDEX: dict = {"paths": [], "matrix": None, "mean": None, "sig": None}


def _signature(files: list[Path]) -> str:
    """A cheap fingerprint of the meme set (names + sizes) to detect changes."""
    hasher = hashlib.md5()
    for path in files:
        hasher.update(path.name.encode("utf-8", "ignore"))
        try:
            hasher.update(str(path.stat().st_size).encode())
        except OSError:
            pass
    return hasher.hexdigest()


def _load_disk_cache(signature: str) -> bool:
    """Populate ``_INDEX`` from the on-disk cache if it matches ``signature``."""
    if not _CACHE_FILE.exists():
        return False
    try:
        data = np.load(_CACHE_FILE, allow_pickle=True)
        if str(data["sig"]) != signature:
            return False
        names = [str(n) for n in data["names"]]
        _INDEX["paths"] = [ASSETS_DIR / n for n in names]
        _INDEX["matrix"] = data["matrix"]
        mean = data["mean"] if "mean" in data.files else None
        if mean is not None and getattr(mean, "size", 0) == 0:
            mean = None
        _INDEX["mean"] = mean
        _INDEX["sig"] = signature
        return True
    except Exception:  # noqa: BLE001 - corrupt cache -> rebuild
        return False


def _save_disk_cache(
    signature: str, names: list[str], matrix: np.ndarray, mean: Optional[np.ndarray]
) -> None:
    """Persist the feature matrix so future runs skip re-indexing."""
    try:
        _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            _CACHE_FILE,
            sig=signature,
            names=np.array(names, dtype=object),
            matrix=matrix,
            mean=mean if mean is not None else np.zeros(0, dtype=np.float32),
        )
    except Exception:  # noqa: BLE001 - caching is best-effort
        pass


def _center(matrix: Optional[np.ndarray]) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Mean-centre + renormalise embeddings to reduce nearest-neighbour hubness.

    Subtracting the dataset mean stops a few "generic" memes from being close to
    *every* query, which spreads matches out and makes them more discriminative.
    """
    if matrix is None or len(matrix) == 0:
        return matrix, None
    mean = matrix.mean(axis=0)
    centered = matrix - mean
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    centered = centered / norms
    return centered.astype(np.float32), mean.astype(np.float32)


def _build_index() -> None:
    """Build (or reuse) the embedding matrix for every meme in ``assets/``.

    The cache key includes the active method so switching between the CLIP and
    lite embedders transparently rebuilds the index.
    """
    files = list_meme_files()
    method = _current_method()
    signature = f"{_signature(files)}:{embedder.cache_tag()}"

    # 1. In-memory cache (same server process).
    if _INDEX["matrix"] is not None and _INDEX["sig"] == signature:
        return
    # 2. On-disk cache (survives restarts).
    if _load_disk_cache(signature):
        return

    # 3. Build fresh.
    if method == "clip":
        raw, paths = _build_clip_matrix(files)
    else:
        raw, paths = _build_lite_matrix(files)

    matrix, mean = _center(raw)
    _INDEX["paths"] = paths
    _INDEX["matrix"] = matrix
    _INDEX["mean"] = mean
    _INDEX["sig"] = signature
    if matrix is not None:
        _save_disk_cache(signature, [p.name for p in paths], matrix, mean)


def _current_method() -> str:
    """Which embedding method is active: ``"clip"`` or ``"lite"``."""
    return "clip" if embedder.clip_available() else "lite"


def _build_lite_matrix(files: list[Path]) -> tuple[Optional[np.ndarray], list[Path]]:
    """Cheap colour/layout descriptors (no ML). ``draft`` speeds up decoding."""
    vectors: list[np.ndarray] = []
    paths: list[Path] = []
    for path in files:
        try:
            with Image.open(path) as img:
                img.draft("RGB", (_FEATURE_SIDE * 2, _FEATURE_SIDE * 2))
                vectors.append(_feature_vector(img))
                paths.append(path)
        except Exception:  # noqa: BLE001 - skip unreadable/corrupt images
            continue
    return (np.vstack(vectors) if vectors else None), paths


def _build_clip_matrix(
    files: list[Path], batch_size: int = 16
) -> tuple[Optional[np.ndarray], list[Path]]:
    """Real OpenCLIP embeddings, computed in memory-friendly batches."""
    vectors: list[np.ndarray] = []
    paths: list[Path] = []
    batch_imgs: list[Image.Image] = []
    batch_paths: list[Path] = []

    def _flush() -> None:
        if batch_imgs:
            vectors.append(embedder.embed_images(batch_imgs))
            paths.extend(batch_paths)
            batch_imgs.clear()
            batch_paths.clear()

    for path in files:
        try:
            img = Image.open(path)
            img.draft("RGB", (256, 256))  # CLIP resizes to 224 anyway
            img = img.convert("RGB")
        except Exception:  # noqa: BLE001 - skip unreadable/corrupt images
            continue
        batch_imgs.append(img)
        batch_paths.append(path)
        if len(batch_imgs) >= batch_size:
            _flush()
    _flush()
    return (np.vstack(vectors) if vectors else None), paths


def _similarity_to_percent(similarity: float, method: str) -> int:
    """Map a cosine similarity to a friendly percentage.

    CLIP similarities are mean-centred (hubness correction), so genuine matches
    typically land around 0.4-0.9. This curve maps that range to a pleasing
    75-99% spread; the lite fallback keeps a simpler linear map.
    """
    if method == "clip":
        pct = 62 + similarity * 42  # 0.30->75, 0.55->85, 0.80->96, 0.90+->99
    else:
        pct = 50 + similarity * 50
    return int(round(min(99.0, max(50.0, pct))))


def find_similar_memes(
    uploaded_image: Image.Image,
    top_k: int = 5,
    min_score: int = 0,
    simulate_latency: bool = False,
) -> SearchResult:
    """Return the memes from ``assets/`` most visually similar to the upload.

    Args:
        uploaded_image: The user's uploaded PIL image.
        top_k: How many matches to return.
        min_score: Drop matches scoring below this percentage (0 keeps all).
        simulate_latency: Unused; kept for interface compatibility.

    Returns:
        A :class:`SearchResult` with ranked :class:`MemeMatch` entries. If no
        meme images are found, ``matches`` is empty (surfaced as "No meme found").
    """
    start = time.perf_counter()

    _build_index()
    matrix = _INDEX["matrix"]
    paths: list[Path] = _INDEX["paths"]

    if matrix is None or not paths:
        return SearchResult(
            matches=[],
            search_time=round(time.perf_counter() - start, 2),
            dataset_size=0,
            embedding_size=EMBEDDING_SIZE,
        )

    query = _embed_query(uploaded_image)
    mean = _INDEX.get("mean")
    if mean is not None:
        query = query - mean
        qnorm = float(np.linalg.norm(query))
        if qnorm > 0:
            query = query / qnorm
    similarities = matrix @ query  # cosine similarity (vectors are normalised)
    method = _current_method()

    k = min(top_k, len(paths))
    top_indices = np.argsort(-similarities)[:k]

    matches = [
        MemeMatch(
            name=_display_name(paths[idx]),
            score=_similarity_to_percent(float(similarities[idx]), method),
            image=str(paths[idx]),
        )
        for idx in top_indices
    ]
    if min_score > 0:
        matches = [m for m in matches if m.score >= min_score]

    return SearchResult(
        matches=matches,
        search_time=round(time.perf_counter() - start, 2),
        dataset_size=len(paths),
        embedding_size=int(matrix.shape[1]),
    )
