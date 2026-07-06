"""Application-wide constants and configuration for MemeFinder AI.

Centralizing these values makes it trivial to swap mock behaviour for a real
OpenCLIP + FAISS backend later on.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
ASSETS_DIR: Path = ROOT_DIR / "assets"
STYLES_DIR: Path = ROOT_DIR / "styles"

# --- Branding --------------------------------------------------------------
APP_NAME: str = "MemeFinder AI"
APP_ICON: str = "😂"
APP_VERSION: str = "0.1"

# --- Upload constraints ----------------------------------------------------
SUPPORTED_FORMATS: tuple[str, ...] = ("png", "jpg", "jpeg", "webp")
MAX_FILE_SIZE_MB: int = 20
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024

# --- "System status" values shown in the sidebar ---------------------------
DATASET_SIZE: int = 4281
EMBEDDING_MODEL: str = "OpenCLIP ViT-B/32"
VECTOR_INDEX: str = "FAISS"
EMBEDDING_SIZE: int = 512

# --- Navigation ------------------------------------------------------------
PAGES: tuple[str, ...] = ("Home", "Search History", "Settings", "About")

# --- Loading screen status messages ---------------------------------------
LOADING_MESSAGES: tuple[str, ...] = (
    "Searching meme database...",
    "Computing image embeddings...",
    "Comparing visual features...",
    "Matching meme templates...",
    "Finding your meme twin...",
    "Searching internet culture...",
    "Consulting the meme gods...",
)
