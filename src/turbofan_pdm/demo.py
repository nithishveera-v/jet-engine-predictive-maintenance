"""Locate model bundles and raw data, falling back to the committed ``demo_artifacts/``.

Local runs use ``models/`` and ``data/raw/`` (both gitignored). A fresh clone, for example on
Streamlit Community Cloud, has neither, so the dashboard picks the small committed demo set.
Environment overrides: ``TURBOFAN_MODELS_DIR``, ``TURBOFAN_RAW_DIR``, ``TURBOFAN_DEMO_DIR`` (demo
folder) and ``TURBOFAN_FORCE_DEMO=1`` (use the demo set even when ``models/`` exists).
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = "models"
DEFAULT_RAW_DIR = "data/raw"


def demo_dir() -> Path:
    return Path(os.environ.get("TURBOFAN_DEMO_DIR", REPO_ROOT / "demo_artifacts"))


def force_demo() -> bool:
    return os.environ.get("TURBOFAN_FORCE_DEMO", "").strip().lower() in {"1", "true", "yes"}


def _has_models(path: Path) -> bool:
    return path.is_dir() and any(path.glob("FD*/best_model_cv.json"))


def _has_raw(path: Path) -> bool:
    return path.is_dir() and any(path.glob("test_FD*.txt*"))


def resolve_models_dir() -> Path:
    """Explicit env var, else ``models/`` when it holds bundles, else the demo bundles."""
    explicit = os.environ.get("TURBOFAN_MODELS_DIR")
    if explicit:
        return Path(explicit)
    local = Path(DEFAULT_MODELS_DIR)
    demo = demo_dir() / "models"
    if force_demo() and _has_models(demo):
        return demo
    if _has_models(local):
        return local
    return demo if _has_models(demo) else local


def resolve_raw_dir() -> Path:
    """Explicit env var, else ``data/raw`` when it holds test files, else the demo data."""
    explicit = os.environ.get("TURBOFAN_RAW_DIR")
    if explicit:
        return Path(explicit)
    local = Path(DEFAULT_RAW_DIR)
    demo = demo_dir() / "data"
    if force_demo() and _has_raw(demo):
        return demo
    if _has_raw(local):
        return local
    return demo if _has_raw(demo) else local


def is_demo(models_dir: str | Path) -> bool:
    """True when ``models_dir`` is the committed demo bundle folder."""
    try:
        return Path(models_dir).resolve() == (demo_dir() / "models").resolve()
    except OSError:
        return False
