"""FastAPI serving layer for RUL prediction.

``app`` and ``create_app`` are imported lazily so that ``turbofan_pdm.api.service`` (used by the
dashboard) loads without FastAPI installed.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from turbofan_pdm.api.app import app, create_app

__all__ = ["app", "create_app"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        module = importlib.import_module("turbofan_pdm.api.app")
        # Mirror the old eager import: the package attributes are the FastAPI objects
        # (``app`` shadows the submodule of the same name).
        globals().update(app=module.app, create_app=module.create_app)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
