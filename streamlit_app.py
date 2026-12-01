"""Streamlit Community Cloud entry point (main file path: ``streamlit_app.py``).

Puts ``src/`` on the import path (no package install needed) and runs the dashboard. Without
``models/`` and ``data/raw/`` the dashboard uses the committed ``demo_artifacts/``.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# Streamlit re-executes this script on every interaction, so run the app file each time
# (a plain import would only run it once).
runpy.run_path(str(ROOT / "src" / "turbofan_pdm" / "dashboard" / "app.py"), run_name="__main__")
