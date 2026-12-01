"""Light and dark palettes, and the CSS / Plotly styling built from them."""

from __future__ import annotations

import tomllib
from dataclasses import fields
from pathlib import Path

import plotly.graph_objects as go
import pytest

from turbofan_pdm.dashboard import theme

ROOT = Path(__file__).resolve().parents[1]


def _luminance(hex_color: str) -> float:
    def channel(c: int) -> float:
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def _contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_palette_lookup_falls_back_to_dark() -> None:
    assert theme.palette_for("light") is theme.LIGHT
    assert theme.palette_for("dark") is theme.DARK
    assert theme.palette_for(None) is theme.DARK
    assert theme.palette_for("sepia") is theme.DARK
    assert theme.active_palette() is theme.DARK  # no Streamlit run here


def test_dark_palette_keeps_the_approved_values() -> None:
    d = theme.DARK
    assert (d.bg, d.subtle, d.text, d.accent, d.border, d.muted) == (
        "#0E1117",
        "#1A1F2B",
        "#FAFAFA",
        "#4DA3FF",
        "#262B36",
        "#9CA3AF",
    )
    assert (theme.LIGHT.bg, theme.LIGHT.border, theme.LIGHT.muted) == (
        "#FFFFFF",
        "#E5E7EB",
        "#6B7280",
    )


@pytest.mark.parametrize("pal", [theme.LIGHT, theme.DARK], ids=["light", "dark"])
def test_text_and_status_colours_are_readable(pal: theme.Palette) -> None:
    assert _contrast(pal.text, pal.bg) >= 12
    assert _contrast(pal.muted, pal.bg) >= 4.5
    assert _contrast(pal.accent, pal.bg) >= 3
    for colour in pal.status.values():  # status words in the fleet table
        assert _contrast(colour, pal.bg) >= 4.5
    for colour in [*pal.status_fill.values(), pal.neutral_fill]:  # filled chart marks
        assert _contrast(colour, pal.bg) >= 1.6


@pytest.mark.parametrize("pal", [theme.LIGHT, theme.DARK], ids=["light", "dark"])
def test_css_and_figure_use_the_palette(pal: theme.Palette) -> None:
    css = theme.css(pal)
    assert pal.text in css and pal.border in css and "#MainMenu" not in css
    other = theme.DARK if pal is theme.LIGHT else theme.LIGHT
    assert other.border not in css
    fig = theme.style_figure(go.Figure(go.Bar(x=[1], y=[1])), pal)
    assert fig.layout.font.color == pal.text
    assert fig.layout.xaxis.gridcolor == pal.grid
    assert fig.layout.hoverlabel.bgcolor == pal.subtle


def test_config_defines_both_themes_with_matching_colours() -> None:
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())["theme"]
    assert "base" not in cfg  # no base: the Settings menu offers system / light / dark
    for kind, pal in theme.PALETTES.items():
        t = cfg[kind]
        assert t["backgroundColor"] == pal.bg
        assert t["textColor"] == pal.text
        assert t["primaryColor"] == pal.accent
        assert t["borderColor"] == pal.border
    assert {f.name for f in fields(theme.Palette)} >= {"bg", "text", "status", "subset"}
