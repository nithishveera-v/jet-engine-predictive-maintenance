"""Look and feel of the dashboard: palette, CSS, small HTML blocks and the Plotly layout.

Light, quiet and dense: white page, near-black text, one deep-blue accent, hairline borders.
Status colours (muted red / amber / green) appear only as small dots and markers.
"""

from __future__ import annotations

from html import escape

BG = "#FFFFFF"
SUBTLE = "#F7F7F5"
TEXT = "#111827"
MUTED = "#6B7280"
FAINT = "#9CA3AF"
BORDER = "#E5E7EB"
GRID = "#F0F1F3"
ACCENT = "#1F4FD8"
RED = "#B42318"
AMBER = "#B54708"
GREEN = "#067647"
STATUS_COLOR = {"red": RED, "amber": AMBER, "green": GREEN}
# Light tints for the bullet bar bands (no filled blocks elsewhere).
STATUS_TINT = {"red": "#F3CFCA", "amber": "#F5DDBF", "green": "#CDE6D6"}
# Neutral greys per C-MAPSS subset; the accent is reserved for "best" / "model-driven".
SUBSET_COLOR = {"FD001": "#D1D5DB", "FD002": "#9CA3AF", "FD003": "#6B7280", "FD004": "#374151"}
FONT = "Inter, -apple-system, 'Segoe UI', Roboto, sans-serif"

TITLE = "Jet Engine Health Monitor"
SUBTITLE = "Remaining useful life and failure risk for a turbofan fleet"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
html, body, [class*="st-"], .stMarkdown, button, input, select, textarea {{
  font-family: {FONT}; }}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
header[data-testid="stHeader"] {{ display: none; }}
.block-container {{ padding: 0 32px 48px; max-width: 1320px; }}
h4 {{ font-size: 15px !important; font-weight: 600 !important; color: {TEXT};
  margin: 32px 0 8px !important; padding: 0 !important; letter-spacing: 0; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: {MUTED}; font-size: 12px; }}

.jh-top {{ display: flex; align-items: baseline; gap: 16px; padding: 20px 0 16px;
  border-bottom: 1px solid {BORDER}; }}
.jh-title {{ font-size: 17px; font-weight: 600; color: {TEXT}; letter-spacing: -0.01em; }}
.jh-sub {{ font-size: 13px; color: {MUTED}; }}
.jh-src {{ margin-left: auto; font-size: 12px; color: {FAINT}; }}

.jh-note {{ color: {MUTED}; font-size: 13px; line-height: 1.5; }}
.jh-note b {{ color: {TEXT}; font-weight: 500; }}

.jh-stats {{ display: flex; border-top: 1px solid {BORDER}; border-bottom: 1px solid {BORDER};
  margin: 16px 0 8px; }}
.jh-stat {{ flex: 1; padding: 16px 24px 16px 0; }}
.jh-stat + .jh-stat {{ padding-left: 24px; border-left: 1px solid {BORDER}; }}
.jh-stat .l {{ font-size: 12px; color: {MUTED}; display: flex; align-items: center; gap: 6px; }}
.jh-stat .v {{ font-size: 28px; font-weight: 500; color: {TEXT}; line-height: 1.25;
  margin-top: 4px; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }}
.jh-stat .v small {{ font-size: 13px; color: {MUTED}; font-weight: 400; margin-left: 4px;
  letter-spacing: 0; }}
.jh-stat .s {{ font-size: 12px; color: {FAINT}; margin-top: 2px; }}
.jh-dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; }}

.jh-big {{ font-size: 44px; font-weight: 500; color: {TEXT}; line-height: 1.1;
  font-variant-numeric: tabular-nums; letter-spacing: -0.03em; }}
.jh-big small {{ font-size: 15px; color: {MUTED}; font-weight: 400; margin-left: 6px;
  letter-spacing: 0; }}
.jh-label {{ font-size: 12px; color: {MUTED}; margin-bottom: 4px; }}
.jh-bullet {{ position: relative; height: 8px; margin: 16px 0 4px; display: flex;
  border-radius: 2px; overflow: visible; }}
.jh-bullet span {{ height: 100%; }}
.jh-bullet i {{ position: absolute; top: -4px; width: 2px; height: 16px; background: {TEXT}; }}
.jh-scale {{ position: relative; height: 16px; font-size: 11px; color: {FAINT};
  font-variant-numeric: tabular-nums; }}
.jh-scale span {{ position: absolute; transform: translateX(-50%); }}
.jh-scale span:first-child {{ transform: none; }}
.jh-scale span:last-child {{ transform: translateX(-100%); }}
.jh-kv {{ width: 100%; border-collapse: collapse; margin-top: 24px; font-size: 13px;
  border: none !important; }}
.jh-kv tr {{ background: transparent !important; border: none !important; }}
.jh-kv td {{ padding: 8px 0 !important; border: none !important;
  border-top: 1px solid {BORDER} !important; }}
.jh-kv td:first-child {{ color: {MUTED}; }}
.jh-kv td:last-child {{ text-align: right; color: {TEXT}; font-variant-numeric: tabular-nums; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 24px; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ padding: 12px 0; height: auto; background: transparent;
  color: {MUTED}; font-size: 14px; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 14px; font-weight: 500; }}
.stTabs [aria-selected="true"] {{ color: {TEXT}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {TEXT}; height: 2px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}
.stTabs [data-baseweb="tab-panel"] {{ padding-top: 16px; }}

[data-testid="stWidgetLabel"] p {{ font-size: 12px; color: {MUTED}; }}
[data-baseweb="select"] > div {{ border-radius: 6px; border-color: {BORDER};
  background: {BG}; min-height: 34px; font-size: 13px; }}
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 6px; }}
.stRadio [role="radiogroup"] label p {{ font-size: 13px; }}
.stRadio [role="radiogroup"] {{ gap: 4px 20px; font-variant-numeric: tabular-nums; }}
</style>
"""


def header_html(demo: bool) -> str:
    source = (
        "NASA C-MAPSS simulated engines · bundled demo models"
        if demo
        else "NASA C-MAPSS simulated engines · local models"
    )
    return (
        f'<div class="jh-top"><div class="jh-title">{escape(TITLE)}</div>'
        f'<div class="jh-sub">{escape(SUBTITLE)}</div>'
        f'<div class="jh-src">Data: {escape(source)}</div></div>'
    )


def dot_html(status: str) -> str:
    return f'<span class="jh-dot" style="background:{STATUS_COLOR[status]}"></span>'


def stats_html(stats: list[tuple[str, str, str, str]]) -> str:
    """A row of plain stat blocks: (label, value, unit, sub). A label may start with a dot."""
    blocks = "".join(
        f'<div class="jh-stat"><div class="l">{label}</div>'
        f'<div class="v">{escape(value)}<small>{escape(unit)}</small></div>'
        f'<div class="s">{escape(sub)}</div></div>'
        for label, value, unit, sub in stats
    )
    return f'<div class="jh-stats">{blocks}</div>'


def bullet_html(value: float, red_max: float, amber_max: float, top: float) -> str:
    """Bullet bar: three tinted bands (red / amber / green) and a marker at ``value``."""
    widths = [red_max / top, (amber_max - red_max) / top, (top - amber_max) / top]
    bands = "".join(
        f'<span style="width:{w * 100:.2f}%;background:{STATUS_TINT[s]}"></span>'
        for w, s in zip(widths, ("red", "amber", "green"), strict=True)
    )
    pos = min(max(value / top, 0.0), 1.0) * 100
    return (
        f'<div class="jh-bullet">{bands}<i style="left:calc({pos:.2f}% - 1px)"></i></div>'
        '<div class="jh-scale">'
        + "".join(
            f'<span style="left:{t / top * 100:.2f}%">{t:.0f}</span>'
            for t in (0, red_max, amber_max, top)
        )
        + "</div>"
    )


def style_figure(fig, height: int = 360):
    """Shared Plotly layout: white, light gridlines, no chart borders, Inter, muted palette."""
    fig.update_layout(
        height=height,
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font={"color": TEXT, "family": FONT, "size": 12},
        margin={"l": 8, "r": 8, "t": 32, "b": 8},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "font": {"size": 12, "color": MUTED},
            "bgcolor": "rgba(0,0,0,0)",
        },
        hoverlabel={
            "bgcolor": BG,
            "bordercolor": BORDER,
            "font": {"color": TEXT, "family": FONT, "size": 12},
        },
        colorway=[ACCENT, "#9CA3AF", "#6B7280", "#374151"],
        bargap=0.25,
    )
    if fig.layout.title.text:
        fig.update_layout(title={"font": {"size": 13, "color": TEXT}, "x": 0, "xanchor": "left"})
    axis = {
        "gridcolor": GRID,
        "zeroline": False,
        "linecolor": BORDER,
        "showline": False,
        "tickfont": {"color": MUTED, "size": 11},
        "title": {"font": {"color": MUTED, "size": 12}},
        "automargin": True,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig
