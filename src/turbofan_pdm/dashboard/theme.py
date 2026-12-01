"""Look and feel of the dashboard: palette, CSS, small HTML blocks and the Plotly layout.

Light, quiet and dense: white page, near-black text, one deep-blue accent, hairline borders.
Status colours (muted red / amber / green) appear only as small dots, markers and tints.
"""

from __future__ import annotations

from html import escape

BG = "#FFFFFF"
SUBTLE = "#F7F7F5"
ACTIVE = "#F3F4F6"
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
# Light tints for the bullet bar bands.
STATUS_TINT = {"red": "#F3CFCA", "amber": "#F5DDBF", "green": "#CDE6D6"}
# Muted mid tones for filled chart marks (histogram bars) coloured by status band.
STATUS_FILL = {"red": "#E0A39C", "amber": "#E5BF8E", "green": "#A9CDB6"}
# One hue family, light to dark, per C-MAPSS subset. "Best" is marked by outline + label.
SUBSET_COLOR = {"FD001": "#C5D3F6", "FD002": "#8EA8EC", "FD003": "#5277DB", "FD004": "#253F8F"}
FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
TICK = {"family": FONT, "size": 12, "color": MUTED}

TITLE = "Jet Engine Health Monitor"
SUBTITLE = "Remaining useful life and failure risk for a turbofan fleet"

# Original line icon: a turbofan seen from the side (nacelle, fan blades, core, exhaust).
ICON = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<ellipse cx="5.5" cy="12" rx="2.5" ry="7"/>'
    '<path d="M5.5 5H15l5 4.5v5L15 19H5.5M10 8.5v7M20 12h2.5"/></svg>'
)

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
html, body, [class*="st-"], .stMarkdown, button, input, select, textarea {{
  font-family: {FONT}; }}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
header[data-testid="stHeader"], [data-testid="stHeaderActionElements"] {{ display: none; }}
.stMainBlockContainer, .block-container {{ padding: 0 40px 40px !important;
  max-width: 1400px !important; }}
[data-testid="stVerticalBlock"] {{ gap: 12px; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: {FAINT}; font-size: 12px; }}

/* App bar: wordmark left, subset picker right, hairline bottom border */
.st-key-appbar {{ border-bottom: 1px solid {BORDER}; padding: 14px 0 12px; margin-bottom: 0; }}
.st-key-appbar [data-testid="stHorizontalBlock"] {{ align-items: center; }}
.jh-brand {{ display: flex; align-items: center; gap: 10px; color: {TEXT}; white-space: nowrap; }}
.jh-brand svg {{ flex: none; }}
.jh-title {{ font-size: 18px; font-weight: 600; letter-spacing: -0.015em; }}
.jh-sub {{ font-size: 13px; color: {MUTED}; margin-left: 6px; }}
.jh-pick {{ display: flex; justify-content: flex-end; align-items: center; gap: 8px;
  font-size: 12px; color: {MUTED}; white-space: nowrap; }}
.jh-pick span[title] {{ cursor: help; border-bottom: 1px dotted {FAINT}; }}
.st-key-appbar [data-baseweb="select"] > div {{ min-height: 32px; height: 32px;
  align-items: center; }}
.st-key-appbar [data-baseweb="select"] > div > div:first-child {{ padding: 0 0 0 10px;
  line-height: 30px; }}
.st-key-appbar [data-testid="stMarkdownContainer"] p,
.st-key-appbar .stMarkdown {{ margin: 0; }}

/* Section titles: one size, one weight, everywhere */
.jh-h {{ font-size: 14px; font-weight: 600; color: {TEXT}; margin: 20px 0 2px;
  letter-spacing: -0.005em; line-height: 20px; }}
.jh-h small {{ font-size: 12px; font-weight: 400; color: {MUTED}; margin-left: 8px; }}

.jh-note {{ color: {MUTED}; font-size: 13px; line-height: 1.5; }}
.jh-note b {{ color: {TEXT}; font-weight: 500; }}

.jh-stats {{ display: flex; border-bottom: 1px solid {BORDER}; margin: 0 0 8px; }}
.jh-stat {{ flex: 1; padding: 12px 24px 14px 0; }}
.jh-stat + .jh-stat {{ padding-left: 24px; border-left: 1px solid {BORDER}; }}
.jh-stat .l {{ font-size: 12px; color: {MUTED}; display: flex; align-items: center; gap: 6px; }}
.jh-stat .v {{ font-size: 26px; font-weight: 500; color: {TEXT}; line-height: 1.25;
  margin-top: 2px; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }}
.jh-stat .v small {{ font-size: 13px; color: {MUTED}; font-weight: 400; margin-left: 4px;
  letter-spacing: 0; }}
.jh-stat .s {{ font-size: 12px; color: {FAINT}; margin-top: 1px; }}
.jh-dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; }}

.jh-big {{ font-size: 44px; font-weight: 500; color: {TEXT}; line-height: 1.1;
  font-variant-numeric: tabular-nums; letter-spacing: -0.03em; }}
.jh-big small {{ font-size: 15px; color: {MUTED}; font-weight: 400; margin-left: 6px;
  letter-spacing: 0; }}
.jh-label {{ font-size: 12px; color: {MUTED}; margin-bottom: 4px; }}
.jh-bullet {{ position: relative; height: 8px; margin: 14px 0 4px; display: flex;
  border-radius: 2px; overflow: visible; }}
.jh-bullet span {{ height: 100%; }}
.jh-bullet i {{ position: absolute; top: -4px; width: 2px; height: 16px; background: {TEXT}; }}
.jh-scale {{ position: relative; height: 16px; font-size: 11px; color: {FAINT};
  font-variant-numeric: tabular-nums; }}
.jh-scale span {{ position: absolute; transform: translateX(-50%); }}
.jh-scale span:first-child {{ transform: none; }}
.jh-scale span:last-child {{ transform: translateX(-100%); }}
.jh-kv {{ width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 13px;
  border: none !important; }}
.jh-kv tr {{ background: transparent !important; border: none !important; }}
.jh-kv td {{ padding: 7px 0 !important; border: none !important;
  border-top: 1px solid {BORDER} !important; }}
.jh-kv td:first-child {{ color: {MUTED}; }}
.jh-kv td:last-child {{ text-align: right; color: {TEXT}; font-variant-numeric: tabular-nums; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 24px; border-bottom: 1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ padding: 10px 0; height: auto; background: transparent;
  color: {MUTED}; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 14px; font-weight: 500; }}
.stTabs [aria-selected="true"] {{ color: {TEXT}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {TEXT}; height: 2px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}
.stTabs [data-baseweb="tab-panel"] {{ padding-top: 4px; }}

[data-testid="stWidgetLabel"] p {{ font-size: 12px; color: {MUTED}; }}
[data-baseweb="select"] > div {{ border-radius: 6px; border-color: {BORDER};
  background: {BG}; min-height: 34px; font-size: 13px; }}
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 6px; }}
[data-testid="stExpander"] details {{ border-color: {BORDER}; border-radius: 6px; }}

/* Segmented control: horizontal radio, flat, hairline, active = dark text on light grey */
.stRadio [role="radiogroup"] {{ gap: 0 !important; flex-wrap: nowrap; }}
.stRadio [role="radiogroup"] > label {{ margin: 0 0 0 -1px !important; padding: 0 12px;
  height: 30px; align-items: center; background: {BG}; border: 1px solid {BORDER};
  cursor: pointer; }}
.stRadio [role="radiogroup"] > label:first-child {{ margin-left: 0 !important;
  border-radius: 6px 0 0 6px; }}
.stRadio [role="radiogroup"] > label:last-child {{ border-radius: 0 6px 6px 0; }}
.stRadio [role="radiogroup"] > label > div:first-child {{ display: none; }}
.stRadio [role="radiogroup"] > label p {{ font-size: 13px; font-weight: 500; color: {MUTED};
  font-variant-numeric: tabular-nums; }}
.stRadio [role="radiogroup"] > label:hover {{ background: {SUBTLE}; }}
.stRadio [role="radiogroup"] > label:has(input:checked) {{ background: {ACTIVE}; }}
.stRadio [role="radiogroup"] > label:has(input:checked) p {{ color: {TEXT}; }}
</style>
"""


def brand_html() -> str:
    return (
        f'<div class="jh-brand">{ICON}<span class="jh-title">{escape(TITLE)}</span>'
        f'<span class="jh-sub">{escape(SUBTITLE)}</span></div>'
    )


def picker_label_html(demo: bool) -> str:
    source = "bundled demo models" if demo else "local models"
    tip = (
        "C-MAPSS subset for the Fleet and Engine tabs. FD001–FD004 differ in operating "
        f"conditions and fault modes. Data: NASA C-MAPSS simulated engines, {source}."
    )
    return f'<div class="jh-pick"><span title="{escape(tip)}">Fleet subset</span></div>'


def section_html(title: str, note: str = "") -> str:
    small = f"<small>{escape(note)}</small>" if note else ""
    return f'<div class="jh-h">{escape(title)}{small}</div>'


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
    """Shared Plotly layout: white, light gridlines, no chart borders, Inter everywhere."""
    fig.update_layout(
        height=height,
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font={"color": TEXT, "family": FONT, "size": 12},
        margin={"l": 8, "r": 8, "t": 28, "b": 8},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "font": TICK,
            "bgcolor": "rgba(0,0,0,0)",
            "itemclick": False,
            "itemdoubleclick": False,
        },
        hoverlabel={
            "bgcolor": BG,
            "bordercolor": BORDER,
            "font": {"color": TEXT, "family": FONT, "size": 12},
        },
        colorway=[ACCENT, *SUBSET_COLOR.values()],
        bargap=0.25,
    )
    if fig.layout.title.text:
        fig.update_layout(
            title={"font": {"family": FONT, "size": 13, "color": TEXT}, "x": 0, "xanchor": "left"}
        )
    axis = {
        "gridcolor": GRID,
        "zeroline": False,
        "linecolor": BORDER,
        "showline": False,
        "tickfont": TICK,
        "title": {"font": TICK, "standoff": 8},
        "automargin": True,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    fig.update_annotations(font_family=FONT)
    return fig
