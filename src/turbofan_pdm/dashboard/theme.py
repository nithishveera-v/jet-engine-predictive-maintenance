"""Look and feel of the dashboard: two palettes, CSS, small HTML blocks and the Plotly layout.

Quiet and dense in both themes: one blue accent, hairline borders, status colours (red /
amber / green) only as small dots, markers and tints. Streamlit's menu -> Settings picks
"Use system setting", "Light" or "Dark" (.streamlit/config.toml defines both); the app reads
the active one with :func:`active_palette` and builds its CSS and Plotly styling from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape


@dataclass(frozen=True)
class Palette:
    """Every colour the dashboard draws with, for one theme (light or dark)."""

    kind: str
    bg: str
    subtle: str  # widget / hover background
    active: str  # selected segment background
    text: str
    muted: str
    faint: str
    border: str
    grid: str
    accent: str
    status: dict[str, str]  # dots, labels, table text
    status_tint: dict[str, str]  # bullet bar bands
    status_fill: dict[str, str]  # filled chart marks (histogram bars)
    neutral_fill: str  # "not highlighted" bars
    neutral_mid: str
    subset: dict[str, str]  # one hue family per C-MAPSS subset


# Dark: #0E1117 page, #FAFAFA text, #4DA3FF accent, #262B36 hairlines (approved dark look).
DARK = Palette(
    kind="dark",
    bg="#0E1117",
    subtle="#1A1F2B",
    active="#1A1F2B",
    text="#FAFAFA",
    muted="#9CA3AF",
    faint="#7D8594",
    border="#262B36",
    grid="#262B36",
    accent="#4DA3FF",
    status={"red": "#F07167", "amber": "#E9A23B", "green": "#4FBF85"},
    status_tint={"red": "#5C2B2E", "amber": "#5C4220", "green": "#1F4A35"},
    status_fill={"red": "#C4554D", "amber": "#C08533", "green": "#3F936A"},
    neutral_fill="#5A6273",
    neutral_mid="#8B93A1",
    subset={"FD001": "#40659A", "FD002": "#4A7BBA", "FD003": "#4B8FDA", "FD004": "#4DA3FF"},
)

# Light: white page, near-black text, deep-blue accent, #E5E7EB hairlines (approved light look).
LIGHT = Palette(
    kind="light",
    bg="#FFFFFF",
    subtle="#F7F7F5",
    active="#F3F4F6",
    text="#111827",
    muted="#6B7280",
    faint="#8A919E",
    border="#E5E7EB",
    grid="#F0F1F3",
    accent="#1F4FD8",
    status={"red": "#B42318", "amber": "#B54708", "green": "#067647"},
    status_tint={"red": "#F3CFCA", "amber": "#F5DDBF", "green": "#CDE6D6"},
    status_fill={"red": "#D9867C", "amber": "#E0AD6E", "green": "#86BC9B"},
    neutral_fill="#B4BAC4",
    neutral_mid="#9CA3AF",
    subset={"FD001": "#A9BDF2", "FD002": "#7393E6", "FD003": "#3F66D6", "FD004": "#1F3F99"},
)

PALETTES = {"dark": DARK, "light": LIGHT}


def palette_for(kind: str | None) -> Palette:
    """Palette for a theme type; anything unknown falls back to dark."""
    return PALETTES.get(kind or "", DARK)


# Hidden watcher (st.components.v2, inline JS): Streamlit does not rerun the script when the
# viewer switches theme in menu -> Settings, and st.context.theme.type can lag behind the switch
# (streamlit/streamlit#11920). The watcher reads the page background the browser actually shows
# and stores "light" / "dark" as component state; a changed state value reruns the script, so
# the CSS and Plotly charts are rebuilt in the new palette at once.
_WATCH_JS = """
export default function ({ setStateValue }) {
  const kind = () => {
    const app = document.querySelector(".stApp") || document.body;
    const rgb = (getComputedStyle(app).backgroundColor.match(/[\\d.]+/g) || []).map(Number);
    if (rgb.length < 3) return null;
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] < 128 ? "dark" : "light";
  };
  const check = () => {
    const k = kind();
    if (k && k !== window.__jhThemeSent) {
      window.__jhThemeSent = k;
      setStateValue("theme", k);
    }
  };
  check();
  const timer = setInterval(check, 300);
  return () => clearInterval(timer);
}
"""
WATCH_KEY = "theme_watch"
_watcher = None


def _browser_theme() -> str | None:
    """Theme type the browser reports through the hidden watcher, or None if not known yet."""
    global _watcher
    import streamlit as st

    if _watcher is None:
        _watcher = st.components.v2.component("jh_theme_watch", js=_WATCH_JS)
    result = _watcher(key=WATCH_KEY, on_theme_change=lambda: None, height=0)
    return result.get("theme") if result else None


def active_palette() -> Palette:
    """Palette of the theme the viewer has picked (menu -> Settings), dark if unknown.

    Prefers what the browser shows (hidden watcher), then st.context.theme.type.
    """
    kind = None
    try:
        import streamlit as st

        kind = _browser_theme() or st.context.theme.type
    except Exception:  # outside a Streamlit run, or a Streamlit without these APIs
        kind = None
    return palette_for(kind)


FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

TITLE = "Jet Engine Health Monitor"
SUBTITLE = "Remaining useful life and failure risk for a turbofan fleet"

# Original line icon: a turbofan seen from the side (nacelle, fan blades, core, exhaust).
ICON = (
    '<svg width="28" height="22" viewBox="2 3.5 21.5 17" fill="none" stroke="currentColor" '
    'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<ellipse cx="5.5" cy="12" rx="2.5" ry="7"/>'
    '<path d="M5.5 5H15l5 4.5v5L15 19H5.5M10 8.5v7M20 12h2.5"/></svg>'
)


def css(p: Palette) -> str:
    """Page CSS in the colours of ``p`` (re-injected on every run, so it follows the theme)."""
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
html, body, [class*="st-"], .stMarkdown, button, input, select, textarea {{
  font-family: {FONT}; }}
/* Icons are ligature fonts: the rule above must not reach them or they print their name. */
[data-testid="stIconMaterial"], [data-testid="stIconMaterial"] *, .material-symbols-rounded,
.material-symbols-outlined, [class*="material-symbols"], [class*="material-icons"] {{
  font-family: "Material Symbols Rounded", "Material Symbols Outlined",
    "Material Icons" !important; }}
/* Keep Streamlit's header for its menu (three dots -> Settings -> theme); hide the rest. */
footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"],
[data-testid="stStatusWidget"], [data-testid="stHeaderActionElements"],
.st-key-{WATCH_KEY} {{ display: none; }}
header[data-testid="stHeader"] {{ background: {p.bg}; height: 58px;
  pointer-events: none; }}
header[data-testid="stHeader"] [data-testid="stToolbar"] {{ pointer-events: auto; }}
.stMainBlockContainer, .block-container {{ padding: 4.5rem 40px 40px !important;
  max-width: 1400px !important; }}
[data-testid="stVerticalBlock"] {{ gap: 12px; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: {p.faint}; font-size: 12px; }}

/* App bar: wordmark left, subset picker right, hairline bottom border */
.st-key-appbar {{ border-bottom: 1px solid {p.border}; padding: 4px 0 12px 0;
  margin-bottom: 0; }}
.st-key-appbar [data-testid="stHorizontalBlock"] {{ align-items: center; flex-wrap: wrap;
  row-gap: 8px; }}
.st-key-appbar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) {{
  flex: 1 1 260px; min-width: 0; }}
.st-key-appbar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {{
  flex: 0 0 auto; width: auto; min-width: 100px; }}
.st-key-appbar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) {{
  flex: 0 0 140px; width: 140px; min-width: 140px; }}
.jh-brand {{ display: flex; align-items: center; flex-wrap: wrap; gap: 2px 10px;
  color: {p.text}; }}
.jh-brand svg {{ flex: none; width: 28px; height: 22px; position: relative; top: 1px; }}
.jh-title {{ white-space: nowrap; font-size: 18px; font-weight: 600; letter-spacing: -0.015em; }}
.jh-sub {{ font-size: 13px; color: {p.muted}; margin-left: 6px; white-space: normal; }}
@media (max-width: 1100px) {{ .jh-sub {{ display: none; }} }}
@media (max-width: 700px) {{
  .st-key-appbar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) {{
    flex: 1 1 0; }}
  .st-key-appbar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {{
    display: none; }}
  .st-key-appbar [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap; }}
  .jh-title {{ font-size: 16px; }}
}}
.jh-pick {{ display: flex; justify-content: flex-end; align-items: center; gap: 8px;
  font-size: 12px; color: {p.muted}; white-space: nowrap; }}
.jh-pick span[title] {{ cursor: help; border-bottom: 1px dotted {p.faint}; }}
.st-key-appbar [data-baseweb="select"] > div {{ min-height: 32px; height: 32px;
  align-items: center; }}
.st-key-appbar [data-baseweb="select"] > div > div:first-child {{ padding: 0 0 0 10px;
  line-height: 30px; }}
.st-key-appbar [data-testid="stMarkdownContainer"] p,
.st-key-appbar .stMarkdown {{ margin: 0; }}

/* Section titles: one size, one weight, everywhere */
.jh-h {{ font-size: 14px; font-weight: 600; color: {p.text}; margin: 20px 0 2px;
  letter-spacing: -0.005em; line-height: 20px; }}
.jh-h small {{ font-size: 12px; font-weight: 400; color: {p.muted}; margin-left: 8px; }}

.jh-note {{ color: {p.muted}; font-size: 13px; line-height: 1.5; }}
.jh-note b {{ color: {p.text}; font-weight: 500; }}

.jh-stats {{ display: flex; border-bottom: 1px solid {p.border}; margin: 0 0 8px; }}
.jh-stat {{ flex: 1; padding: 12px 24px 14px 0; }}
.jh-stat + .jh-stat {{ padding-left: 24px; border-left: 1px solid {p.border}; }}
.jh-stat .l {{ font-size: 12px; color: {p.muted}; display: flex; align-items: center; gap: 6px; }}
.jh-stat .v {{ font-size: 26px; font-weight: 500; color: {p.text}; line-height: 1.25;
  margin-top: 2px; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }}
.jh-stat .v small {{ font-size: 13px; color: {p.muted}; font-weight: 400; margin-left: 4px;
  letter-spacing: 0; }}
.jh-stat .s {{ font-size: 12px; color: {p.faint}; margin-top: 1px; }}
.jh-dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; }}

.jh-big {{ font-size: 44px; font-weight: 500; color: {p.text}; line-height: 1.1;
  font-variant-numeric: tabular-nums; letter-spacing: -0.03em; }}
.jh-big small {{ font-size: 15px; color: {p.muted}; font-weight: 400; margin-left: 6px;
  letter-spacing: 0; }}
.jh-label {{ font-size: 12px; color: {p.muted}; margin-bottom: 4px; }}
.jh-bullet {{ position: relative; height: 8px; margin: 14px 0 4px; display: flex;
  border-radius: 2px; overflow: visible; }}
.jh-bullet span {{ height: 100%; }}
.jh-bullet i {{ position: absolute; top: -4px; width: 2px; height: 16px; background: {p.text}; }}
.jh-scale {{ position: relative; height: 16px; font-size: 11px; color: {p.faint};
  font-variant-numeric: tabular-nums; }}
.jh-scale span {{ position: absolute; transform: translateX(-50%); }}
.jh-scale span:first-child {{ transform: none; }}
.jh-scale span:last-child {{ transform: translateX(-100%); }}
.jh-kv {{ width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 13px;
  border: none !important; }}
.jh-kv tr {{ background: transparent !important; border: none !important; }}
.jh-kv td {{ padding: 7px 0 !important; border: none !important;
  border-top: 1px solid {p.border} !important; }}
.jh-kv td:first-child {{ color: {p.muted}; }}
.jh-kv td:last-child {{ text-align: right; color: {p.text}; font-variant-numeric: tabular-nums; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 24px; border-bottom: 1px solid {p.border}; }}
.stTabs [data-baseweb="tab"] {{ padding: 10px 0; height: auto; background: transparent;
  color: {p.muted}; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 14px; font-weight: 500; }}
.stTabs [aria-selected="true"] {{ color: {p.text}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {p.text}; height: 2px; }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}
.stTabs [data-baseweb="tab-panel"] {{ padding-top: 4px; }}

[data-testid="stWidgetLabel"] p {{ font-size: 12px; color: {p.muted}; }}
[data-baseweb="select"] > div {{ border-radius: 6px; border-color: {p.border};
  background: {p.subtle}; min-height: 34px; font-size: 13px; color: {p.text}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {p.border}; border-radius: 6px; }}
[data-testid="stExpander"] details {{ border-color: {p.border}; border-radius: 6px; }}

/* Segmented control: horizontal radio, flat, hairline, active = light text on #1A1F2B */
.stRadio [role="radiogroup"] {{ gap: 0 !important; flex-wrap: nowrap; }}
.stRadio [role="radiogroup"] > label {{ margin: 0 0 0 -1px !important; padding: 0 12px;
  height: 30px; align-items: center; background: {p.bg}; border: 1px solid {p.border};
  cursor: pointer; }}
.stRadio [role="radiogroup"] > label:first-child {{ margin-left: 0 !important;
  border-radius: 6px 0 0 6px; }}
.stRadio [role="radiogroup"] > label:last-child {{ border-radius: 0 6px 6px 0; }}
.stRadio [role="radiogroup"] > label > div:first-child {{ display: none; }}
.stRadio [role="radiogroup"] > label p {{ font-size: 13px; font-weight: 500; color: {p.muted};
  font-variant-numeric: tabular-nums; }}
.stRadio [role="radiogroup"] > label:hover {{ background: {p.subtle}; }}
.stRadio [role="radiogroup"] > label:has(input:checked) {{ background: {p.active}; }}
.stRadio [role="radiogroup"] > label:has(input:checked) p {{ color: {p.text}; }}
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


def dot_html(p: Palette, status: str) -> str:
    return f'<span class="jh-dot" style="background:{p.status[status]}"></span>'


def stats_html(stats: list[tuple[str, str, str, str]]) -> str:
    """A row of plain stat blocks: (label, value, unit, sub). A label may start with a dot."""
    blocks = "".join(
        f'<div class="jh-stat"><div class="l">{label}</div>'
        f'<div class="v">{escape(value)}<small>{escape(unit)}</small></div>'
        f'<div class="s">{escape(sub)}</div></div>'
        for label, value, unit, sub in stats
    )
    return f'<div class="jh-stats">{blocks}</div>'


def bullet_html(p: Palette, value: float, red_max: float, amber_max: float, top: float) -> str:
    """Bullet bar: three tinted bands (red / amber / green) and a marker at ``value``."""
    widths = [red_max / top, (amber_max - red_max) / top, (top - amber_max) / top]
    bands = "".join(
        f'<span style="width:{w * 100:.2f}%;background:{p.status_tint[s]}"></span>'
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


def tick(p: Palette) -> dict:
    return {"family": FONT, "size": 12, "color": p.muted}


def style_figure(fig, p: Palette, height: int = 360):
    """Shared Plotly layout in the colours of ``p``: transparent, hairline grid, Inter."""
    TICK = tick(p)  # noqa: N806
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": p.text, "family": FONT, "size": 12},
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
            "bgcolor": p.subtle,
            "bordercolor": p.border,
            "font": {"color": p.text, "family": FONT, "size": 12},
        },
        colorway=[p.accent, *p.subset.values()],
        bargap=0.25,
    )
    if fig.layout.title.text:
        fig.update_layout(
            title={"font": {"family": FONT, "size": 13, "color": p.text}, "x": 0, "xanchor": "left"}
        )
    axis = {
        "gridcolor": p.grid,
        "zeroline": False,
        "linecolor": p.border,
        "showline": False,
        "tickfont": TICK,
        "title": {"font": TICK, "standoff": 8},
        "automargin": True,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    fig.update_annotations(font_family=FONT)
    return fig
