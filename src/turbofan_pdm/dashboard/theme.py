"""Look and feel of the dashboard: palette, CSS, header HTML and the shared Plotly layout."""

from __future__ import annotations

from html import escape

NAVY = "#0B1426"
PANEL = "#111D35"
BORDER = "#24365A"
TEXT = "#E6EDF7"
MUTED = "#8FA3C0"
AMBER = "#F5A524"
RED = "#EF4444"
GREEN = "#22C55E"
STATUS_COLOR = {"red": RED, "amber": AMBER, "green": GREEN}
# Per-subset colours, reused by every chart that splits by FD001-FD004.
SUBSET_COLOR = {"FD001": "#F5A524", "FD002": "#4FC3F7", "FD003": "#A78BFA", "FD004": "#34D399"}

TITLE = "Jet Engine Health Monitor"
SUBTITLE = "Predictive maintenance on NASA C-MAPSS turbofan data"

# Original line-art engine (nacelle, fan blades, core), not a brand mark.
ENGINE_SVG = (
    '<svg width="44" height="44" viewBox="0 0 64 64" fill="none" stroke="#F5A524" '
    'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M6 22 Q6 12 16 12 H44 Q58 12 58 32 Q58 52 44 52 H16 Q6 52 6 42 Z"/>'
    '<circle cx="19" cy="32" r="9"/><circle cx="19" cy="32" r="2.5" fill="#F5A524"/>'
    '<path d="M19 23 V32 M28 32 H19 M19 41 V32 M10 32 H19"/>'
    '<path d="M32 22 H52 M32 32 H56 M32 42 H52"/></svg>'
)

CSS = f"""
<style>
#MainMenu, footer, [data-testid="stToolbar"] {{ visibility: hidden; height: 0; }}
.block-container {{ padding-top: 3.5rem; max-width: 1280px; }}
.jh-header {{ display:flex; align-items:center; gap:16px; padding:16px 22px; margin-bottom:14px;
  background: linear-gradient(90deg, #122547 0%, {NAVY} 100%); border:1px solid {BORDER};
  border-left:4px solid {AMBER}; border-radius:10px; }}
.jh-title {{ font-size:1.7rem; font-weight:700; letter-spacing:.02em; color:{TEXT};
  line-height:1.1; }}
.jh-sub {{ color:{MUTED}; font-size:.92rem; margin-top:2px; }}
.jh-badge {{ margin-left:auto; padding:4px 10px; border:1px solid {AMBER}; color:{AMBER};
  border-radius:999px; font-size:.75rem; letter-spacing:.08em; text-transform:uppercase; }}
.jh-kpi {{ background:{PANEL}; border:1px solid {BORDER};
  border-radius:10px; padding:14px 16px; height:100%; }}
.jh-kpi .l {{ color:{MUTED}; font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; }}
.jh-kpi .v {{ font-size:2rem; font-weight:700; line-height:1.15; }}
.jh-kpi .s {{ color:{MUTED}; font-size:.8rem; }}
.jh-chip {{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:.75rem;
  font-weight:600; color:#0B1426; }}
.jh-note {{ color:{MUTED}; font-size:.82rem; }}
.jh-table {{ width:100%; border-collapse:collapse; font-size:.88rem; }}
.jh-table th {{ text-align:left; color:{MUTED}; font-weight:600; border-bottom:1px solid {BORDER};
  padding:6px 10px; position:sticky; top:0; background:{NAVY}; }}
.jh-table td {{ padding:6px 10px; border-bottom:1px solid #1a2a47; color:{TEXT}; }}
.jh-scroll {{ max-height:420px; overflow:auto; border:1px solid {BORDER}; border-radius:8px; }}
.stTabs [data-baseweb="tab-list"] {{ gap:6px; border-bottom:1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ padding:8px 18px; border-radius:8px 8px 0 0; color:{MUTED}; }}
.stTabs [aria-selected="true"] {{ color:{AMBER}; background:{PANEL}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:{AMBER}; }}
</style>
"""


def header_html(demo: bool) -> str:
    badge = '<div class="jh-badge">Live demo · simulated fleet</div>' if demo else ""
    return (
        f'<div class="jh-header">{ENGINE_SVG}<div><div class="jh-title">{escape(TITLE)}</div>'
        f'<div class="jh-sub">{escape(SUBTITLE)}</div></div>{badge}</div>'
    )


def kpi_html(label: str, value: str, status: str, sub: str = "") -> str:
    color = STATUS_COLOR.get(status, AMBER)
    return (
        f'<div class="jh-kpi" style="border-top:3px solid {color}">'
        f'<div class="l">{escape(label)}</div>'
        f'<div class="v" style="color:{color}">{escape(value)}</div>'
        f'<div class="s">{escape(sub)}</div></div>'
    )


def chip_html(status: str, text: str) -> str:
    return f'<span class="jh-chip" style="background:{STATUS_COLOR[status]}">{escape(text)}</span>'


def style_figure(fig, height: int = 380):
    """Apply the shared dark-navy / amber layout to a Plotly figure."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PANEL,
        font={"color": TEXT, "family": "sans-serif"},
        margin={"l": 50, "r": 20, "t": 40, "b": 45},
        legend={"bgcolor": "rgba(0,0,0,0)"},
        hoverlabel={"bgcolor": NAVY, "bordercolor": AMBER, "font": {"color": TEXT}},
        colorway=[AMBER, "#4FC3F7", "#A78BFA", "#34D399"],
    )
    fig.update_xaxes(gridcolor="#1c2d4d", zerolinecolor=BORDER, linecolor=BORDER)
    fig.update_yaxes(gridcolor="#1c2d4d", zerolinecolor=BORDER, linecolor=BORDER)
    return fig
