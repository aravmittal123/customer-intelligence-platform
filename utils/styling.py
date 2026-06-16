"""
Customer Intelligence Platform — Styling
=========================================
Single source of truth for colors, CSS, Plotly layout, and HTML card builders.
"""

from __future__ import annotations

# ─────────────────────────────────────────────────────────────────────────────
# COLOR PALETTE
# ─────────────────────────────────────────────────────────────────────────────
C = {
    "bg":       "#050A18",
    "bg2":      "#0D1526",
    "card":     "#111B2E",
    "border":   "#1E2D47",
    "primary":  "#4F8EF7",
    "purple":   "#7B5CF7",
    "success":  "#22C55E",
    "warning":  "#F59E0B",
    "danger":   "#EF4444",
    "info":     "#06B6D4",
    "text":     "#E5EBF5",
    "text2":    "#8A9BB2",
    "accent":   "#00D4AA",
}

PALETTE = [
    "#4F8EF7", "#EF4444", "#22C55E", "#F59E0B",
    "#7B5CF7", "#06B6D4", "#EC4899", "#FB923C",
    "#A3E635", "#34D399",
]

SEGMENT_COLOR: dict[str, str] = {
    "💎 VIP":    C["primary"],
    "⭐ Loyal":  C["success"],
    "🌱 New":    C["warning"],
    "💤 Lost":   C["danger"],
}

PAGE_ICON  = "🧠"
PAGE_TITLE = "Customer Intelligence Platform"

# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY BASE LAYOUT (apply with fig.update_layout(**PLOTLY))
# ─────────────────────────────────────────────────────────────────────────────
PLOTLY: dict = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=C["text"], family="Inter, sans-serif", size=12),
    xaxis=dict(
        gridcolor=C["border"], zerolinecolor=C["border"],
        color=C["text2"], showgrid=True,
    ),
    yaxis=dict(
        gridcolor=C["border"], zerolinecolor=C["border"],
        color=C["text2"], showgrid=True,
    ),
    legend=dict(
        bgcolor="rgba(0,0,0,0)", bordercolor=C["border"],
        font=dict(color=C["text"]),
    ),
    colorway=PALETTE,
    hoverlabel=dict(
        bgcolor=C["card"], bordercolor=C["border"], font_color=C["text"]
    ),
    margin=dict(l=40, r=20, t=50, b=40),
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"]          { font-family: 'Inter', sans-serif !important; }
.stApp                              { background-color: #050A18 !important; }
.main .block-container              { padding-top: 1.5rem; max-width: 1400px; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1526 0%, #050A18 100%) !important;
    border-right: 1px solid #1E2D47 !important;
}
section[data-testid="stSidebar"] .block-container { padding-top: 0.5rem; }

/* ── Native metrics ── */
[data-testid="stMetric"] {
    background: linear-gradient(135deg,#111B2E,#0D1526) !important;
    border: 1px solid #1E2D47 !important;
    border-radius: 12px !important;
    padding: 1.2rem !important;
}
[data-testid="stMetricValue"]  { color: #4F8EF7 !important; font-size: 2rem !important; font-weight: 800 !important; }
[data-testid="stMetricLabel"]  { color: #8A9BB2 !important; font-size: 0.78rem !important; font-weight: 700 !important; text-transform: uppercase; letter-spacing:.05em; }
[data-testid="stMetricDelta"] > div { font-weight: 700 !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"]  { background:#111B2E; border-radius:10px; padding:4px; gap:4px; border:1px solid #1E2D47; }
.stTabs [data-baseweb="tab"]       { background:transparent; color:#8A9BB2; border-radius:8px; font-weight:500; }
.stTabs [aria-selected="true"]     { background:#4F8EF7 !important; color:#fff !important; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg,#4F8EF7,#7B5CF7) !important;
    color:#fff !important; border:none !important;
    border-radius:8px !important; font-weight:600 !important;
    transition: all 0.2s ease !important; padding: 0.5rem 1.4rem !important;
}
.stButton > button:hover {
    box-shadow: 0 4px 20px rgba(79,142,247,.4) !important;
    transform: translateY(-1px);
}

/* ── Selects / sliders ── */
.stSelectbox [data-baseweb="select"],
.stMultiSelect [data-baseweb="select"] {
    background:#111B2E !important; border-color:#1E2D47 !important;
}

/* ── Dataframes ── */
.stDataFrame                        { border:1px solid #1E2D47 !important; border-radius:10px !important; }

/* ── Expander ── */
div[data-testid="stExpander"]       { background:#111B2E; border:1px solid #1E2D47; border-radius:10px; }
.streamlit-expanderHeader           { color:#E5EBF5 !important; }

/* ── Alerts ── */
div[data-testid="stAlert"]          { border-radius:10px !important; }

/* ── General text ── */
h1, h2, h3, h4                     { color:#E5EBF5 !important; }
p, li                               { color:#C5CDD8; }
hr                                  { border-color:#1E2D47 !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar                 { width:5px; height:5px; }
::-webkit-scrollbar-track           { background:#0D1526; }
::-webkit-scrollbar-thumb           { background:#1E2D47; border-radius:4px; }
::-webkit-scrollbar-thumb:hover     { background:#4F8EF7; }
</style>
"""

# ─────────────────────────────────────────────────────────────────────────────
# HTML COMPONENT BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def kpi_card(
    label: str,
    value: str,
    icon: str = "📊",
    color: str = "#4F8EF7",
    sub: str = "",
) -> str:
    sub_html = (
        f'<p style="color:#8A9BB2;font-size:.78rem;margin:0.2rem 0 0;">{sub}</p>'
        if sub else ""
    )
    return f"""
<div style="
    background:linear-gradient(135deg,#111B2E,#0D1526);
    border:1px solid #1E2D47;border-left:4px solid {color};
    border-radius:14px;padding:1.3rem 1.5rem;
    position:relative;overflow:hidden;height:100%;
">
  <span style="position:absolute;top:-4px;right:8px;
               font-size:2.8rem;opacity:.07;">{icon}</span>
  <p style="color:#8A9BB2;font-size:.72rem;font-weight:700;
            text-transform:uppercase;letter-spacing:.1em;margin:0 0 .3rem;">{label}</p>
  <p style="color:{color};font-size:1.9rem;font-weight:800;margin:0 0 .1rem;">{value}</p>
  {sub_html}
</div>"""


def insight_card(
    title: str,
    body: str,
    icon: str = "💡",
    color: str = "#4F8EF7",
) -> str:
    return f"""
<div style="
    background:linear-gradient(135deg,#111B2E,#0D1526);
    border:1px solid #1E2D47;border-left:4px solid {color};
    border-radius:10px;padding:.9rem 1.1rem;margin-bottom:.65rem;
">
  <p style="color:{color};font-size:.72rem;font-weight:700;
            text-transform:uppercase;margin:0 0 .25rem;">{icon} {title}</p>
  <p style="color:#E5EBF5;font-size:.88rem;margin:0;line-height:1.6;">{body}</p>
</div>"""


def section_header(title: str, subtitle: str = "", emoji: str = "") -> str:
    return f"""
<div style="margin-bottom:1.5rem;">
  <h2 style="
      font-size:1.45rem;font-weight:800;margin:0 0 .3rem;
      background:linear-gradient(135deg,#4F8EF7,#7B5CF7);
      -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  ">{emoji} {title}</h2>
  <p style="color:#8A9BB2;font-size:.88rem;margin:0;">{subtitle}</p>
  <div style="height:2px;background:linear-gradient(90deg,#4F8EF7,transparent);
              margin-top:.75rem;border-radius:1px;"></div>
</div>"""


def page_header(title: str, subtitle: str = "", emoji: str = "🧠") -> str:
    return f"""
<div style="
    background:linear-gradient(135deg,#111B2E 0%,#0D1526 100%);
    border:1px solid #1E2D47;border-radius:16px;
    padding:1.8rem 2.2rem;margin-bottom:2rem;position:relative;overflow:hidden;
">
  <div style="position:absolute;top:0;right:0;bottom:0;width:180px;
              background:linear-gradient(135deg,transparent,rgba(79,142,247,.06));"></div>
  <h1 style="
      font-size:2rem;font-weight:800;margin:0 0 .4rem;
      background:linear-gradient(135deg,#4F8EF7,#7B5CF7);
      -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  ">{emoji} {title}</h1>
  <p style="color:#8A9BB2;font-size:.93rem;margin:0;">{subtitle}</p>
</div>"""


def recommendation_card(
    segment: str,
    color: str,
    action: str,
    retention: str,
    upsell: str,
    cross_sell: str,
) -> str:
    def row(lbl: str, body: str, ico: str) -> str:
        return f"""
<p style="color:#8A9BB2;font-size:.7rem;font-weight:700;
          text-transform:uppercase;margin:.55rem 0 .15rem;">{ico} {lbl}</p>
<p style="color:#E5EBF5;font-size:.87rem;margin:0 0 .1rem;">{body}</p>"""

    return f"""
<div style="
    background:linear-gradient(135deg,#111B2E,#0D1526);
    border:1px solid #1E2D47;border-top:3px solid {color};
    border-radius:14px;padding:1.4rem;margin-bottom:1rem;
">
  <h3 style="color:{color};font-size:1.05rem;font-weight:700;margin:0 0 .8rem;">{segment}</h3>
  {row("Recommended Action", action, "🎯")}
  {row("Retention Strategy", retention, "🛡️")}
  {row("Upsell Opportunity", upsell, "📈")}
  {row("Cross-Sell Strategy", cross_sell, "🔗")}
</div>"""


def badge(label: str, color: str) -> str:
    return (
        f'<span style="background:{color}22;color:{color};'
        f'border:1px solid {color}44;border-radius:6px;'
        f'padding:.15rem .5rem;font-size:.75rem;font-weight:700;">{label}</span>'
    )


def risk_badge(level: str) -> str:
    colors = {
        "Critical": C["danger"],
        "High":     "#FF6B35",
        "Medium":   C["warning"],
        "Low":      C["success"],
    }
    return badge(level, colors.get(level, C["text2"]))
