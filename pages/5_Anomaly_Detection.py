"""
Page 5 — Anomaly Detection Center  (premium page)
Audience: Risk Teams · Fraud Prevention · VIP Customer Intelligence
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.styling import (
    CSS, C, PALETTE, PLOTLY,
    kpi_card, insight_card, section_header, page_header, badge, risk_badge,
)

st.set_page_config(page_title="Anomaly Detection — CIP", page_icon="⚠️", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

# ── Premium page banner ───────────────────────────────────────────────────────
st.markdown(
    f"""
    <div style="
        background: linear-gradient(135deg, {C['danger']}22, {C['purple']}22);
        border: 1px solid {C['danger']}44;
        border-radius: 10px; padding: .6rem 1.2rem; margin-bottom: .5rem;
        display:flex; align-items:center; gap:.5rem;
    ">
      <span style="font-size:1.1rem;">🔒</span>
      <span style="color:{C['warning']};font-size:.82rem;font-weight:700;">
        PREMIUM INTELLIGENCE MODULE — Anomaly Detection Center
      </span>
    </div>
    """,
    unsafe_allow_html=True,
)

if "data" not in st.session_state:
    st.warning("⚠️  No data loaded. Go to **Home** and run the pipeline first.")
    st.stop()

data = st.session_state["data"]
rfm  = data["rfm"].copy()

required_cols = [
    "CustomerID",
    "DB_Cluster",
    "LOF_Label",
    "IF_Label",
    "PCA1",
    "PCA2",
    "Monetary",
    "Recency",
    "Frequency",
    "Segment"
]

missing = [
    c for c in required_cols
    if c not in rfm.columns
]

if missing:
    st.error(
        f"Missing columns: {missing}"
    )
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# BUILD OUTLIER SETS
# ─────────────────────────────────────────────────────────────────────────────
# Each algorithm labels -1 for outlier
db_set  = set(rfm[rfm["DB_Cluster"] == -1]["CustomerID"].tolist())
lof_set = set(rfm[rfm["LOF_Label"]  == -1]["CustomerID"].tolist())
if_set  = set(rfm[rfm["IF_Label"]   == -1]["CustomerID"].tolist())

only_db   = db_set - lof_set - if_set
only_lof  = lof_set - db_set - if_set
only_if   = if_set - db_set - lof_set
db_lof    = (db_set & lof_set) - if_set
db_if     = (db_set & if_set)  - lof_set
lof_if    = (lof_set & if_set) - db_set
all_three = db_set & lof_set & if_set
any_one   = db_set | lof_set | if_set

# ─────────────────────────────────────────────────────────────────────────────
# PAGE HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(page_header(
    "Anomaly Detection Center",
    "DBSCAN · Local Outlier Factor · Isolation Forest — triple-algorithm consensus analysis",
    "⚠️",
), unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# KPI ROW
# ─────────────────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
kpis = [
    ("DBSCAN Outliers",   len(db_set),   "🕸️", C["primary"]),
    ("LOF Outliers",      len(lof_set),  "🔍", C["warning"]),
    ("IF Outliers",       len(if_set),   "🌲", C["purple"]),
    ("All Three Agree",   len(all_three),"🎯", C["danger"]),
    ("Any Algorithm",     len(any_one),  "⚠️", C["info"]),
]
for col, (lbl, val, ico, clr) in zip([c1, c2, c3, c4, c5], kpis):
    pct = val / len(rfm) * 100
    with col:
        st.markdown(kpi_card(lbl, f"{val:,}", ico, clr, f"{pct:.1f}% of customers"),
                    unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# VENN-STYLE COMPARISON
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(section_header("Algorithm Consensus", "Overlap between outlier detection methods", "🔀"), unsafe_allow_html=True)

col_venn, col_upset = st.columns([1, 1])

def hex_to_rgba(hex_color, alpha=0.2):
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

with col_venn:
    # Custom Plotly Venn circles
    fig_v = go.Figure()

    # Three circles (approximate Venn positions)
    circles = [
        (0.35, 0.60, C["primary"],  "DBSCAN",           len(db_set)),
        (0.65, 0.60, C["warning"],  "LOF",              len(lof_set)),
        (0.50, 0.30, C["purple"],   "Isolation Forest", len(if_set)),
    ]
    for cx, cy, clr, name, count in circles:
        theta = np.linspace(0, 2*np.pi, 200)
        r = 0.22
        xs = cx + r * np.cos(theta)
        ys = cy + r * np.sin(theta)
        fig_v.add_trace(go.Scatter(
            x=xs, y=ys, fill="toself", mode="lines",
            fillcolor=hex_to_rgba(clr, 0.18), line=dict(color=clr, width=2),
            name=f"{name} ({count})",
            hovertemplate=f"<b>{name}</b><br>{count} outliers<extra></extra>",
        ))

    # Annotation: intersection regions
    annotations = [
        (0.35, 0.68, f"{len(only_db)}", "DBSCAN only"),
        (0.65, 0.68, f"{len(only_lof)}", "LOF only"),
        (0.50, 0.20, f"{len(only_if)}", "IF only"),
        (0.50, 0.62, f"{len(db_lof)}", "DB ∩ LOF"),
        (0.38, 0.40, f"{len(db_if)}",  "DB ∩ IF"),
        (0.62, 0.40, f"{len(lof_if)}", "LOF ∩ IF"),
        (0.50, 0.48, f"{len(all_three)}", "ALL THREE"),
    ]
    for ax, ay, txt, tip in annotations:
        fig_v.add_annotation(
            x=ax, y=ay, text=f"<b>{txt}</b>",
            showarrow=False,
            font=dict(color=C["text"], size=14 if "ALL" in tip else 11),
        )

    fig_v.update_layout(
        **{k: v for k, v in PLOTLY.items() if k not in ("xaxis","yaxis")},
        xaxis=dict(range=[0,1], showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(range=[0,1], showgrid=False, showticklabels=False, zeroline=False,
                   scaleanchor="x", scaleratio=1),
        title="Outlier Detection — Algorithm Overlap",
        height=420, showlegend=True,
    )
    st.plotly_chart(fig_v, use_container_width=True)

with col_upset:
    # UpSet-style horizontal bar
    combos = pd.DataFrame({
        "Combination": [
            "All Three", "DB + LOF", "DB + IF", "LOF + IF",
            "DBSCAN only", "LOF only", "IF only",
        ],
        "Count": [
            len(all_three), len(db_lof), len(db_if), len(lof_if),
            len(only_db), len(only_lof), len(only_if),
        ],
        "Color": [
            C["danger"], C["primary"], C["purple"], C["warning"],
            C["info"], C["success"], C["accent"],
        ],
        "Confidence": ["🔴 Critical","🟠 High","🟠 High","🟡 Medium",
                        "⚪ Low","⚪ Low","⚪ Low"],
    }).sort_values("Count", ascending=True)

    fig_upset = go.Figure(go.Bar(
        x=combos["Count"],
        y=combos["Combination"],
        orientation="h",
        marker_color=combos["Color"].tolist(),
        text=combos["Count"],
        textposition="outside",
        textfont=dict(color=C["text"]),
        hovertemplate="<b>%{y}</b><br>%{x} customers<extra></extra>",
    ))
    fig_upset.update_layout(**PLOTLY, title="Outlier Combinations — Customer Count", height=420)
    st.plotly_chart(fig_upset, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PCA SCATTER — three algorithms side by side
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("Spatial Distribution", "Where outliers sit in PCA space", "🗺️"), unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
panels = [
    (c1, "DB_Cluster",  "DBSCAN",          C["primary"]),
    (c2, "LOF_Label",   "Local Outlier Factor", C["warning"]),
    (c3, "IF_Label",    "Isolation Forest", C["purple"]),
]
for col_, col_name, title_, clr in panels:
    rfm["_is_outlier"] = rfm[col_name] == -1
    fig = go.Figure()
    for is_out, marker_clr, sym, nm in [
        (False, C["card"],  "circle", "Normal"),
        (True,  clr,        "x-thin", "Outlier"),
    ]:
        sub = rfm[rfm["_is_outlier"] == is_out]
        fig.add_trace(go.Scatter(
            x=sub["PCA1"], y=sub["PCA2"],
            mode="markers",
            marker=dict(
                color=marker_clr,
                symbol=sym,
                size=9 if is_out else 5,
                line=dict(color=clr if is_out else C["border"], width=1.5 if is_out else 0),
            ),
            name=nm,
            hovertemplate=f"<b>{nm}</b><br>R:%{{customdata[0]}}<br>F:%{{customdata[1]}}<br>M:£%{{customdata[2]:.0f}}<extra></extra>",
            customdata=sub[["Recency","Frequency","Monetary"]].values,
        ))
    fig.update_layout(**PLOTLY, title=title_, height=300, showlegend=False)
    with col_:
        st.plotly_chart(fig, use_container_width=True)
rfm.drop(columns=["_is_outlier"], inplace=True)

# ─────────────────────────────────────────────────────────────────────────────
# HIGH VALUE ANOMALY TABLE
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("High-Value Anomaly Intelligence", "Top outliers with risk scoring", "🚨"), unsafe_allow_html=True)

# Build anomaly summary
rfm["db_flag"]  = (rfm["DB_Cluster"] == -1).astype(int)
rfm["lof_flag"] = (rfm["LOF_Label"]  == -1).astype(int)
rfm["if_flag"]  = (rfm["IF_Label"]   == -1).astype(int)
rfm["algo_count"] = rfm["db_flag"] + rfm["lof_flag"] + rfm["if_flag"]

rfm["Algorithms Flagged"] = rfm.apply(
    lambda r: " · ".join(
        [a for a, f in [("DBSCAN", r["db_flag"]),
                         ("LOF", r["lof_flag"]),
                         ("IF", r["if_flag"])] if f]
    ), axis=1
)

def risk_level(row) -> str:
    if row["algo_count"] == 3:                    return "Critical"
    if row["algo_count"] == 2:                    return "High"
    if row["algo_count"] == 1 and row["Monetary"] > rfm["Monetary"].quantile(0.9):
        return "High"
    if row["algo_count"] == 1:                    return "Medium"
    return "Low"

rfm["Risk Level"] = rfm.apply(risk_level, axis=1)

# Filter controls
col_f1, col_f2, col_f3 = st.columns([1, 1, 2])
with col_f1:
    min_algo = st.selectbox("Min. algorithms flagged", [1, 2, 3], index=0)
with col_f2:
    sel_risk = st.multiselect(
        "Risk levels",
        ["Critical", "High", "Medium", "Low"],
        default=["Critical", "High", "Medium"],
    )
with col_f3:
    sort_by = st.selectbox("Sort by", ["Monetary", "Recency", "Frequency", "algo_count"])

anomaly_df = rfm[
    (rfm["algo_count"] >= min_algo) &
    (rfm["Risk Level"].isin(sel_risk))
].sort_values(sort_by, ascending=False)[
    ["CustomerID", "Recency", "Frequency", "Monetary",
     "Algorithms Flagged", "Risk Level", "Segment"]
].copy()
anomaly_df.columns = [
    "Customer ID", "Recency (days)", "Frequency (orders)", "Revenue (£)",
    "Algorithms Flagged", "Risk Level", "KMeans Segment",
]

st.markdown(
    f"<p style='color:{C['text2']};font-size:.85rem;'>"
    f"Showing <b style='color:{C['primary']};'>{len(anomaly_df):,}</b> anomalous customers</p>",
    unsafe_allow_html=True,
)

# Render with colour-coded risk
def highlight_risk(row):
    colors = {
        "Critical": f"background-color:{C['danger']}22; color:{C['danger']};",
        "High":     f"background-color:#FF6B3522; color:#FF6B35;",
        "Medium":   f"background-color:{C['warning']}22; color:{C['warning']};",
        "Low":      f"background-color:{C['success']}11; color:{C['success']};",
    }
    styles = [""] * len(row)
    risk_idx = list(row.index).index("Risk Level")
    styles[risk_idx] = colors.get(row["Risk Level"], "")
    return styles

st.dataframe(
    anomaly_df.head(200)
        .style.apply(highlight_risk, axis=1)
        .format({"Revenue (£)": "£{:,.0f}"}),
    use_container_width=True, hide_index=True, height=420,
)

# ─────────────────────────────────────────────────────────────────────────────
# ANOMALY MONETARY DISTRIBUTION
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
any_outliers = rfm[rfm["algo_count"] >= 1].copy()
normal_rfm   = rfm[rfm["algo_count"] == 0].copy()

fig_comp = go.Figure()
for label, sub, clr in [
    ("Normal Customers", normal_rfm,
     hex_to_rgba(C["success"],0.55)),
    ("Anomalous Customers", any_outliers,
     hex_to_rgba(C["danger"],0.65)),
]:
    fig_comp.add_trace(go.Histogram(
        x=np.log1p(sub["Monetary"]),
        name=label,
        marker_color=clr,
        nbinsx=40,
        opacity=0.8,
    ))
fig_comp.update_layout(
    **PLOTLY,
    barmode="overlay",
    title="Revenue Distribution: Normal vs Anomalous Customers",
    xaxis_title="log(1 + Revenue)",
    height=340,
)
st.plotly_chart(fig_comp, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("Anomaly Intelligence", "", "💡"), unsafe_allow_html=True)

all3_rev = rfm[rfm["algo_count"] == 3]["Monetary"].sum() if len(all_three) > 0 else 0

if len(anomaly_df) > 0:
    high_val_anom = anomaly_df[
        anomaly_df["Revenue (£)"] >
        rfm["Monetary"].quantile(0.9)
    ]
else:
    high_val_anom = pd.DataFrame()
    
col_a, col_b = st.columns(2)
with col_a:
    st.markdown(insight_card("Critical Risk Customers",
        f"<b>{len(all_three):,} customers</b> were flagged by all three algorithms simultaneously. "
        f"These represent the highest-confidence anomalies. Combined revenue: <b>£{all3_rev:,.0f}</b>.",
        "🎯", C["danger"]), unsafe_allow_html=True)

    st.markdown(insight_card("High-Value Anomalies",
        f"<b>{len(high_val_anom):,}</b> anomalous customers are also in the top 10% by revenue. "
        "These are most likely VIP customers with unusual buying patterns — NOT fraud risks. "
        "Assign them to dedicated account management immediately.",
        "💎", C["primary"]), unsafe_allow_html=True)

with col_b:
    st.markdown(insight_card("Algorithm Strengths",
        "• <b>DBSCAN</b>: Detects customers in sparse regions — unusual timing/frequency.<br>"
        "• <b>LOF</b>: Detects customers whose neighbourhood is much denser than their own density.<br>"
        "• <b>Isolation Forest</b>: Detects globally unusual feature combinations.",
        "🔬", C["info"]), unsafe_allow_html=True)

    st.markdown(insight_card("Response Protocol",
        "🔴 <b>Critical</b>: Immediate manual review · personal outreach within 24h<br>"
        "🟠 <b>High</b>: Weekly review · automated alert to account manager<br>"
        "🟡 <b>Medium</b>: Monthly cohort analysis · monitor for escalation<br>"
        "⚪ <b>Low</b>: Standard campaign treatment · flag in CRM",
        "📋", C["warning"]), unsafe_allow_html=True)

# Clean up temp columns
rfm.drop(columns=["db_flag","lof_flag","if_flag","algo_count",
                   "Algorithms Flagged","Risk Level"], errors="ignore", inplace=True)
