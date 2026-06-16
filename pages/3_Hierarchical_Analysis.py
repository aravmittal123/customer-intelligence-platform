"""
Page 3 — Hierarchical Clustering Analysis
Audience: Data Scientists · Analytics Teams
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram

from utils.styling import (
    CSS, C, PALETTE, PLOTLY, SEGMENT_COLOR,
    kpi_card, insight_card, section_header, page_header,
)

st.set_page_config(page_title="Hierarchical Analysis — CIP", page_icon="🌳", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

if "data" not in st.session_state:
    st.warning("⚠️  No data loaded. Go to **Home** and run the pipeline first.")
    st.stop()

data = st.session_state["data"]
rfm  = data["rfm"].copy()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(page_header(
    "Hierarchical Clustering Analysis",
    "Ward linkage dendrogram · cluster profiles · comparison with KMeans",
    "🌳",
), unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# DENDROGRAM (scipy → Plotly)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(section_header("Ward Linkage Dendrogram",
    "Hierarchical grouping of customers by RFM similarity", "🌿"), unsafe_allow_html=True)

if "linked" not in data:
    st.error("Hierarchical linkage matrix not found.")
    st.stop()
    
linked = data["linked"]   # precomputed on ≤300 samples

# Extract dendrogram rendering data from scipy
ddata = scipy_dendrogram(linked, no_plot=True, color_threshold=0.7 * max(linked[:, 2]))

# Build Plotly traces from icoord / dcoord
fig_dend = go.Figure()
colour_list = [C["primary"], C["success"], C["warning"], C["danger"],
               C["purple"], C["info"], C["accent"]]
seen_colours: dict[str, str] = {}

for icoord, dcoord, color in zip(ddata["icoord"], ddata["dcoord"], ddata["color_list"]):
    hex_c = seen_colours.setdefault(color, colour_list[len(seen_colours) % len(colour_list)])
    fig_dend.add_trace(go.Scatter(
        x=icoord, y=dcoord,
        mode="lines",
        line=dict(color=hex_c, width=1.8),
        showlegend=False,
        hovertemplate="Merge distance: %{y:.3f}<extra></extra>",
    ))

plotly_cfg = {
    k: v
    for k, v in PLOTLY.items()
    if k not in (
        "xaxis",
        "yaxis",
        "margin",
        "title",
        "height"
    )
}

# Horizontal cut line at 4-cluster level
if len(linked) >= 3:
    cut_y = np.sort(linked[:, 2])[-3]
else:
    cut_y = linked[:, 2].max()  # distance at which 4 clusters are formed
    
fig_dend.add_hline(
    y=cut_y,
    line=dict(color=C["warning"], width=1.5, dash="dash"),
    annotation_text=f"4-cluster cut  (d ≈ {cut_y:.2f})",
    annotation_font_color=C["warning"],
)
fig_dend.update_layout(
    **plotly_cfg,
    title="Hierarchical Dendrogram (Ward linkage, sampled customers)",
    xaxis=dict(
        showticklabels=False,
        **PLOTLY["xaxis"]
    ),
    yaxis=dict(
        title="Merge Distance",
        **PLOTLY["yaxis"]
    ),
    height=450,
)
st.plotly_chart(fig_dend, use_container_width=True)

with st.expander("📖 How to read this dendrogram"):
    st.markdown(
        f"""
        - **Leaves (bottom)** = individual customers.
        - **Vertical lines** = merges; the height reflects how **dissimilar** the merged groups are.
        - **Dashed line** = the cut point that produces **4 clusters** — our chosen k.
        - Everything **above** the cut becomes one cluster; everything **below** forms separate clusters.
        - Ward linkage minimises within-cluster variance at each merge step.
        """
    )

# ─────────────────────────────────────────────────────────────────────────────
# HC CLUSTER PROFILES
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("HC Cluster Profiles",
    "Mean and median RFM per hierarchical cluster", "📊"), unsafe_allow_html=True)

hc_profile = (
    rfm.groupby("HC_Segment")
    .agg(
        Customers   =("CustomerID", "count"),
        Mean_Recency=("Recency",    "mean"),
        Med_Recency =("Recency",    "median"),
        Mean_Freq   =("Frequency",  "mean"),
        Med_Freq    =("Frequency",  "median"),
        Mean_Mon    =("Monetary",   "mean"),
        Med_Mon     =("Monetary",   "median"),
    )
    .round(1)
    .reset_index()
)
hc_profile.columns = [
    "HC Segment","Customers",
    "Recency Mean","Recency Median",
    "Freq Mean","Freq Median",
    "Revenue Mean (£)","Revenue Median (£)",
]
st.dataframe(
    hc_profile.style.format({
        "Revenue Mean (£)": "£{:,.0f}",
        "Revenue Median (£)": "£{:,.0f}",
    }),
    use_container_width=True, hide_index=True,
)

# Box plots per HC cluster

plotly_box = {
    k: v
    for k, v in PLOTLY.items()
    if k not in (
        "title",
        "height",
        "margin",
        "xaxis",
        "yaxis"
    )
}

col1, col2, col3 = st.columns(3)
for col_, feat, clr, fmt in [
    (col1, "Recency",   C["primary"], ""),
    (col2, "Frequency", C["success"], ""),
    (col3, "Monetary",  C["warning"], ""),
]:
    traces = []
    for i, seg in enumerate(sorted(rfm["HC_Segment"].unique())):
        sub = rfm[rfm["HC_Segment"] == seg][feat]
        traces.append(go.Box(
            y=np.log1p(sub) if feat == "Monetary" else sub,
            name=str(seg),
            marker_color=PALETTE[i % len(PALETTE)],
            boxmean=True,
        ))
    fig = go.Figure(traces)
    title_f = f"{feat} {'(log)' if feat=='Monetary' else ''}  by HC Segment"
    fig.update_layout(
    **plotly_box,
    title=title_f,
    height=320,
    showlegend=False
)
    with col_:
        st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# KMEANS vs HC COMPARISON
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("KMeans vs Hierarchical — Segment Agreement",
    "How many customers agree/disagree between the two algorithms", "⚖️"), unsafe_allow_html=True)

# Agreement table
# Cross-tab between algorithms

flows = (
    rfm.groupby(["Segment", "HC_Segment"])
    .size()
    .reset_index(name="count")
)

# dominant HC cluster for each KMeans segment
dominant_mapping = (
    flows.loc[
        flows.groupby("Segment")["count"].idxmax()
    ]
)

agreement_customers = dominant_mapping["count"].sum()

agree_pct = (
    agreement_customers
    / len(rfm)
) * 100

# only for compatibility later
rfm["agreed"] = False

kc1, kc2, kc3 = st.columns(3)
with kc1:
    st.markdown(kpi_card("Segment Agreement", f"{agree_pct:.1f}%", "✅", C["success"],
                          "customers same in both"), unsafe_allow_html=True)
with kc2:
    changed = (~rfm["agreed"]).sum()
    st.markdown(kpi_card("Customers Reclassified", f"{changed:,}", "🔄", C["warning"],
                          "different between KMeans & HC"), unsafe_allow_html=True)
with kc3:
    st.markdown(kpi_card("Algorithm Consensus", f"{'High' if agree_pct>75 else 'Moderate' if agree_pct>55 else 'Low'}",
                          "🤝", C["info"], f"{agree_pct:.1f}% overlap"), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Sankey diagram: KMeans → HC
from_nodes  = rfm["Segment"].tolist()
to_nodes    = rfm["HC_Segment"].tolist()
all_labels  = sorted(
    set(map(str, from_nodes + to_nodes))
    )
label_idx   = {l: i for i, l in enumerate(all_labels)}

flows = rfm.groupby(["Segment", "HC_Segment"]).size().reset_index(name="count")
source = flows["Segment"].astype(str).map(label_idx).tolist()
target = flows["HC_Segment"].astype(str).map(label_idx).tolist()
value  = flows["count"].tolist()

node_colors = []
for lbl in all_labels:
    node_colors.append(
        next((v for k, v in SEGMENT_COLOR.items() if k in str(lbl)), C["text2"])
    )

def hex_to_rgba(hex_color, alpha=0.4):
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

fig_sankey = go.Figure(go.Sankey(
    node=dict(
        pad=18, thickness=24,
        line=dict(color=C["border"], width=0.5),
        label=all_labels,
        color=node_colors,
        hoverlabel=dict(bgcolor=C["card"], bordercolor=C["border"]),
    ),
    link=dict(
        source=source, target=target, value=value,
        color=[hex_to_rgba(node_colors[s], 0.4) for s in source],
    ),
))
fig_sankey.update_layout(
    **{
        k: v
        for k, v in PLOTLY.items()
        if k not in (
            "xaxis",
            "yaxis",
            "title",
            "height",
            "margin"
        )
    },
    title="Customer Flow: KMeans Segments → HC Segments",
    height=480,
)
st.plotly_chart(fig_sankey, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# CHANGED CUSTOMERS TABLE
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
changed_df = rfm[~rfm["agreed"]][
    ["CustomerID", "Recency", "Frequency", "Monetary", "Segment", "HC_Segment"]
].copy()
changed_df.columns = ["Customer ID", "Recency", "Frequency", "Revenue (£)",
                       "KMeans Segment", "HC Segment"]

st.markdown(
    f"<h4 style='color:{C['warning']};'>🔄 {len(changed_df):,} customers reclassified between algorithms</h4>",
    unsafe_allow_html=True,
)
st.dataframe(
    changed_df.sort_values("Revenue (£)", ascending=False).head(200)
        .style.format({"Revenue (£)": "£{:,.0f}"}),
    use_container_width=True, hide_index=True, height=300,
)

# ─────────────────────────────────────────────────────────────────────────────
# INTERPRETATION
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("Business Interpretation", "", "💡"), unsafe_allow_html=True)

col_a, col_b = st.columns(2)
with col_a:
    st.markdown(insight_card("Algorithm Consistency",
        f"A {agree_pct:.0f}% agreement rate between KMeans and Hierarchical Clustering confirms the "
        f"robustness of the identified segments. {'High consensus: segments are well-separated.' if agree_pct > 75 else 'Moderate consensus: some boundary customers are ambiguous — manual review recommended.'}",
        "✅", C["success"]), unsafe_allow_html=True)

    st.markdown(insight_card("Why Hierarchical is Useful",
        "Hierarchical clustering reveals the nested structure of customer behaviour without "
        "requiring a predefined k. The dendrogram lets analysts explore segment granularity interactively.",
        "🌳", C["primary"]), unsafe_allow_html=True)

with col_b:
    st.markdown(insight_card("Reclassified Customers",
        f"{len(changed_df):,} customers land in different segments depending on the algorithm. "
        "These are boundary cases — customers transitioning between states (e.g., Loyal → New, or Lost → VIP). "
        "Prioritise these for personalised outreach.",
        "🔄", C["warning"]), unsafe_allow_html=True)

    st.markdown(insight_card("Actionable Recommendation",
        "Use KMeans segments for operational CRM automation (easy to update). "
        "Use Hierarchical output to validate and refine segments during quarterly reviews. "
        "The intersection of both algorithms gives the highest-confidence customer labels.",
        "🎯", C["accent"]), unsafe_allow_html=True)
