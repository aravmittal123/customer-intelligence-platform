"""
Page 4 — DBSCAN Analysis
Audience: Data Scientists · Advanced Analytics
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from utils.styling import (
    CSS, C, PALETTE, PLOTLY,
    kpi_card, insight_card, section_header, page_header,
)

st.set_page_config(page_title="DBSCAN Analysis — CIP", page_icon="🕸️", layout="wide")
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
    "DBSCAN Community Analysis",
    "Density-Based Spatial Clustering — discovers natural customer communities and noise",
    "🕸️",
), unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# KPI SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
n_clusters  = rfm["DB_Cluster"].nunique() - (1 if -1 in rfm["DB_Cluster"].values else 0)
n_noise     = (rfm["DB_Cluster"] == -1).sum()
noise_pct   = n_noise / len(rfm) * 100
core_pct    = 100 - noise_pct
largest_cls = rfm[rfm["DB_Cluster"] != -1]["DB_Cluster"].value_counts().max() if n_clusters > 0 else 0

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(kpi_card("Clusters Found", str(n_clusters), "🕸️", C["primary"],
                          "natural communities"), unsafe_allow_html=True)
with col2:
    st.markdown(kpi_card("Noise Customers", f"{n_noise:,}", "⚠️", C["danger"],
                          f"{noise_pct:.1f}% of total"), unsafe_allow_html=True)
with col3:
    st.markdown(kpi_card("Core Customers", f"{len(rfm)-n_noise:,}", "✅", C["success"],
                          f"{core_pct:.1f}% assigned"), unsafe_allow_html=True)
with col4:
    st.markdown(kpi_card("Largest Cluster", f"{largest_cls:,}", "👥", C["info"],
                          "customers in biggest group"), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PCA SCATTER — DBSCAN labels
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(section_header("Cluster Map", "DBSCAN clusters in PCA space — noise highlighted in red", "🗺️"), unsafe_allow_html=True)

# Build colour array: noise = red, clusters = palette
rfm["db_label_str"] = rfm["DB_Cluster"].apply(
    lambda x: "⚠️ Noise" if x == -1 else f"Cluster {x}"
)
unique_lbls = sorted(rfm["db_label_str"].unique(),
                     key=lambda x: -1 if "Noise" in x else int(x.split()[-1]))

color_map_db = {"⚠️ Noise": C["danger"]}
for i, lbl in enumerate([l for l in unique_lbls if "Noise" not in l]):
    color_map_db[lbl] = PALETTE[i % len(PALETTE)]

fig_db = px.scatter(
    rfm,
    x="PCA1", y="PCA2",
    color="db_label_str",
    color_discrete_map=color_map_db,
    category_orders={"db_label_str": unique_lbls},
    hover_data={
        "CustomerID": True,
        "Recency": True,
        "Frequency": True,
        "Monetary": ":.2f",
        "db_label_str": True,
    },
    opacity=0.75,
    title="DBSCAN Customer Communities (PCA space)",
)
fig_db.update_traces(marker=dict(size=7))

# Highlight noise with X markers
noise_mask = rfm["DB_Cluster"] == -1
fig_db.update_traces(
    selector=dict(name="⚠️ Noise"),
    marker=dict(symbol="x", size=8, opacity=0.9),
)
fig_db.update_layout(**PLOTLY, height=500)
st.plotly_chart(fig_db, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# CLUSTER DENSITY ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("Cluster Density Profiles", "", "📊"), unsafe_allow_html=True)

tab1, tab2 = st.tabs(["📋 Cluster Statistics", "📦 Box Plots"])

with tab1:
    db_summary = (
        rfm[rfm["DB_Cluster"] != -1]
        .groupby("DB_Cluster")
        .agg(
            Size         =("CustomerID",  "count"),
            Avg_Recency  =("Recency",     "mean"),
            Avg_Frequency=("Frequency",   "mean"),
            Avg_Monetary =("Monetary",    "mean"),
            Total_Revenue=("Monetary",    "sum"),
        )
        .round(1)
        .reset_index()
    )
    db_summary.columns = [
        "Cluster", "Customers",
        "Avg Recency", "Avg Frequency",
        "Avg Revenue (£)", "Total Revenue (£)",
    ]
    st.dataframe(
        db_summary.style.format({
            "Avg Revenue (£)": "£{:,.0f}",
            "Total Revenue (£)": "£{:,.2f}",
        }),
        use_container_width=True, hide_index=True,
    )

    # Noise profile
    if n_noise > 0:
        noise_rfm = rfm[rfm["DB_Cluster"] == -1]
        st.markdown(
            f"""
            <div style="background:{C['card']};border:1px solid {C['danger']}44;
                        border-left:4px solid {C['danger']};border-radius:10px;
                        padding:1rem 1.2rem;margin-top:1rem;">
              <p style="color:{C['danger']};font-size:.8rem;font-weight:700;margin:0 0 .4rem;">
                ⚠️ NOISE CLUSTER PROFILE ({n_noise:,} customers)
              </p>
              <p style="color:{C['text']};font-size:.88rem;margin:0;line-height:1.7;">
                Avg Recency: <b>{noise_rfm['Recency'].mean():.1f} days</b> ·
                Avg Frequency: <b>{noise_rfm['Frequency'].mean():.1f} orders</b> ·
                Avg Revenue: <b>£{noise_rfm['Monetary'].mean():,.0f}</b> ·
                Total Revenue: <b>£{noise_rfm['Monetary'].sum():,.0f}</b>
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab2:
    c1, c2 = st.columns(2)
    for col_, feat in [(c1, "Recency"), (c2, "Monetary")]:
        traces = []
        # Core clusters
        for i, cid in enumerate(sorted(rfm[rfm["DB_Cluster"] != -1]["DB_Cluster"].unique())):
            sub = rfm[rfm["DB_Cluster"] == cid][feat]
            v = np.log1p(sub) if feat == "Monetary" else sub
            traces.append(go.Box(y=v, name=f"C{cid}", marker_color=PALETTE[i % len(PALETTE)], boxmean=True))
        # Noise
        if n_noise > 0:
            sub = rfm[rfm["DB_Cluster"] == -1][feat]
            v = np.log1p(sub) if feat == "Monetary" else sub
            traces.append(go.Box(y=v, name="Noise", marker_color=C["danger"], boxmean=True))
        fig = go.Figure(traces)
        title_ = f"{feat} {'(log)' if feat=='Monetary' else ''} by DBSCAN Cluster"
        fig.update_layout(**PLOTLY, title=title_, height=320, showlegend=False)
        with col_:
            st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# ALGORITHM PARAMETER VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("Parameter Sensitivity", "Effect of eps on cluster structure", "⚙️"), unsafe_allow_html=True)

with st.expander("🔬 Re-run DBSCAN with different eps (interactive exploration)"):
    new_eps = st.slider("eps (neighbourhood radius)", 0.1, 2.0, 0.4, 0.05)
    new_min = st.slider("min_samples (core threshold)", 2, 20, 5)
    if st.button("Apply Parameters"):
        from utils.data_pipeline import run_dbscan
        new_labels, _ = run_dbscan(data["scaled"], eps=new_eps, min_samples=new_min)
        tmp = rfm.copy()
        tmp["DB_new"] = new_labels
        n_c = tmp["DB_new"].nunique() - (1 if -1 in tmp["DB_new"].values else 0)
        n_n = (tmp["DB_new"] == -1).sum()
        st.info(f"**eps={new_eps}, min_samples={new_min}** → {n_c} clusters · {n_n} noise points ({n_n/len(tmp)*100:.1f}%)")
        tmp["new_lbl"] = tmp["DB_new"].apply(lambda x: "Noise" if x == -1 else f"C{x}")
        fig_new = px.scatter(
            tmp, x="PCA1", y="PCA2", color="new_lbl", opacity=0.7,
            title=f"DBSCAN (eps={new_eps}, min_samples={new_min})", height=400,
        )
        fig_new.update_traces(marker=dict(size=7))
        fig_new.update_layout(**PLOTLY)
        st.plotly_chart(fig_new, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# BUSINESS INTERPRETATION
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("Business Meaning", "", "💼"), unsafe_allow_html=True)

col_a, col_b = st.columns(2)
with col_a:
    st.markdown(insight_card("What DBSCAN Reveals",
        "Unlike KMeans, DBSCAN does not force every customer into a cluster. "
        "It finds areas of dense customer behaviour and marks isolated, unusual patterns as noise. "
        "This is more realistic — not every customer fits a neat archetype.",
        "🔍", C["primary"]), unsafe_allow_html=True)

    st.markdown(insight_card("Why Noise Customers Matter",
        f"{n_noise:,} customers ({noise_pct:.1f}%) were marked as noise. "
        "These may be one-time buyers, seasonal shoppers, or high-value outliers. "
        "They deserve individual investigation rather than bulk campaign treatment.",
        "⚠️", C["danger"]), unsafe_allow_html=True)

with col_b:
    st.markdown(insight_card("Dense Core Clusters",
        f"The {n_clusters} discovered communities represent groups of customers with "
        "very similar purchasing behaviour — ideal targets for automated, identical campaign messaging.",
        "🕸️", C["success"]), unsafe_allow_html=True)

    st.markdown(insight_card("Recommended Action",
        "Map DBSCAN clusters to KMeans segments for a richer customer profile. "
        "Send noise customers to a 'Needs Review' CRM list for manual classification. "
        "Core cluster members can receive fully automated personalised campaigns.",
        "🎯", C["accent"]), unsafe_allow_html=True)

    st.markdown(insight_card("eps = 0.4 Justification",
        "Chosen from the k-distance elbow plot (k=5 nearest neighbours). "
        "The elbow at distance ≈ 0.4 indicates the natural density threshold "
        "separating core customers from isolated outliers.",
        "📐", C["warning"]), unsafe_allow_html=True)
