"""
Page 2 — Customer Segmentation (KMeans + PCA)
Audience: Marketing Teams · CRM
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.styling import (
    CSS, C, PALETTE, PLOTLY, SEGMENT_COLOR,
    kpi_card, insight_card, section_header, page_header, recommendation_card,
)

st.set_page_config(page_title="Customer Segmentation — CIP", page_icon="🔮", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

if "data" not in st.session_state:
    st.warning("⚠️  No data loaded. Please go to **Home** and run the pipeline.")
    st.stop()

data = st.session_state["data"]
rfm  = data["rfm"].copy()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR FILTERS
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"<p style='color:{C['text2']};font-size:.75rem;font-weight:700;"
                f"text-transform:uppercase;'>🔍 Filters</p>", unsafe_allow_html=True)
    all_segs = ["All"] + sorted(rfm["Segment"].unique().tolist())
    sel_seg  = st.multiselect("Segments", options=rfm["Segment"].unique().tolist(),
                               default=rfm["Segment"].unique().tolist())
    st.markdown("<hr style='border-color:#1E2D47;'>", unsafe_allow_html=True)

rfm_f = rfm[rfm["Segment"].isin(sel_seg)] if sel_seg else rfm

# ─────────────────────────────────────────────────────────────────────────────
# PAGE HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(page_header(
    "Customer Intelligence Engine",
    "KMeans clustering on RFM features — 4 behavioural segments",
    "🔮",
), unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# KPI OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
seg_counts = rfm_f["Segment"].value_counts()
cols = st.columns(len(seg_counts))
for col, (seg, cnt) in zip(cols, seg_counts.items()):
    clr = next((v for k, v in SEGMENT_COLOR.items() if k in str(seg)), C["text2"])
    pct = cnt / len(rfm) * 100
    avg_m = rfm_f[rfm_f["Segment"] == seg]["Monetary"].mean()
    with col:
        st.markdown(
            kpi_card(str(seg), f"{cnt:,}", "👤", clr,
                     f"{pct:.1f}% · Avg £{avg_m:,.0f}"),
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PCA SCATTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(section_header("PCA 2D Visualisation", "Customer distribution in principal component space", "🔭"), unsafe_allow_html=True)

color_map = {}
for seg in rfm_f["Segment"].unique():
    clr = next((v for k, v in SEGMENT_COLOR.items() if k in str(seg)), C["text2"])
    color_map[seg] = clr

fig_pca = px.scatter(
    rfm_f,
    x="PCA1", y="PCA2",
    color="Segment",
    color_discrete_map=color_map,
    hover_data={
        "CustomerID": True,
        "Recency": True,
        "Frequency": True,
        "Monetary": ":.2f",
        "Segment": True,
    },
    title="Customer Segments in PCA Space (PC1 vs PC2)",
    opacity=0.75,
)
fig_pca.update_traces(marker=dict(size=7))
fig_pca.update_layout(**PLOTLY, height=480)

# PCA loadings overlay
loadings = data["loadings"]
scale = max(rfm_f["PCA1"].abs().max(), rfm_f["PCA2"].abs().max()) * 0.45
for feat in ["Recency", "Frequency", "Monetary"]:
    lx = loadings.loc["PC1", feat] * scale
    ly = loadings.loc["PC2", feat] * scale
    fig_pca.add_annotation(
        x=lx, y=ly, ax=0, ay=0,
        xref="x", yref="y", axref="x", ayref="y",
        showarrow=True, arrowhead=2, arrowwidth=2,
        arrowcolor=C["text2"],
        text=feat, font=dict(color=C["warning"], size=11),
    )

st.plotly_chart(fig_pca, use_container_width=True)

pca3_var = data["pca3"].explained_variance_ratio_
c1, c2, c3 = st.columns(3)
for col, lbl, val in zip(
    [c1, c2, c3],
    ["PC1 Variance", "PC2 Variance", "PC1+PC2 Total"],
    [pca3_var[0]*100, pca3_var[1]*100, (pca3_var[0]+pca3_var[1])*100],
):
    with col:
        st.markdown(kpi_card(lbl, f"{val:.1f}%", "📐", C["purple"]), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CLUSTER PROFILES
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(section_header("Cluster Profiles", "Mean and median RFM per segment", "📋"), unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📊 Radar Chart", "📋 Comparison Table", "🍩 Distribution"])

with tab1:
    profile = rfm_f.groupby("Segment")[["Recency", "Frequency", "Monetary"]].mean()
    # Normalise 0–1 per feature (invert Recency: lower is better)
    norm = profile.copy()
    for col_ in ["Frequency", "Monetary"]:
        rng = norm[col_].max() - norm[col_].min()
        norm[col_] = (norm[col_] - norm[col_].min()) / (rng if rng else 1)
    rng_r = norm["Recency"].max() - norm["Recency"].min()
    norm["Recency"] = 1 - (norm["Recency"] - norm["Recency"].min()) / (rng_r if rng_r else 1)

    cats = ["Recency (inv.)", "Frequency", "Monetary"]
    fig_radar = go.Figure()
    for seg, row in norm.iterrows():
        clr = next((v for k, v in SEGMENT_COLOR.items() if k in str(seg)), C["text2"])
        vals = [row["Recency"], row["Frequency"], row["Monetary"]]
        vals += [vals[0]]
        
        def hex_to_rgba(hex_color, alpha=0.2):
            hex_color = hex_color.lstrip("#")
            r = int(hex_color[0:2], 16)
            g = int(hex_color[2:4], 16)
            b = int(hex_color[4:6], 16)
            return f"rgba({r},{g},{b},{alpha})"
        
        fig_radar.add_trace(
            go.Scatterpolar(
                r=vals,
                theta=cats + [cats[0]],
                fill="toself",
                fillcolor=hex_to_rgba(clr, 0.2),
                line=dict(color=clr, width=2),
                name=seg,
            )
        )
        
    fig_radar.update_layout(
        **{k: v for k, v in PLOTLY.items() if k not in ("xaxis", "yaxis")},
        polar=dict(
            bgcolor=C["card"],
            radialaxis=dict(visible=True, color=C["text2"], gridcolor=C["border"]),
            angularaxis=dict(color=C["text2"], gridcolor=C["border"]),
        ),
        title="Normalised RFM Profile per Segment",
        height=440,
    )
    st.plotly_chart(fig_radar, use_container_width=True)

with tab2:
    summary = rfm_f.groupby("Segment").agg(
        Customers=("CustomerID", "count"),
        Mean_Recency=("Recency", "mean"),
        Median_Recency=("Recency", "median"),
        Mean_Frequency=("Frequency", "mean"),
        Median_Frequency=("Frequency", "median"),
        Mean_Monetary=("Monetary", "mean"),
        Median_Monetary=("Monetary", "median"),
    ).round(1).reset_index()
    summary.columns = [
        "Segment", "Customers",
        "Recency Mean", "Recency Median",
        "Frequency Mean", "Frequency Median",
        "Monetary Mean (£)", "Monetary Median (£)",
    ]
    st.dataframe(
        summary.style
            .format({"Monetary Mean (£)": "£{:,.0f}", "Monetary Median (£)": "£{:,.0f}"})
            .background_gradient(subset=["Customers"], cmap="Blues"),
        use_container_width=True, hide_index=True,
    )

with tab3:
    col_pie, col_bar = st.columns(2)
    with col_pie:
        fig_pie = go.Figure(go.Pie(
            labels=seg_counts.index.tolist(),
            values=seg_counts.values.tolist(),
            marker=dict(colors=[
                next((v for k, v in SEGMENT_COLOR.items() if k in str(s)), C["text2"])
                for s in seg_counts.index
            ]),
            textfont=dict(color=C["text"]),
            hole=0.55,
        ))
        fig_pie.update_layout(**{k: v for k, v in PLOTLY.items() if k not in ("xaxis","yaxis")},
                              title="Segment Distribution", height=340)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_bar:
        rev_by_seg = rfm_f.groupby("Segment")["Monetary"].sum().reset_index()
        fig_bar = go.Figure(go.Bar(
            x=rev_by_seg["Segment"],
            y=rev_by_seg["Monetary"],
            marker_color=[
                next((v for k, v in SEGMENT_COLOR.items() if k in str(s)), C["text2"])
                for s in rev_by_seg["Segment"]
            ],
            hovertemplate="<b>%{x}</b><br>£%{y:,.0f}<extra></extra>",
        ))
        fig_bar.update_layout(**PLOTLY, title="Total Revenue by Segment", height=340)
        st.plotly_chart(fig_bar, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# BUSINESS RECOMMENDATIONS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("Business Recommendations", "Tailored strategy for each customer segment", "💼"), unsafe_allow_html=True)

recs = {
    "💎 VIP": dict(
        color=C["primary"],
        action="Offer exclusive VIP membership, early-access product launches, and dedicated account managers.",
        retention="Personalised quarterly reviews; loyalty points multiplier (3×); surprise-and-delight gifts.",
        upsell="Premium product tiers, bundled packages, and annual subscription plans with 15% discount.",
        cross_sell="Complement high-value categories: gift sets, premium accessories, concierge styling.",
    ),
    "⭐ Loyal": dict(
        color=C["success"],
        action="Launch tiered membership programme; push upsell offers when cart value approaches a threshold.",
        retention="Points-based rewards, referral bonuses, and birthday discounts to deepen engagement.",
        upsell="Introduce mid-tier product lines and limited-edition bundles at 10–20% premium.",
        cross_sell="Analyse basket data to surface complementary product recommendations in email/push.",
    ),
    "🌱 New": dict(
        color=C["warning"],
        action="Deploy onboarding email sequence (5-touch), welcome discount voucher, and product discovery guide.",
        retention="Follow-up survey after first purchase; satisfaction guarantee; second-order coupon.",
        upsell="Offer sample packs and starter bundles to increase basket size on the second order.",
        cross_sell="Guided product quiz to surface personalised recommendations aligned with first purchase.",
    ),
    "💤 Lost": dict(
        color=C["danger"],
        action="Win-back campaign: personalised email with 'We miss you' tone + time-limited 20% discount.",
        retention="Reactivation flow (3 emails over 30 days); escalate to SMS/phone for high-value dormants.",
        upsell="Present new product arrivals or seasonal collections to reignite purchase intent.",
        cross_sell="Retarget with items related to previous purchases; leverage social proof (reviews, bestsellers).",
    ),
}

for seg_key, r in recs.items():
    # Check if this segment actually exists in current data
    seg_exists = any(
            seg_key.split()[-1].lower() in str(s).lower()
            for s in rfm["Segment"].unique()
        )
    
    if not seg_exists and sel_seg:
        continue
    actual_label = next((s for s in rfm["Segment"].unique() if seg_key in s), seg_key)
    n = rfm[rfm["Segment"] == actual_label].shape[0]
    avg_m = rfm[rfm["Segment"] == actual_label]["Monetary"].mean()
    full_label = f"{actual_label}  ·  {n:,} customers  ·  Avg £{avg_m:,.0f}"
    st.markdown(
        recommendation_card(full_label, r["color"], r["action"],
                            r["retention"], r["upsell"], r["cross_sell"]),
        unsafe_allow_html=True,
    )
