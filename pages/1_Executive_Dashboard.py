"""
Page 1 — Executive Dashboard
Audience: Business Owners · Investors · C-Suite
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
    CSS, C, PALETTE, PLOTLY, PAGE_ICON,
    kpi_card, insight_card, section_header, page_header,
)

st.set_page_config(
    page_title="Executive Dashboard — CIP",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CSS, unsafe_allow_html=True)

# ── Guard ─────────────────────────────────────────────────────────────────────
if "data" not in st.session_state:
    st.warning("⚠️  No data loaded. Go to **Home** and click **Run Intelligence Engine**.")
    st.stop()

data    = st.session_state["data"]
df      = data["df_clean"].copy()
rfm     = data["rfm"].copy()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR FILTERS
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        f"<p style='color:{C['text2']};font-size:.75rem;font-weight:700;"
        f"text-transform:uppercase;letter-spacing:.08em;'>🔍 Filters</p>",
        unsafe_allow_html=True,
    )
    countries = ["All"] + sorted(df["Country"].unique().tolist())
    sel_country = st.selectbox("Country", countries)

    date_min = df["InvoiceDate"].min().date()
    date_max = df["InvoiceDate"].max().date()
    sel_dates = st.date_input("Date Range", (date_min, date_max), date_min, date_max)

    rev_min = float(df["Revenue"].min())
    rev_max = float(df["Revenue"].max())
    sel_rev = st.slider(
        "Revenue per transaction (£)",
        rev_min, min(rev_max, 5000.0),
        (rev_min, min(rev_max, 5000.0)),
        step=10.0,
    )

    st.markdown("<hr style='border-color:#1E2D47;'>", unsafe_allow_html=True)

# ── Apply filters ─────────────────────────────────────────────────────────────
dff = df.copy()
if sel_country != "All":
    dff = dff[dff["Country"] == sel_country]
if len(sel_dates) == 2:
    dff = dff[
        (dff["InvoiceDate"].dt.date >= sel_dates[0]) &
        (dff["InvoiceDate"].dt.date <= sel_dates[1])
    ]
dff = dff[(dff["Revenue"] >= sel_rev[0]) & (dff["Revenue"] <= sel_rev[1])]

# ─────────────────────────────────────────────────────────────────────────────
# PAGE HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    page_header(
        "Executive Dashboard",
        "Real-time business intelligence — revenue · customers · geography · trends",
        "📊",
    ),
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# KPI CARDS
# ─────────────────────────────────────────────────────────────────────────────
total_rev    = dff["Revenue"].sum()
total_cust   = dff["Customer ID"].nunique()
total_tx     = dff["Invoice"].nunique()
avg_order    = dff.groupby("Invoice")["Revenue"].sum().mean()
avg_freq     = rfm["Frequency"].mean()
avg_recency  = rfm["Recency"].mean()
n_products   = dff["StockCode"].nunique()
top_country  = dff.groupby("Country")["Revenue"].sum().idxmax() if not dff.empty else "N/A"

cols = st.columns(4)
kpis = [
    ("Total Revenue",        f"£{total_rev:,.0f}",     "💰", C["primary"],  f"Avg order £{avg_order:,.2f}"),
    ("Active Customers",     f"{total_cust:,}",          "👥", C["purple"],   f"Avg recency {avg_recency:.0f} days"),
    ("Total Transactions",   f"{total_tx:,}",            "🧾", C["success"],  f"Avg frequency {avg_freq:.1f} orders"),
    ("Unique Products",      f"{n_products:,}",          "📦", C["warning"],  f"Top market: {top_country}"),
]
for col, (lbl, val, ico, clr, sub) in zip(cols, kpis):
    with col:
        st.markdown(kpi_card(lbl, val, ico, clr, sub), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# REVENUE TRENDS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(section_header("Revenue Analysis", "Monthly trends and geographic distribution", "📈"), unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📅 Monthly Revenue", "🌍 By Country", "📊 Distribution"])

with tab1:
    monthly = (
        dff.groupby("YearMonth")["Revenue"]
        .sum()
        .reset_index()
        .sort_values("YearMonth")
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly["YearMonth"], y=monthly["Revenue"],
        mode="lines+markers",
        line=dict(color=C["primary"], width=2.5),
        marker=dict(size=7, color=C["primary"]),
        fill="tozeroy",
        fillcolor=f"rgba(79,142,247,0.10)",
        hovertemplate="<b>%{x}</b><br>Revenue: £%{y:,.0f}<extra></extra>",
        name="Revenue",
    ))
    # 3-month rolling average
    monthly["rolling"] = monthly["Revenue"].rolling(3, min_periods=1).mean()
    fig.add_trace(go.Scatter(
        x=monthly["YearMonth"], y=monthly["rolling"],
        mode="lines",
        line=dict(color=C["warning"], width=2, dash="dash"),
        name="3-Month Avg",
        hovertemplate="3M Avg: £%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(**PLOTLY, title="Monthly Revenue Trend", height=360)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    col_bar, col_map = st.columns([1, 1])
    with col_bar:
        by_country = (
            dff.groupby("Country")["Revenue"]
            .sum()
            .sort_values(ascending=True)
            .tail(15)
            .reset_index()
        )
        fig2 = go.Figure(go.Bar(
            x=by_country["Revenue"], y=by_country["Country"],
            orientation="h",
            marker=dict(
                color=by_country["Revenue"],
                colorscale=[[0, C["bg2"]], [1, C["primary"]]],
                showscale=False,
            ),
            hovertemplate="<b>%{y}</b><br>£%{x:,.0f}<extra></extra>",
        ))
        fig2.update_layout(**PLOTLY, title="Revenue by Country (Top 15)", height=380)
        st.plotly_chart(fig2, use_container_width=True)

    with col_map:
        country_rev = dff.groupby("Country")["Revenue"].sum().reset_index()
        fig3 = px.choropleth(
            country_rev,
            locations="Country",
            locationmode="country names",
            color="Revenue",
            color_continuous_scale=["#0D1526", C["primary"]],
            title="Global Revenue Map",
        )
        fig3.update_layout(
            **{k: v for k, v in PLOTLY.items() if k not in ("xaxis", "yaxis")},
            height=380,
            coloraxis_colorbar=dict(tickfont=dict(color=C["text2"])),
            geo=dict(
                bgcolor="rgba(0,0,0,0)",
                lakecolor="rgba(0,0,0,0)",
                landcolor=C["card"],
                countrycolor=C["border"],
                showland=True, showlakes=True, showocean=True,
                oceancolor=C["bg"],
            ),
        )
        st.plotly_chart(fig3, use_container_width=True)

with tab3:
    col_h, col_b = st.columns(2)
    with col_h:
        customer_rev = dff.groupby("Customer ID")["Revenue"].sum()
        fig4 = go.Figure(go.Histogram(
            x=np.log1p(customer_rev),
            nbinsx=50,
            marker_color=C["purple"],
            opacity=0.8,
            hovertemplate="Log Revenue: %{x:.2f}<br>Count: %{y}<extra></extra>",
        ))
        fig4.update_layout(
            **PLOTLY,
            title="Customer Value Distribution (log scale)",
            xaxis_title="log(1 + Revenue)",
            yaxis_title="Customers",
            height=340,
        )
        st.plotly_chart(fig4, use_container_width=True)

    with col_b:
        prod_rev = (
            dff.groupby("Description")["Revenue"]
            .sum()
            .sort_values(ascending=False)
            .head(20)
            .reset_index()
        )
        fig5 = go.Figure(go.Bar(
            x=prod_rev["Description"],
            y=prod_rev["Revenue"],
            marker_color=C["success"],
            opacity=0.85,
            hovertemplate="<b>%{x}</b><br>£%{y:,.0f}<extra></extra>",
        ))
        fig5.update_layout(
            **PLOTLY,
            title="Top 20 Products by Revenue",
            xaxis_tickangle=-45,
            yaxis_title="Revenue (£)",
            height=340,
        )
        st.plotly_chart(fig5, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOMER ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("Customer Analysis", "RFM distribution and value concentration", "👥"), unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
with c1:
    fig6 = go.Figure(go.Histogram(
        x=rfm["Recency"], nbinsx=40,
        marker_color=C["primary"], opacity=0.8,
    ))
    fig6.update_layout(**PLOTLY, title="Recency Distribution (days)", height=280)
    st.plotly_chart(fig6, use_container_width=True)

with c2:
    fig7 = go.Figure(go.Histogram(
        x=rfm["Frequency"], nbinsx=40,
        marker_color=C["success"], opacity=0.8,
    ))
    fig7.update_layout(**PLOTLY, title="Frequency Distribution (orders)", height=280)
    st.plotly_chart(fig7, use_container_width=True)

with c3:
    fig8 = go.Figure(go.Histogram(
        x=np.log1p(rfm["Monetary"]), nbinsx=40,
        marker_color=C["warning"], opacity=0.8,
    ))
    fig8.update_layout(**PLOTLY, title="Monetary Distribution (log £)", height=280)
    st.plotly_chart(fig8, use_container_width=True)

# ── RFM Scatter ───────────────────────────────────────────────────────────────
fig9 = px.scatter(
    rfm,
    x="Recency", y="Monetary",
    size=rfm["Frequency"].clip(upper=rfm["Frequency"].quantile(.97)),
    color="Frequency",
    color_continuous_scale=["#0D1526", C["primary"], C["warning"]],
    hover_data={"CustomerID": True, "Recency": True, "Frequency": True, "Monetary": ":.2f"},
    title="Customer Map: Recency vs Monetary (bubble size = Frequency)",
    opacity=0.7,
)
fig9.update_layout(**PLOTLY, height=420)
st.plotly_chart(fig9, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# AUTO-GENERATED BUSINESS INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("Business Insights", "Automatically generated from your data", "💡"), unsafe_allow_html=True)

cust_rev  = dff.groupby("Customer ID")["Revenue"].sum().sort_values(ascending=False)
top5_pct  = cust_rev.head(max(1, int(len(cust_rev) * 0.05))).sum() / total_rev * 100
uk_pct    = dff[dff["Country"] == "United Kingdom"]["Revenue"].sum() / total_rev * 100
repeat    = (rfm["Frequency"] > 1).mean() * 100
high_val  = (rfm["Monetary"] > rfm["Monetary"].quantile(0.9)).sum()
monthly_g = monthly["Revenue"].pct_change().dropna().mean() * 100
best_mon  = monthly.loc[monthly["Revenue"].idxmax(), "YearMonth"]
aov       = dff.groupby("Invoice")["Revenue"].sum()
dormant   = (rfm["Recency"] > 180).sum()

left, right = st.columns(2)
with left:
    st.markdown(insight_card("Revenue Concentration",
        f"Top 5% of customers ({cust_rev.head(max(1,int(len(cust_rev)*.05))).shape[0]:,} accounts) "
        f"generate <b>{top5_pct:.1f}%</b> of all revenue.", "💰", C["primary"]), unsafe_allow_html=True)

    st.markdown(insight_card("Geographic Concentration",
        f"United Kingdom accounts for <b>{uk_pct:.1f}%</b> of total revenue. "
        f"{'High dependency — diversify.' if uk_pct > 80 else 'Healthy spread across markets.'}", "🌍", C["info"]), unsafe_allow_html=True)

    st.markdown(insight_card("Customer Loyalty",
        f"<b>{repeat:.1f}%</b> of customers placed more than one order. "
        f"{'Strong retention.' if repeat > 50 else 'Opportunity to improve repeat purchase rate.'}", "🔄", C["success"]), unsafe_allow_html=True)

    st.markdown(insight_card("Best Revenue Month",
        f"Peak revenue occurred in <b>{best_mon}</b>. "
        f"Average month-over-month growth: <b>{monthly_g:+.1f}%</b>.", "📅", C["warning"]), unsafe_allow_html=True)

with right:
    st.markdown(insight_card("High-Value Customers",
        f"<b>{high_val:,} customers</b> (top 10% by spend) are prime targets for VIP programs, "
        f"exclusive loyalty perks, and dedicated account management.", "⭐", C["purple"]), unsafe_allow_html=True)

    st.markdown(insight_card("Dormant Customer Risk",
        f"<b>{dormant:,} customers</b> have not purchased in 180+ days. "
        f"A win-back campaign with personalised coupons could recover ~10–25% of these.", "😴", C["danger"]), unsafe_allow_html=True)

    st.markdown(insight_card("Average Order Value",
        f"Mean order value is <b>£{aov.mean():,.2f}</b> (median £{aov.median():,.2f}). "
        f"Bundling strategies and order minimums could lift AOV by 15–30%.", "💳", C["accent"]), unsafe_allow_html=True)

    st.markdown(insight_card("Product Portfolio",
        f"<b>{n_products:,} unique products</b> sold. Focus merchandising on the top-20 revenue drivers "
        f"which typically account for 60–80% of total sales.", "📦", C["text2"]), unsafe_allow_html=True)
