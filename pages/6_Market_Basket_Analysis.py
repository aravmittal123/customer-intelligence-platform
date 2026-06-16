"""
Page 6 — Market Basket Analysis
Audience: Merchandising · eCommerce · Category Management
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

st.set_page_config(page_title="Market Basket Analysis — CIP", page_icon="🛒", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

if "data" not in st.session_state:
    st.warning("⚠️  No data loaded. Go to **Home** and run the pipeline first.")
    st.stop()

data       = st.session_state["data"]
df_clean   = data["df_clean"].copy()
freq_items = data["freq_items"]
rules      = data["rules"]

if freq_items is None or len(freq_items) == 0:
    st.error("No frequent itemsets available.")
    st.stop()
    

# ─────────────────────────────────────────────────────────────────────────────
# PAGE HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(page_header(
    "Market Basket Analysis",
    "FP-Growth association rules · product co-purchase patterns · recommendation engine",
    "🛒",
), unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CHECK DATA AVAILABILITY
# ─────────────────────────────────────────────────────────────────────────────
if rules is None or len(rules) == 0:
    st.warning(
        "No association rules were generated. This usually means the dataset is too sparse. "
        "Try uploading a larger dataset or adjusting `min_support` in the pipeline."
    )
    st.stop()

rules = rules.copy()

required_rule_cols = [
    "support",
    "confidence",
    "lift",
    "antecedents_str",
    "consequents_str",
]

missing = [
    c for c in required_rule_cols
    if c not in rules.columns
]

if missing:
    st.error(
        f"Missing rule columns: {missing}"
    )
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# KPI CARDS
# ─────────────────────────────────────────────────────────────────────────────
n_freq  = len(freq_items) if freq_items is not None else 0
n_rules = len(rules)
max_lift = rules["lift"].max()
avg_conf = rules["confidence"].mean()

c1, c2, c3, c4 = st.columns(4)
for col, lbl, val, ico, clr in [
    (c1, "Frequent Itemsets",  f"{n_freq:,}",       "📦", C["primary"]),
    (c2, "Association Rules",  f"{n_rules:,}",      "🔗", C["purple"]),
    (c3, "Max Lift Score",     f"{max_lift:.2f}x",  "📈", C["success"]),
    (c4, "Avg Confidence",     f"{avg_conf:.0%}",   "🎯", C["warning"]),
]:
    with col:
        st.markdown(kpi_card(lbl, val, ico, clr), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TOP FREQUENT PRODUCTS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(section_header("Top Frequent Products", "Products appearing in highest % of transactions", "📦"), unsafe_allow_html=True)

# Extract single-item frequent sets
single_items = freq_items[freq_items["itemsets"].apply(len) == 1].copy()
single_items["product"] = single_items["itemsets"].apply(lambda x: list(x)[0])
single_items = single_items.sort_values("support", ascending=True).tail(20)

fig_prod = go.Figure(go.Bar(
    x=single_items["support"] * 100,
    y=single_items["product"],
    orientation="h",
    marker=dict(
        color=single_items["support"],
        colorscale=[[0, C["bg2"]], [1, C["primary"]]],
        showscale=False,
    ),
    text=[f"{v:.1f}%" for v in single_items["support"] * 100],
    textposition="outside",
    textfont=dict(color=C["text"]),
    hovertemplate="<b>%{y}</b><br>Support: %{x:.2f}%<extra></extra>",
))
fig_prod.update_layout(
    **PLOTLY,
    title="Top 20 Products by Transaction Frequency",
    xaxis_title="Support (%  of transactions)",
    height=500,
)
st.plotly_chart(fig_prod, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# ASSOCIATION RULES WITH FILTERS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("Association Rules Explorer", "Filter, sort, and export rules", "🔗"), unsafe_allow_html=True)

col_f1, col_f2, col_f3 = st.columns(3)
with col_f1:
    min_lift = st.slider(
        "Minimum Lift",
        float(rules["lift"].min()), float(rules["lift"].max()),
        float(rules["lift"].quantile(0.25)), 0.1,
    )
with col_f2:
    min_conf = st.slider(
        "Minimum Confidence",
        0.0, 1.0,
        float(rules["confidence"].quantile(0.25)), 0.05,
    )
with col_f3:
    min_supp = st.slider(
        "Minimum Support",
        float(rules["support"].min()),
        float(rules["support"].max()),
        float(rules["support"].min()), 0.005,
    )

rules_f = rules[
    (rules["lift"]       >= min_lift) &
    (rules["confidence"] >= min_conf) &
    (rules["support"]    >= min_supp)
].copy()

st.markdown(
    f"<p style='color:{C['text2']};font-size:.85rem;'>"
    f"Showing <b style='color:{C['primary']};'>{len(rules_f):,}</b> rules matching filters</p>",
    unsafe_allow_html=True,
)

display_cols = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
if all(c in rules_f.columns for c in display_cols):
    rules_display = rules_f[display_cols].rename(columns={
        "antecedents_str": "If Customer Buys…",
        "consequents_str": "They Also Buy…",
        "support":         "Support",
        "confidence":      "Confidence",
        "lift":            "Lift",
    }).head(100)
    st.dataframe(
        rules_display.style
            .format({"Support": "{:.3f}", "Confidence": "{:.1%}", "Lift": "{:.2f}x"})
            .background_gradient(subset=["Lift"], cmap="Blues"),
        use_container_width=True, hide_index=True, height=380,
    )

# ─────────────────────────────────────────────────────────────────────────────
# SCATTER: Lift vs Confidence vs Support
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
fig_scatter = px.scatter(
    rules_f.head(300),
    x="confidence",
    y="lift",
    size="support",
    color="lift",
    color_continuous_scale=[[0, C["bg2"]], [0.5, C["primary"]], [1, C["warning"]]],
    hover_data={
        "antecedents_str": True,
        "consequents_str": True,
        "support": ":.4f",
        "confidence": ":.2%",
        "lift": ":.2f",
    },
    title="Association Rules: Lift vs Confidence (bubble size = Support)",
    labels={"confidence": "Confidence", "lift": "Lift"},
    opacity=0.8,
)
fig_scatter.update_layout(**PLOTLY, height=420)
st.plotly_chart(fig_scatter, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# TOP PRODUCT BUNDLES
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("Top Product Bundles", "Highest-lift pairings — ready for bundle offers", "🎁"), unsafe_allow_html=True)

top_bundles = rules_f.sort_values("lift", ascending=False).head(8)

bundle_cols = st.columns(2)
for i, (_, row) in enumerate(top_bundles.iterrows()):
    clr = PALETTE[i % len(PALETTE)]
    html = f"""
    <div style="
        background:linear-gradient(135deg,{C['card']},{C['bg2']});
        border:1px solid {C['border']};border-left:4px solid {clr};
        border-radius:12px;padding:1rem 1.2rem;margin-bottom:.8rem;
    ">
      <p style="color:{clr};font-size:.72rem;font-weight:700;
                text-transform:uppercase;margin:0 0 .4rem;">Bundle #{i+1} · Lift {row['lift']:.2f}x</p>
      <p style="color:{C['text']};font-size:.92rem;font-weight:600;margin:0 0 .3rem;">
        🛍️ {row['antecedents_str']}
        <span style="color:{C['text2']};"> → </span>
        🎯 {row['consequents_str']}
      </p>
      <p style="color:{C['text2']};font-size:.78rem;margin:0;">
        Support: {row['support']:.2%}  ·  
        Confidence: {row['confidence']:.1%}  ·  
        <b style="color:{C['warning']};">{row['lift']:.1f}× more likely to buy together</b>
      </p>
    </div>"""
    with bundle_cols[i % 2]:
        st.markdown(html, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# RECOMMENDATION ENGINE
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("Product Recommendation Engine", "Select a product → see what customers buy next", "🤖"), unsafe_allow_html=True)

all_products = sorted(set(
    list(rules["antecedents_str"].unique()) + list(rules["consequents_str"].unique())
))

sel_product = st.selectbox(
    "Select a product to find associations:",
    options=all_products,
    help="Choose any product from the frequent itemsets",
)

if sel_product:
    # Rules where antecedent contains this product
    recs_df = rules[
    rules["antecedents_str"] == sel_product
]
    recs_df = recs_df.sort_values("lift", ascending=False).head(10)

    if not recs_df.empty:
        st.markdown(
            f"""
            <div style="background:{C['card']};border:1px solid {C['primary']}44;
                        border-radius:12px;padding:1.2rem 1.5rem;margin-bottom:1rem;">
              <p style="color:{C['primary']};font-size:.82rem;font-weight:700;margin:0 0 .4rem;">
                🤖 Recommendation Engine Results
              </p>
              <p style="color:{C['text']};font-size:.9rem;margin:0;">
                Customers who buy <b>"{sel_product}"</b> are also likely to buy:
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for j, (_, row) in enumerate(recs_df.iterrows()):
            clr = PALETTE[j % len(PALETTE)]
            st.markdown(
                f"""
                <div style="
                    display:flex;align-items:center;gap:1rem;
                    background:{C['card']};border:1px solid {C['border']};
                    border-radius:10px;padding:.8rem 1.1rem;margin-bottom:.5rem;
                ">
                  <span style="color:{clr};font-size:1.2rem;font-weight:800;
                               min-width:2rem;text-align:center;">#{j+1}</span>
                  <div style="flex:1;">
                    <p style="color:{C['text']};font-size:.9rem;font-weight:600;margin:0;">
                      {row['consequents_str']}
                    </p>
                    <p style="color:{C['text2']};font-size:.75rem;margin:0.2rem 0 0;">
                      Lift: <b style="color:{C['warning']};">{row['lift']:.2f}x</b>  ·  
                      Confidence: {row['confidence']:.0%}  ·  
                      Support: {row['support']:.2%}
                    </p>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        # Top recommendation call-out
        top_rec = recs_df.iloc[0]
        st.markdown(
            insight_card(
                "Top Recommendation",
                f"Customers buying <b>{sel_product}</b> are "
                f"<b style='color:{C['warning']}'>{top_rec['lift']:.1f}×</b> "
                f"more likely to also buy <b>{top_rec['consequents_str']}</b>. "
                f"Bundle these products for a 10–20% uplift in basket value.",
                "🎯", C["success"],
            ),
            unsafe_allow_html=True,
        )
    else:
        st.info(f"No strong associations found for '{sel_product}'. Try lowering the Minimum Lift filter.")

# ─────────────────────────────────────────────────────────────────────────────
# BUSINESS INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(section_header("Business Insights", "", "💡"), unsafe_allow_html=True)

high_lift_rules = rules[rules["lift"] > 3]
best_rule = rules.loc[
    rules["lift"].idxmax()
]

col_a, col_b = st.columns(2)
with col_a:
    st.markdown(insight_card("Cross-Sell Opportunity",
        f"<b>{len(high_lift_rules):,} rules</b> have a lift > 3× — meaning customers are at least "
        f"3 times more likely to buy the consequent when they buy the antecedent. "
        f"These are immediate cross-sell opportunities for checkout recommendations.",
        "📈", C["primary"]), unsafe_allow_html=True)

    st.markdown(insight_card("Strongest Association",
        f"Best rule: <b>{best_rule['antecedents_str']}</b> → <b>{best_rule['consequents_str']}</b> "
        f"with Lift <b>{best_rule['lift']:.2f}×</b> and Confidence {best_rule['confidence']:.0%}. "
        "Feature this bundle prominently on product pages.",
        "🏆", C["warning"]), unsafe_allow_html=True)

with col_b:
    st.markdown(insight_card("Bundle Pricing Strategy",
        "Create dedicated bundle SKUs for the top 5 highest-lift pairs. "
        "Offer a 10–15% bundle discount to drive volume while increasing AOV. "
        "Confidence > 60% pairs are ideal for automated checkout upsell prompts.",
        "🎁", C["success"]), unsafe_allow_html=True)

    st.markdown(insight_card("Email Recommendation Triggers",
        "Use association rules as personalised email triggers: "
        "when a customer purchases item A, automatically send a 'You might also love…' "
        "email featuring the top 3 associated products within 24 hours.",
        "📧", C["info"]), unsafe_allow_html=True)
