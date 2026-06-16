"""
Customer Intelligence Platform — Home / Data Loader
====================================================
Run with:  streamlit run app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import streamlit as st

from utils.data_pipeline import run_full_pipeline
from utils.styling import CSS, C, PAGE_ICON, PAGE_TITLE, page_header, kpi_card

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        f"""
        <div style="text-align:center;padding:1.2rem 0 1rem;">
          <div style="font-size:2.2rem;">🧠</div>
          <h2 style="color:{C['primary']};font-size:1.1rem;font-weight:800;margin:.2rem 0 .1rem;">
            CIP
          </h2>
          <p style="color:{C['text2']};font-size:.72rem;margin:0;">
            Customer Intelligence Platform
          </p>
        </div>
        <hr style="border-color:{C['border']};margin:.5rem 0 1rem;">
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"<p style='color:{C['text2']};font-size:.78rem;font-weight:700;"
        f"text-transform:uppercase;letter-spacing:.08em;margin-bottom:.5rem;'>"
        f"📂 Data Source</p>",
        unsafe_allow_html=True,
    )

    data_source = st.radio(
        "Choose source",
        ["Use Demo Data", "Upload My Dataset"],
        label_visibility="collapsed",
    )

    if data_source == "Upload My Dataset":
        uploaded = st.file_uploader(
            "Upload .xlsx or .csv",
            type=["xlsx", "xls", "csv"],
            help="Online Retail II format: Invoice · StockCode · Description · Quantity · InvoiceDate · Price · Customer ID · Country",
        )
    else:
        uploaded = None

    st.markdown("<hr style='border-color:#1E2D47;margin:1rem 0;'>", unsafe_allow_html=True)

    run_btn = st.button("🚀  Run Intelligence Engine", use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if "data" in st.session_state:
        d = st.session_state["data"]
        n_cust = len(d["rfm"])
        n_tx   = len(d["df_clean"])
        rev    = d["df_clean"]["Revenue"].sum()
        st.markdown(
            f"""
            <div style="background:{C['card']};border:1px solid {C['border']};
                        border-radius:10px;padding:.8rem 1rem;">
              <p style="color:{C['success']};font-size:.72rem;font-weight:700;
                        text-transform:uppercase;margin:0 0 .5rem;">✅ Pipeline Active</p>
              <p style="color:{C['text2']};font-size:.75rem;margin:.2rem 0;">
                👥 <b style="color:{C['text']};">{n_cust:,}</b> customers</p>
              <p style="color:{C['text2']};font-size:.75rem;margin:.2rem 0;">
                🧾 <b style="color:{C['text']};">{n_tx:,}</b> transactions</p>
              <p style="color:{C['text2']};font-size:.75rem;margin:.2rem 0;">
                💰 <b style="color:{C['text']};">£{rev:,.0f}</b> revenue</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE EXECUTION
# ─────────────────────────────────────────────────────────────────────────────
if run_btn:
    raw_df = None
    if data_source == "Upload My Dataset" and uploaded is not None:
        with st.spinner("Reading uploaded file…"):
            try:
                if uploaded.name.endswith(".csv"):
                    raw_df = pd.read_csv(uploaded)
                else:
                    raw_df = pd.read_excel(uploaded, engine="openpyxl")
            except Exception as e:
                st.error(f"Could not read file: {e}")
                st.stop()

    with st.spinner("🔬 Running full ML pipeline… this may take ~20 seconds on first run"):
        try:
            data = run_full_pipeline(raw_df)
            st.session_state["data"] = data
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            raise

    st.success("✅ Pipeline complete! Navigate using the sidebar.")
    st.balloons()

# ─────────────────────────────────────────────────────────────────────────────
# HOME PAGE CONTENT
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    page_header(
        "Customer Intelligence Platform",
        "AI-powered segmentation · anomaly detection · market basket analysis · business strategy",
        "🧠",
    ),
    unsafe_allow_html=True,
)

if "data" not in st.session_state:
    # ── Welcome / instructions ────────────────────────────────────────────────
    st.markdown(
        f"""
        <div style="background:linear-gradient(135deg,{C['card']},{C['bg2']});
                    border:1px solid {C['border']};border-radius:16px;
                    padding:2rem;margin-bottom:2rem;text-align:center;">
          <p style="font-size:3rem;margin:0 0 .5rem;">🚀</p>
          <h2 style="color:{C['text']};font-size:1.6rem;margin:0 0 .6rem;">
            Ready to launch
          </h2>
          <p style="color:{C['text2']};max-width:560px;margin:0 auto 1.2rem;line-height:1.7;">
            Select <strong style="color:{C['primary']};">Use Demo Data</strong> or upload your own
            Online Retail II dataset, then click
            <strong style="color:{C['primary']};">Run Intelligence Engine</strong> in the sidebar.
          </p>
          <p style="color:{C['text2']};font-size:.82rem;margin:0;">
            ← Choose data source &amp; click the button to begin
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Feature cards ─────────────────────────────────────────────────────────
    cols = st.columns(4)
    features = [
        ("📊", "Executive Dashboard",     C["primary"],  "KPIs, revenue trends, country breakdown, auto-insights"),
        ("🔮", "Customer Segmentation",   C["purple"],   "KMeans + PCA — VIP, Loyal, New, Lost segments"),
        ("🌳", "Hierarchical Analysis",   C["success"],  "Dendrogram, Ward linkage, KMeans comparison"),
        ("🕸️",  "DBSCAN Analysis",         C["warning"],  "Density clustering, noise detection, community maps"),
        ("⚠️",  "Anomaly Detection",       C["danger"],   "DBSCAN + LOF + Isolation Forest, risk scoring"),
        ("🛒", "Market Basket",           C["info"],     "FP-Growth association rules, recommendation engine"),
        ("💼", "Business Recommendations",C["accent"],   "Consulting-grade action plans per segment"),
        ("🔍", "AI-Powered Pipeline",     C["text2"],    "Automated insights, zero manual tuning required"),
    ]

    for i, (icon, title, color, desc) in enumerate(features):
        with cols[i % 4]:
            st.markdown(
                f"""
                <div style="
                    background:{C['card']};border:1px solid {C['border']};
                    border-top:3px solid {color};border-radius:12px;
                    padding:1.2rem;margin-bottom:1rem;
                ">
                  <p style="font-size:1.6rem;margin:0 0 .4rem;">{icon}</p>
                  <p style="color:{color};font-size:.88rem;font-weight:700;margin:0 0 .3rem;">{title}</p>
                  <p style="color:{C['text2']};font-size:.78rem;margin:0;line-height:1.5;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Dataset info ──────────────────────────────────────────────────────────
    with st.expander("ℹ️  Expected dataset format (Online Retail II)"):
        st.markdown(
            """
| Column | Type | Description |
|---|---|---|
| `Invoice` | str | Invoice number (C-prefix = cancellation) |
| `StockCode` | str | Product code |
| `Description` | str | Product name |
| `Quantity` | int | Units per transaction |
| `InvoiceDate` | datetime | Transaction timestamp |
| `Price` | float | Unit price (£) |
| `Customer ID` | float/int | Unique customer identifier |
| `Country` | str | Country of customer |

You can download the **Online Retail II** dataset from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Online+Retail+II).
            """
        )

else:
    # ── Quick overview when pipeline is ready ─────────────────────────────────
    d    = st.session_state["data"]
    rfm  = d["rfm"]
    df   = d["df_clean"]
    rev  = df["Revenue"].sum()
    top  = df.groupby("Country")["Revenue"].sum().idxmax()

    st.markdown("### 📌 Quick Stats")
    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        ("Total Revenue",    f"£{rev:,.0f}",        "💰", C["primary"]),
        ("Customers",        f"{len(rfm):,}",        "👥", C["purple"]),
        ("Transactions",     f"{len(df):,}",         "🧾", C["success"]),
        ("Avg Order Value",  f"£{df.groupby('Invoice')['Revenue'].sum().mean():,.2f}", "💳", C["warning"]),
        ("Top Market",       top,                    "🌍", C["info"]),
    ]
    for col, (lbl, val, ico, clr) in zip([c1, c2, c3, c4, c5], cards):
        with col:
            st.markdown(kpi_card(lbl, val, ico, clr), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("👈  Use the **sidebar navigation** to explore all 7 analysis pages.")

    # Segment summary
    seg_counts = rfm["Segment"].value_counts()
    st.markdown("### 🔮 Segment Overview")
    seg_cols = st.columns(len(seg_counts))
    seg_colors = {
        "💎 VIP": C["primary"], "⭐ Loyal": C["success"],
        "🌱 New": C["warning"], "💤 Lost": C["danger"],
    }
    for col, (seg, cnt) in zip(seg_cols, seg_counts.items()):
        clr = next((v for k, v in seg_colors.items() if k in str(seg)), C["text2"])
        pct = cnt / len(rfm) * 100
        with col:
            st.markdown(
                kpi_card(str(seg), f"{cnt:,}", "👤", clr, f"{pct:.1f}% of base"),
                unsafe_allow_html=True,
            )
