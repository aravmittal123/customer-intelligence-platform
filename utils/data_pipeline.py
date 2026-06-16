"""
Customer Intelligence Platform — Data Pipeline
===============================================
Handles: demo generation · data cleaning · RFM · PCA
         KMeans · Hierarchical · DBSCAN · LOF · IsolationForest
         Market Basket (FP-Growth + Apriori)
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage as scipy_linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

try:
    from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
    MLXTEND_OK = True
except ImportError:
    MLXTEND_OK = False

# ─────────────────────────────────────────────────────────────────────────────
# Product catalog with category tags  (drives realistic associations in demo)
# ─────────────────────────────────────────────────────────────────────────────
PRODUCT_CATALOG: list[tuple[str, str, str]] = [
    ("85123A", "WHITE HANGING HEART T-LIGHT HOLDER",  "lights"),
    ("71053",  "WHITE METAL LANTERN",                  "lights"),
    ("21731",  "RED TOADSTOOL LED NIGHT LIGHT",        "lights"),
    ("21730",  "GLASS STAR FROSTED T-LIGHT HOLDER",   "lights"),
    ("84029G", "KNITTED UNION FLAG HOT WATER BOTTLE", "gifts"),
    ("22633",  "HAND WARMER UNION JACK",               "gifts"),
    ("22632",  "HAND WARMER RED POLKA DOT",            "gifts"),
    ("23355",  "HOT WATER BOTTLE TEA AND SYMPATHY",   "gifts"),
    ("22752",  "SET 7 BABUSHKA NESTING BOXES",         "gifts"),
    ("22629",  "SPACEBOY LUNCH BOX",                   "bags"),
    ("22659",  "LUNCH BAG SPACEBOY DESIGN",            "bags"),
    ("22661",  "LUNCH BOX I LOVE LONDON",              "bags"),
    ("20725",  "LUNCH BAG RED RETROSPOT",              "bags"),
    ("20727",  "LUNCH BAG BLACK SKULL",                "bags"),
    ("22697",  "GREEN REGENCY TEACUP AND SAUCER",     "kitchen"),
    ("22698",  "PINK REGENCY TEACUP AND SAUCER",      "kitchen"),
    ("22699",  "ROSES REGENCY TEACUP AND SAUCER",     "kitchen"),
    ("22993",  "SET OF 4 PANTRY JELLY MOULDS",        "kitchen"),
    ("22423",  "REGENCY CAKESTAND 3 TIER",            "kitchen"),
    ("85099B", "JUMBO BAG RED RETROSPOT",              "seasonal"),
    ("47566",  "PARTY BUNTING",                        "seasonal"),
    ("22086",  "PAPER CHAIN KIT 50S CHRISTMAS",       "seasonal"),
    ("23209",  "JUMBO SHOPPER VINTAGE RED PAISLEY",   "seasonal"),
    ("84406B", "CREAM CUPID HEARTS COAT HANGER",      "home"),
    ("21232",  "STRAWBERRY CERAMIC TRINKET BOX",      "home"),
    ("22469",  "HEART OF WICKER SMALL",               "home"),
    ("23254",  "CHILDRENS CUTLERY POLKADOT BLUE",    "kids"),
    ("23255",  "CHILDRENS CUTLERY DOLLY GIRL",       "kids"),
    ("23256",  "CHILDRENS CUTLERY SPACEBOY",         "kids"),
    ("22197",  "POPCORN HOLDER",                      "food"),
]

_BUNDLES: dict[str, list] = {
    cat: [p for p in PRODUCT_CATALOG if p[2] == cat]
    for cat in {p[2] for p in PRODUCT_CATALOG}
}
_BUNDLE_KEYS  = list(_BUNDLES.keys())
_BUNDLE_PROBS = np.array([0.22, 0.18, 0.15, 0.15, 0.13, 0.10, 0.07])
_BUNDLE_PROBS = _BUNDLE_PROBS[: len(_BUNDLE_KEYS)]
_BUNDLE_PROBS /= _BUNDLE_PROBS.sum()

COUNTRIES = (
    ["United Kingdom"] * 82
    + ["Germany"] * 5
    + ["France"] * 3
    + ["Ireland"] * 2
    + ["Spain", "Netherlands", "Belgium", "Switzerland",
       "Portugal", "Australia", "Norway", "Sweden"]
)

# ─────────────────────────────────────────────────────────────────────────────
# Segment-level configs for realistic RFM distributions
# ─────────────────────────────────────────────────────────────────────────────
_SEG_CFG = {
    "vip":   dict(n=130,  recency=(1, 22),   invoices=(20, 42), qty=(5, 22),  price=(4, 13)),
    "loyal": dict(n=820,  recency=(20, 90),  invoices=(6, 20),  qty=(2, 10),  price=(2, 8)),
    "new":   dict(n=560,  recency=(1, 25),   invoices=(1, 3),   qty=(1, 6),   price=(1, 5)),
    "lost":  dict(n=1200, recency=(180, 365),invoices=(1, 6),   qty=(1, 5),   price=(1, 5)),
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. DEMO DATA GENERATOR
# ─────────────────────────────────────────────────────────────────────────────
def generate_demo_data() -> pd.DataFrame:
    """
    Build a synthetic Online Retail II-style DataFrame.
    Creates intentional RFM clusters AND product associations for MBA.
    """
    rng = np.random.default_rng(42)
    snapshot = pd.Timestamp("2011-12-10")
    records: list[dict] = []
    cid = 10_000
    inv_no = 536_000

    for seg, cfg in _SEG_CFG.items():
        for _ in range(cfg["n"]):
            country  = rng.choice(COUNTRIES)
            n_inv    = int(rng.integers(*cfg["invoices"]))
            last_day = int(rng.integers(*cfg["recency"]))

            for i in range(n_inv):
                days_back = last_day + i * int(rng.integers(3, 28))
                inv_date  = snapshot - pd.Timedelta(days=int(days_back))
                inv_date  = inv_date.replace(
                    hour=int(np.clip(rng.normal(11, 2), 8, 18)),
                    minute=int(rng.integers(0, 60)),
                )
                inv = str(inv_no); inv_no += 1

                # Pick a product bundle (creates co-purchase associations)
                bkey = rng.choice(_BUNDLE_KEYS, p=_BUNDLE_PROBS)
                bproducts = _BUNDLES[bkey]
                n_items = min(int(rng.integers(2, 5)), len(bproducts))
                idxs = rng.choice(len(bproducts), size=n_items, replace=False)

                for idx in idxs:
                    sc, desc, _ = bproducts[int(idx)]
                    qty   = int(rng.integers(*cfg["qty"]))
                    price = round(float(rng.uniform(*cfg["price"])), 2)
                    records.append({
                        "Invoice":     inv,
                        "StockCode":   sc,
                        "Description": desc,
                        "Quantity":    qty,
                        "InvoiceDate": inv_date,
                        "Price":       price,
                        "Customer ID": cid,
                        "Country":     country,
                    })
            cid += 1

    df = pd.DataFrame(records)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. CLEANING
# ─────────────────────────────────────────────────────────────────────────────
_BAD_CODES = {"M", "POST", "D", "DOT", "CRUK", "C2", "BANK CHARGES", "AMAZONFEE"}


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove nulls, returns, free items, and system stock codes; add Revenue."""
    df = df.copy()
    df = df.dropna(subset=["Customer ID"])
    df = df[df["Quantity"] > 0]
    df = df[df["Price"] > 0]
    df = df[~df["StockCode"].astype(str).str.upper().isin(_BAD_CODES)]
    # Drop invoices that start with 'C' (cancellations in real data)
    df = df[~df["Invoice"].astype(str).str.startswith("C")]
    df["Revenue"] = df["Quantity"] * df["Price"]
    try:
        df["Customer ID"] = df["Customer ID"].astype(int)
    except Exception:
        pass
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. RFM
# ─────────────────────────────────────────────────────────────────────────────
def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transactions to one row per customer (RFM)."""
    snap = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = (
        df.groupby("Customer ID")
        .agg(
            Recency  =("InvoiceDate", lambda x: (snap - x.max()).days),
            Frequency=("Invoice",     "nunique"),
            Monetary =("Revenue",     "sum"),
        )
        .reset_index()
        .rename(columns={"Customer ID": "CustomerID"})
    )
    return rfm


def scale_rfm(rfm: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """Log1p → StandardScaler on R, F, M."""
    raw  = rfm[["Recency", "Frequency", "Monetary"]].copy()
    logged = np.log1p(raw)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(logged)
    return scaled, scaler


# ─────────────────────────────────────────────────────────────────────────────
# 4. PCA
# ─────────────────────────────────────────────────────────────────────────────
def apply_pca(scaled: np.ndarray):
    """2-component PCA for visualisation; also return full 3-component for scree."""
    pca2 = PCA(n_components=2, random_state=42)
    coords = pca2.fit_transform(scaled)
    pca3 = PCA(n_components=3, random_state=42)
    pca3.fit(scaled)
    loadings = pd.DataFrame(
        pca2.components_,
        columns=["Recency", "Frequency", "Monetary"],
        index=["PC1", "PC2"],
    )
    return coords, pca2, pca3, loadings


# ─────────────────────────────────────────────────────────────────────────────
# 5. CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────
def run_kmeans(scaled: np.ndarray, k: int = 4):
    km = KMeans(n_clusters=k, init="k-means++", n_init=12, random_state=42)
    return km.fit_predict(scaled), km


def run_hierarchical(scaled: np.ndarray, k: int = 4):
    hc = AgglomerativeClustering(n_clusters=k, linkage="ward")
    return hc.fit_predict(scaled), hc


def compute_linkage(scaled: np.ndarray) -> np.ndarray:
    """Ward linkage matrix (scipy) — subsample to ≤300 for speed."""
    s = scaled[:300] if len(scaled) > 300 else scaled
    return scipy_linkage(s, method="ward")


def run_dbscan(scaled: np.ndarray, eps: float = 0.4, min_samples: int = 5):
    db = DBSCAN(eps=eps, min_samples=min_samples)
    return db.fit_predict(scaled), db


# ─────────────────────────────────────────────────────────────────────────────
# 6. ANOMALY DETECTION
# ─────────────────────────────────────────────────────────────────────────────
def run_lof(scaled: np.ndarray, n_neighbors: int = 20, contamination: float = 0.03):
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    return lof.fit_predict(scaled), lof


def run_isolation_forest(scaled: np.ndarray, contamination: float = 0.03):
    iso = IsolationForest(
        contamination=contamination, n_estimators=120, random_state=42
    )
    return iso.fit_predict(scaled), iso


# ─────────────────────────────────────────────────────────────────────────────
# 7. MARKET BASKET
# ─────────────────────────────────────────────────────────────────────────────
def build_basket(df: pd.DataFrame, max_products: int = 60) -> pd.DataFrame:
    """Binary invoice × product matrix, limited to top N products."""
    top = (
        df.groupby("Description")["Invoice"]
        .nunique()
        .nlargest(max_products)
        .index
    )
    sub = df[df["Description"].isin(top)]
    basket = (
        sub.groupby(["Invoice", "Description"])["Quantity"]
        .sum()
        .unstack(fill_value=0)
        .map(lambda x: 1 if x > 0 else 0)
    )
    return basket


def run_market_basket(basket: pd.DataFrame, min_support: float = 0.02):
    """FP-Growth → association rules.  Falls back to Apriori if FPG fails."""
    if not MLXTEND_OK or basket.empty:
        return pd.DataFrame(), pd.DataFrame()
    try:
        freq = fpgrowth(basket, min_support=min_support, use_colnames=True)
    except Exception:
        try:
            freq = apriori(basket, min_support=min_support, use_colnames=True)
        except Exception:
            return pd.DataFrame(), pd.DataFrame()

    if freq.empty:
        return freq, pd.DataFrame()

    try:
        rules = association_rules(freq, metric="lift", min_threshold=1.0)
        rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)
        rules["antecedents_str"] = rules["antecedents"].apply(
            lambda x: ", ".join(sorted(x))
        )
        rules["consequents_str"] = rules["consequents"].apply(
            lambda x: ", ".join(sorted(x))
        )
    except Exception:
        rules = pd.DataFrame()

    return freq, rules


# ─────────────────────────────────────────────────────────────────────────────
# 8. SEGMENT NAMING  (auto-derived from median RFM per cluster)
# ─────────────────────────────────────────────────────────────────────────────
def assign_segment_names(rfm: pd.DataFrame, col: str = "KMeans_Cluster") -> dict:
    """
    Return {cluster_id: label} based on relative RFM profile.
    Labels: 💎 VIP | ⭐ Loyal | 🌱 New | 💤 Lost
    """
    profiles = rfm.groupby(col)[["Recency", "Frequency", "Monetary"]].median()
    med_r = profiles["Recency"].median()
    med_f = profiles["Frequency"].median()
    med_m = profiles["Monetary"].median()

    names: dict = {}
    for cid, row in profiles.iterrows():
        r_good = row["Recency"]  < med_r   # low recency = bought recently
        f_good = row["Frequency"] > med_f
        m_good = row["Monetary"]  > med_m
        score  = int(r_good) + int(f_good) + int(m_good)
        if score == 3:
            names[cid] = "💎 VIP"
        elif score == 2 and (f_good or m_good):
            names[cid] = "⭐ Loyal"
        elif r_good:
            names[cid] = "🌱 New"
        else:
            names[cid] = "💤 Lost"

    # Guarantee uniqueness (fallback if two clusters got the same label)
    seen: dict = {}
    suffixes = ["", " (B)", " (C)", " (D)"]
    final: dict = {}
    for cid, label in names.items():
        idx = seen.get(label, 0)
        final[cid] = label + suffixes[idx]
        seen[label] = idx + 1
    return final


# ─────────────────────────────────────────────────────────────────────────────
# 9. FULL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def run_full_pipeline(df: pd.DataFrame | None = None) -> dict:
    """
    Execute every step in order.
    If df is None, synthetic demo data is generated automatically.
    Returns a single dict consumed by all Streamlit pages.
    """
    if df is None:
        df = generate_demo_data()

    df_clean  = clean_data(df)
    rfm       = compute_rfm(df_clean)
    scaled, scaler = scale_rfm(rfm)
    coords, pca2, pca3, loadings = apply_pca(scaled)

    # ── Clustering ──────────────────────────────────────────────────────────
    km_lbl, km_model = run_kmeans(scaled)
    rfm["KMeans_Cluster"] = km_lbl

    hc_lbl, hc_model = run_hierarchical(scaled)
    rfm["HC_Cluster"] = hc_lbl

    linked = compute_linkage(scaled)        # scipy linkage matrix

    db_lbl, db_model = run_dbscan(scaled)
    rfm["DB_Cluster"] = db_lbl

    # ── Anomaly detection ───────────────────────────────────────────────────
    lof_lbl, _ = run_lof(scaled)
    rfm["LOF_Label"] = lof_lbl             # -1 = outlier

    if_lbl, _ = run_isolation_forest(scaled)
    rfm["IF_Label"] = if_lbl              # -1 = outlier

    # ── PCA coords ──────────────────────────────────────────────────────────
    rfm["PCA1"] = coords[:, 0]
    rfm["PCA2"] = coords[:, 1]

    # ── Segment names ────────────────────────────────────────────────────────
    km_names = assign_segment_names(rfm, "KMeans_Cluster")
    rfm["Segment"]    = rfm["KMeans_Cluster"].map(km_names)

    hc_names = assign_segment_names(rfm, "HC_Cluster")
    rfm["HC_Segment"] = rfm["HC_Cluster"].map(hc_names)

    # ── Market basket ────────────────────────────────────────────────────────
    basket = build_basket(df_clean)
    freq_items, rules = run_market_basket(basket)

    return {
        "df_raw":      df,
        "df_clean":    df_clean,
        "rfm":         rfm,
        "scaled":      scaled,
        "coords":      coords,
        "pca2":        pca2,
        "pca3":        pca3,
        "loadings":    loadings,
        "km_model":    km_model,
        "hc_model":    hc_model,
        "linked":      linked,
        "db_model":    db_model,
        "basket":      basket,
        "freq_items":  freq_items,
        "rules":       rules,
        "km_names":    km_names,
        "hc_names":    hc_names,
        "scaler":      scaler,
    }
