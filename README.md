# 🧠 Customer Intelligence Platform

> **Production-grade SaaS-style dashboard** for unsupervised customer analytics —
> built with Streamlit, scikit-learn, mlxtend, and Plotly.

---

## ✨ Features

| Page                        | Module                | What it delivers                                                          |
| --------------------------- | --------------------- | ------------------------------------------------------------------------- |
| 🏠 Home                     | Data Loader           | Upload your own dataset or use built-in synthetic demo data               |
| 📊 Executive Dashboard      | Business Intelligence | KPIs, revenue trends, geographic analysis, auto-generated insights        |
| 🔮 Customer Segmentation    | KMeans + PCA          | 4-segment RFM clustering with radar profiles and CRM recommendations      |
| 🌳 Hierarchical Analysis    | Agglomerative HC      | Dendrogram, Ward linkage, KMeans vs HC Sankey comparison                  |
| 🕸️ DBSCAN Analysis        | Density Clustering    | Natural communities, noise detection, parameter sensitivity tool          |
| ⚠️ Anomaly Detection      | DBSCAN + LOF + IF     | Triple-algorithm consensus, Venn overlap, risk-scored anomaly table       |
| 🛒 Market Basket            | FP-Growth + Apriori   | Association rules, product bundles, interactive recommendation engine     |
| 💼 Business Recommendations | Strategy Center       | Consulting-grade playbooks, revenue projections, executive top-10 actions |

---

## 🚀 Quick Start

### 1 — Clone / download

```bash
git clone https://github.com/your-org/customer-intelligence-platform.git
cd customer-intelligence-platform
```

### 2 — Create virtual environment

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### 4 — Run

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.
Select **Use Demo Data** → click **🚀 Run Intelligence Engine** → explore all 7 pages.

---

## 📂 Project Structure

```
customer_intelligence_platform/
│
├── app.py                          ← Home page & pipeline launcher
│
├── pages/
│   ├── 1_Executive_Dashboard.py   ← KPIs, revenue, country, insights
│   ├── 2_Customer_Segmentation.py ← KMeans, PCA, segment profiles
│   ├── 3_Hierarchical_Analysis.py ← Dendrogram, HC vs KMeans
│   ├── 4_DBSCAN_Analysis.py       ← Density clusters, noise
│   ├── 5_Anomaly_Detection.py     ← LOF, IsolationForest, risk table
│   ├── 6_Market_Basket_Analysis.py← Association rules, recommender
│   └── 7_Business_Recommendations.py ← Strategy, projections, top-10
│
├── utils/
│   ├── __init__.py
│   ├── data_pipeline.py           ← Full ML pipeline (clean→RFM→cluster→MBA)
│   ├── styling.py                 ← CSS, colors, Plotly theme, HTML builders
│   └── model_io.py                ← Save / load all trained artefacts
│
├── models/                        ← Persisted joblib / npy / parquet files
├── data/                          ← Place your raw dataset here
├── assets/                        ← Logo, icons (optional)
│
├── requirements.txt
└── README.md
```

---

## 📥 Dataset Format

The platform is designed for the **Online Retail II** dataset format.

| Column          | Type      | Notes                                                                            |
| --------------- | --------- | -------------------------------------------------------------------------------- |
| `Invoice`     | str       | Invoice number — rows starting with**C** are cancellations (auto-removed) |
| `StockCode`   | str       | Product code                                                                     |
| `Description` | str       | Product name                                                                     |
| `Quantity`    | int       | Units — rows ≤ 0 are filtered out                                              |
| `InvoiceDate` | datetime  | Transaction timestamp                                                            |
| `Price`       | float     | Unit price (£) — rows ≤ 0 are filtered out                                    |
| `Customer ID` | float/int | Unique customer ID — rows with NaN are dropped                                  |
| `Country`     | str       | Customer country                                                                 |

**Download the real dataset:**
🔗 [UCI ML Repository — Online Retail II](https://archive.ics.uci.edu/ml/datasets/Online+Retail+II)

---

## 🤖 ML Pipeline Overview

```
Raw Data
   │
   ▼
Data Cleaning
   ├── Drop NaN Customer IDs
   ├── Remove returns (Quantity ≤ 0, Price ≤ 0)
   ├── Filter system stock codes
   └── Engineer Revenue = Quantity × Price
   │
   ▼
RFM Feature Engineering
   ├── Recency  = days since last purchase
   ├── Frequency = unique invoices
   └── Monetary  = total revenue
   │
   ▼
Preprocessing
   ├── log1p transform (handle skew)
   └── StandardScaler
   │
   ▼
PCA (2 components, 3 for scree)
   │
   ├──▶ KMeans (k=4, k-means++ init)
   ├──▶ Agglomerative Clustering (Ward linkage)
   ├──▶ DBSCAN (eps=0.4, min_samples=5)
   ├──▶ Local Outlier Factor (contamination=3%)
   └──▶ Isolation Forest (contamination=3%)
   │
   ▼
Market Basket
   ├── Build invoice × product binary matrix
   ├── FP-Growth (min_support=0.02) → frequent itemsets
   └── Association Rules (metric=lift, threshold=1.0)
   │
   ▼
Streamlit Dashboard (7 pages)
```

---

## 💾 Model Persistence

Save all trained artefacts after running the pipeline:

```python
from utils.model_io import save_pipeline, load_pipeline

# Save (run once after pipeline execution)
save_pipeline(st.session_state["data"])

# Load in subsequent sessions (skips re-training)
data = load_pipeline()
st.session_state["data"] = data
```

Artefacts stored in `models/`:

| File                              | Contents                        |
| --------------------------------- | ------------------------------- |
| `km_model.joblib`               | Trained KMeans                  |
| `hc_model.joblib`               | Trained AgglomerativeClustering |
| `db_model.joblib`               | Trained DBSCAN                  |
| `scaler.joblib`                 | Fitted StandardScaler           |
| `pca2.joblib` / `pca3.joblib` | Fitted PCA objects              |
| `scaled.npy`                    | Scaled RFM matrix               |
| `coords.npy`                    | 2D PCA coordinates              |
| `linked.npy`                    | Scipy linkage matrix            |
| `rfm.parquet`                   | Master customer table           |
| `rules.parquet`                 | Association rules               |

---

## ☁️ Deployment

### Streamlit Community Cloud (free, fastest)

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repo, set main file to `app.py`.
4. Click **Deploy** — done in ~2 minutes.

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
```

```bash
docker build -t cip .
docker run -p 8501:8501 cip
```

### Render / Railway / Fly.io

Set the start command to:

```
streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
```

---

## ⚙️ Configuration

Key parameters in `utils/data_pipeline.py`:

| Parameter              | Default  | Description                                |
| ---------------------- | -------- | ------------------------------------------ |
| `KMeans k`           | `4`    | Number of customer segments                |
| `DBSCAN eps`         | `0.4`  | Neighbourhood radius                       |
| `DBSCAN min_samples` | `5`    | Core point density threshold               |
| `LOF contamination`  | `3%`   | Expected outlier fraction                  |
| `IF contamination`   | `3%`   | Isolation Forest anomaly rate              |
| `MBA min_support`    | `0.02` | Minimum transaction frequency for itemsets |
| `MBA min_lift`       | `1.0`  | Minimum rule strength                      |

---

## 🛠 Tech Stack

| Layer         | Library         | Version          |
| ------------- | --------------- | ---------------- |
| UI            | Streamlit       | ≥ 1.35          |
| Visualisation | Plotly          | ≥ 5.18          |
| Data          | pandas, numpy   | ≥ 2.0 / ≥ 1.24 |
| ML            | scikit-learn    | ≥ 1.3           |
| Market Basket | mlxtend         | ≥ 0.23          |
| Hierarchical  | scipy           | ≥ 1.11          |
| Persistence   | joblib, pyarrow | ≥ 1.3 / ≥ 14   |

---

## 📄 License

MIT — free for commercial and personal use.

---

## 🙋 Support

Open an issue on GitHub or reach out at **your@email.com**.
