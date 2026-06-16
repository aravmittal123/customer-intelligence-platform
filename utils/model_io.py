"""
Customer Intelligence Platform — Model I/O
===========================================
Persist and reload all trained pipeline artefacts.

Usage
-----
from utils.model_io import save_pipeline, load_pipeline

# Save after running the pipeline
save_pipeline(st.session_state["data"])

# Load in a new session
data = load_pipeline()
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Default storage path ───────────────────────────────────────────────────────
MODEL_DIR = Path(__file__).parent.parent / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Artefacts persisted as individual joblib files
_JOBLIB_KEYS = [
    "km_model",   # KMeans
    "hc_model",   # AgglomerativeClustering
    "db_model",   # DBSCAN
    "scaler",     # StandardScaler
    "pca2",       # PCA (2 components)
    "pca3",       # PCA (3 components)
]

# NumPy arrays saved separately
_NUMPY_KEYS = [
    "scaled",    # Scaled RFM matrix
    "coords",    # PCA 2D coordinates
    "linked",    # Scipy linkage matrix
]

# DataFrames saved as parquet
_PARQUET_KEYS = [
    "rfm",       # Master customer table
    "df_clean",  # Cleaned transaction log
    "rules",     # Association rules
    "freq_items",# Frequent itemsets
    "loadings",  # PCA loadings DataFrame
]

# Plain Python dicts saved as pickle
_PICKLE_KEYS = [
    "km_names",  # {cluster_id: label}
    "hc_names",
]


# ─────────────────────────────────────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────────────────────────────────────
def save_pipeline(data: dict, out_dir: Path | str = MODEL_DIR) -> None:
    """
    Persist every artefact in *data* to *out_dir*.

    Parameters
    ----------
    data    : the dict returned by ``run_full_pipeline``
    out_dir : directory to write files into (created if absent)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # sklearn objects
    for key in _JOBLIB_KEYS:
        if key in data and data[key] is not None:
            path = out_dir / f"{key}.joblib"
            joblib.dump(data[key], path, compress=3)
            logger.info("Saved %s → %s", key, path)

    # NumPy arrays
    for key in _NUMPY_KEYS:
        if key in data and data[key] is not None:
            path = out_dir / f"{key}.npy"
            np.save(str(path), data[key])
            logger.info("Saved %s → %s", key, path)

    # DataFrames
    for key in _PARQUET_KEYS:
        if key in data and isinstance(data[key], pd.DataFrame) and not data[key].empty:
            path = out_dir / f"{key}.parquet"
            data[key].to_parquet(str(path), index=False)
            logger.info("Saved %s → %s", key, path)

    # Plain Python objects
    for key in _PICKLE_KEYS:
        if key in data and data[key] is not None:
            path = out_dir / f"{key}.pkl"
            with open(path, "wb") as fh:
                pickle.dump(data[key], fh)
            logger.info("Saved %s → %s", key, path)

    # Raw transaction DataFrame (too big for parquet? use it anyway)
    if "df_raw" in data and isinstance(data["df_raw"], pd.DataFrame):
        path = out_dir / "df_raw.parquet"
        data["df_raw"].to_parquet(str(path), index=False)

    print(f"✅ Pipeline saved to {out_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────────────────────────────────────
def load_pipeline(out_dir: Path | str = MODEL_DIR) -> dict:
    """
    Reload all artefacts from *out_dir*.

    Returns
    -------
    dict matching the structure returned by ``run_full_pipeline``
    """
    out_dir = Path(out_dir)
    data: dict = {}

    for key in _JOBLIB_KEYS:
        path = out_dir / f"{key}.joblib"
        if path.exists():
            data[key] = joblib.load(path)

    for key in _NUMPY_KEYS:
        path = out_dir / f"{key}.npy"
        if path.exists():
            data[key] = np.load(str(path), allow_pickle=False)

    for key in _PARQUET_KEYS:
        path = out_dir / f"{key}.parquet"
        if path.exists():
            data[key] = pd.read_parquet(str(path))

    for key in _PICKLE_KEYS:
        path = out_dir / f"{key}.pkl"
        if path.exists():
            with open(path, "rb") as fh:
                data[key] = pickle.load(fh)

    raw_path = out_dir / "df_raw.parquet"
    if raw_path.exists():
        data["df_raw"] = pd.read_parquet(str(raw_path))

    if not data:
        raise FileNotFoundError(
            f"No saved pipeline found in {out_dir}. "
            "Run the pipeline first via the Home page."
        )

    print(f"✅ Pipeline loaded from {out_dir}/  ({len(data)} artefacts)")
    return data


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE: list saved artefacts
# ─────────────────────────────────────────────────────────────────────────────
def list_artefacts(out_dir: Path | str = MODEL_DIR) -> list[str]:
    out_dir = Path(out_dir)
    if not out_dir.exists():
        return []
    return sorted(p.name for p in out_dir.iterdir() if p.is_file())


def artefact_sizes(out_dir: Path | str = MODEL_DIR) -> dict[str, str]:
    out_dir = Path(out_dir)
    result = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            size = p.stat().st_size
            if size >= 1_048_576:
                result[p.name] = f"{size/1_048_576:.1f} MB"
            elif size >= 1024:
                result[p.name] = f"{size/1024:.1f} KB"
            else:
                result[p.name] = f"{size} B"
    return result
