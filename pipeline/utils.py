"""
utils.py — Shared utilities for the multi-city urban heat pipeline.
====================================================================
Central place for configuration loading, column name constants, and
reusable helpers. Every downstream script imports from here rather
than hardcoding paths or column names.
"""

import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# PATH CONSTANTS
# ---------------------------------------------------------------------------
# All paths are relative to the pipeline/ directory
PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PIPELINE_DIR.parent  # isro hack/
CONFIG_PATH = PIPELINE_DIR / "cities_config.json"

# Subdirectories (created on demand)
EXPORTS_DIR = PIPELINE_DIR / "exports"
GRIDS_DIR = PIPELINE_DIR / "grids"
MODELS_DIR = PIPELINE_DIR / "models"
COMPARISON_DIR = PIPELINE_DIR / "comparison"
COMPAT_DIR = PIPELINE_DIR / "compat"
DATA_DIR = PIPELINE_DIR / "data"

for _d in [EXPORTS_DIR, GRIDS_DIR, MODELS_DIR, COMPARISON_DIR, COMPAT_DIR, DATA_DIR]:
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# STANDARDIZED COLUMN NAMES (used by all new-city scripts)
# ---------------------------------------------------------------------------
COL_LST = "LST"
COL_NDVI = "NDVI"
COL_NDWI = "NDWI"
COL_NDBI = "NDBI"
COL_DIST_WATER = "dist_to_water_m"
COL_ROW = "row_index"
COL_COL = "col_index"
COL_LEFT = "left"
COL_TOP = "top"
COL_RIGHT = "right"
COL_BOTTOM = "bottom"
COL_CITY = "city_name"

# Ordered feature list for Model A (4 features, all cities)
PHYSICAL_FEATURES = [COL_NDVI, COL_NDWI, COL_NDBI, COL_DIST_WATER]

# Monotonic constraints matching PHYSICAL_FEATURES order
PHYSICAL_MONOTONE = {
    COL_NDVI: -1,       # more vegetation → never higher heat
    COL_NDWI: -1,       # more water-like → never higher heat
    COL_NDBI: +1,       # more built-up → never lower heat
    COL_DIST_WATER: +1, # farther from water → never lower heat
}

# Target column
TARGET = COL_LST

# Band order in the exported GeoTIFFs
BAND_ORDER = [COL_LST, COL_NDVI, COL_NDWI, COL_NDBI]
BAND_INDEX = {name: i for i, name in enumerate(BAND_ORDER)}

# XGBoost hyperparameters (identical to Mumbai/Delhi, per spec)
XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
)
RANDOM_STATE = 42
TEST_SIZE = 0.2
SHAP_SAMPLE_N = 10_000

# Water detection threshold (NDWI > this → classified as water)
WATER_NDWI_THRESHOLD = 0.2

# Spatial hold-out block size (cells per block dimension)
SPATIAL_BLOCK_SIZE = 400


# ---------------------------------------------------------------------------
# LEGACY COLUMN MAPPINGS (Mumbai / Delhi originals)
# ---------------------------------------------------------------------------
LEGACY_COLUMNS = {
    "Mumbai": {
        "target": "_LST_meanmean",
        "NDVI": "_NDVImean",
        "NDWI": "_ndwimean",
        "NDBI": "_ndbimean",
        "dist_to_water_m": "dist_to_water_m",
        "source_csv": "ward_data_cleaned_with_water_distance.csv",
    },
    "Delhi": {
        "target": "_lstdelhimean",
        "NDVI": "_ndvimean",
        "NDWI": "_ndwimean",
        "NDBI": "_ndbimean",
        "dist_to_water_m": None,  # not present in original Delhi data
        "source_csv": "delhi_cleaned.csv",
    },
}

# City-level context feature columns
CONTEXT_FEATURES = [
    "dist_to_coast_km",
    "elevation_m",
    "latitude",
    "aridity_index",
    "mean_wind_speed_ms",
]
CONTEXT_CATEGORICAL = ["koppen_zone"]


# ---------------------------------------------------------------------------
# CONFIG LOADING
# ---------------------------------------------------------------------------
def load_config(config_path=None):
    """Load cities_config.json and return the full config dict."""
    path = Path(config_path) if config_path else CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_cities(config=None, status_filter=None):
    """Return list of city dicts, optionally filtered by status.

    Parameters
    ----------
    config : dict, optional
        Pre-loaded config. If None, loads from default path.
    status_filter : str or list[str], optional
        Filter cities by status field. E.g. "new" for only new cities,
        ["new", "done"] for all, or None for all.
    """
    if config is None:
        config = load_config()
    cities = config["cities"]
    if status_filter is not None:
        if isinstance(status_filter, str):
            status_filter = [status_filter]
        cities = [c for c in cities if c.get("status") in status_filter]
    return cities


def get_new_cities(config=None):
    """Convenience: return only cities with status='new'."""
    return get_cities(config, status_filter="new")


def get_all_cities(config=None):
    """Convenience: return all 7 cities."""
    return get_cities(config, status_filter=["new", "done"])


# ---------------------------------------------------------------------------
# FILE PATH HELPERS
# ---------------------------------------------------------------------------
def city_export_path(city_name):
    """Path to the city's exported GeoTIFF from GEE."""
    return EXPORTS_DIR / f"{city_name.lower()}_feature_stack_2025.tif"


def city_grid_csv(city_name):
    """Path to the city's grid data CSV (Stage 3 output)."""
    return GRIDS_DIR / f"{city_name.lower()}_grid_data.csv"


def city_grid_water_csv(city_name):
    """Path to the city's grid data with water distance CSV (Stage 4 output)."""
    return GRIDS_DIR / f"{city_name.lower()}_grid_data_with_water_distance.csv"


def city_model_path(city_name, suffix=""):
    """Path to the city's trained model JSON."""
    tag = f"_{suffix}" if suffix else ""
    return MODELS_DIR / f"{city_name.lower()}_lst_model{tag}.json"


def city_metrics_path(city_name, suffix=""):
    """Path to the city's evaluation metrics JSON."""
    tag = f"_{suffix}" if suffix else ""
    return MODELS_DIR / f"{city_name.lower()}_evaluation_metrics{tag}.json"


def city_shap_path(city_name, plot_type, suffix=None):
    """Path to a SHAP plot. plot_type in {'summary', 'waterfall_hotspot', etc.}."""
    tag = f"_{suffix}" if suffix else ""
    return MODELS_DIR / f"{city_name.lower()}{tag}_shap_{plot_type}.png"


def city_compat_csv(city_name):
    """Path to the standardized-column copy for Mumbai/Delhi."""
    return COMPAT_DIR / f"{city_name.lower()}_grid_data_standardized.csv"


def city_context_csv():
    """Path to city_context_features.csv (all 7 cities)."""
    return COMPARISON_DIR / "city_context_features.csv"


# ---------------------------------------------------------------------------
# DATA LOADING HELPERS
# ---------------------------------------------------------------------------
def load_legacy_city_data(city_name):
    """Load Mumbai or Delhi original CSV and rename columns to standardized names.

    Returns a DataFrame with standardized columns (LST, NDVI, NDWI, NDBI, etc.).
    Does NOT modify original files on disk.
    """
    if city_name not in LEGACY_COLUMNS:
        raise ValueError(f"No legacy mapping for '{city_name}'. Use load_city_grid() instead.")

    mapping = LEGACY_COLUMNS[city_name]
    csv_path = PROJECT_ROOT / mapping["source_csv"]

    print(f"Loading legacy {city_name} data from {csv_path}...")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")

    # Build rename mapping: old_name → standardized_name
    rename_map = {
        mapping["target"]: COL_LST,
        mapping["NDVI"]: COL_NDVI,
        mapping["NDWI"]: COL_NDWI,
        mapping["NDBI"]: COL_NDBI,
    }
    if mapping["dist_to_water_m"] is not None:
        rename_map[mapping["dist_to_water_m"]] = COL_DIST_WATER

    df = df.rename(columns=rename_map)

    # Keep only the standardized columns we need
    keep_cols = [COL_ROW, COL_COL, COL_LEFT, COL_TOP, COL_RIGHT, COL_BOTTOM,
                 COL_LST, COL_NDVI, COL_NDWI, COL_NDBI]
    if COL_DIST_WATER in df.columns:
        keep_cols.append(COL_DIST_WATER)

    available = [c for c in keep_cols if c in df.columns]
    df = df[available].copy()
    df[COL_CITY] = city_name

    return df


def load_city_grid(city_name):
    """Load a city's grid CSV (new cities) with standardized column names."""
    csv_path = city_grid_water_csv(city_name)
    if not csv_path.exists():
        # Fall back to grid without water distance
        csv_path = city_grid_csv(city_name)
    if not csv_path.exists():
        raise FileNotFoundError(f"No grid data found for {city_name} at {csv_path}")

    df = pd.read_csv(csv_path, low_memory=False)
    df[COL_CITY] = city_name
    return df


def clean_dataframe(df, city_name="unknown"):
    """Apply standard cleaning to a city's grid DataFrame.

    - Replace infinities with NaN
    - Drop rows with NaN in target or feature columns
    - IQR-based outlier removal on LST (1.5x IQR)
    - Drop rows where LST == 0 (nodata artifact)

    Returns cleaned DataFrame and prints summary.
    """
    n_before = len(df)

    # Replace infinities
    df = df.replace([np.inf, -np.inf], np.nan)

    # Drop rows with NaN in critical columns
    critical = [COL_LST] + [f for f in PHYSICAL_FEATURES if f in df.columns]
    df = df.dropna(subset=critical)

    # Drop LST == 0 (nodata artifact)
    df = df[df[COL_LST] != 0].copy()

    # Physical floor: no Indian city hits 25 C during hot season (Mar-Jun).
    # Values below this are cloud-contamination artifacts from Landsat 8.
    LST_FLOOR = 25.0
    n_cold = (df[COL_LST] < LST_FLOOR).sum()
    if n_cold > 0:
        print(f"  Removing {n_cold:,} pixels with LST < {LST_FLOOR} C (cloud contamination)")
    df = df[df[COL_LST] >= LST_FLOOR].copy()

    # IQR outlier removal on LST
    q1 = df[COL_LST].quantile(0.25)
    q3 = df[COL_LST].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df = df[(df[COL_LST] >= lower) & (df[COL_LST] <= upper)].copy()

    n_after = len(df)
    print(f"  [{city_name}] Cleaning: {n_before:,} → {n_after:,} rows "
          f"({n_before - n_after:,} removed, {100*(n_before-n_after)/max(n_before,1):.1f}%)")
    print(f"  LST range: {df[COL_LST].min():.1f} – {df[COL_LST].max():.1f} °C")

    return df


# ---------------------------------------------------------------------------
# CONSOLE ENCODING FIX (Windows)
# ---------------------------------------------------------------------------
def fix_windows_encoding():
    """Fix Windows console encoding for Unicode output."""
    if sys.platform == "win32":
        if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# PRINT HELPERS
# ---------------------------------------------------------------------------
def print_header(text, char="="):
    """Print a formatted section header."""
    width = max(len(text) + 4, 60)
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}")


def print_subheader(text, char="-"):
    """Print a formatted subsection header."""
    print(f"\n{char * 40}")
    print(f"  {text}")
    print(f"{char * 40}")
