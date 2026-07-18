"""
grid_extract.py — Stage 3: Extract per-pixel data from GeoTIFFs to CSV grids.
================================================================================
For each city with status='new' in cities_config.json:
  1. Opens the city's raster (4-band GeoTIFF: LST, NDVI, NDWI, NDBI)
  2. Iterates over valid pixels (LST != nodata and LST != 0)
  3. Computes UTM coordinates from the raster transform
  4. Saves to a standardized grid CSV

Also creates standardized copies of Mumbai and Delhi legacy CSVs.
"""

import sys
import numpy as np
import pandas as pd
import rasterio

from utils import (
    fix_windows_encoding,
    print_header,
    print_subheader,
    get_new_cities,
    city_export_path,
    city_grid_csv,
    BAND_ORDER,
    COL_ROW,
    COL_COL,
    COL_LEFT,
    COL_TOP,
    COL_RIGHT,
    COL_BOTTOM,
    COL_LST,
    COL_NDVI,
    COL_NDWI,
    COL_NDBI,
    COL_DIST_WATER,
    LEGACY_COLUMNS,
    PROJECT_ROOT,
    COMPAT_DIR,
)


# ---------------------------------------------------------------------------
# Core extraction: GeoTIFF → CSV
# ---------------------------------------------------------------------------
def extract_city_grid(city_cfg):
    """Extract per-pixel data from a city's 4-band GeoTIFF into a DataFrame.

    Parameters
    ----------
    city_cfg : dict
        City entry from cities_config.json (must have 'name' key).

    Returns
    -------
    pd.DataFrame
        Grid DataFrame saved to GRIDS_DIR.
    """
    city_name = city_cfg["name"]
    raster_path = city_export_path(city_name)

    print_subheader(f"Processing {city_name}")
    print(f"  Raster: {raster_path}")

    if not raster_path.exists():
        print(f"  [SKIP] Raster not found: {raster_path}")
        return None

    with rasterio.open(raster_path) as src:
        # Read all 4 bands: LST(1), NDVI(2), NDWI(3), NDBI(4)
        bands = src.read()  # shape: (n_bands, height, width)
        transform = src.transform
        nodata = src.nodata
        height, width = src.height, src.width

        print(f"  Raster size: {width} x {height} ({width * height:,} pixels)")
        print(f"  Bands: {src.count}, NoData: {nodata}")
        print(f"  CRS: {src.crs}")

    # Extract band data
    lst_band = bands[0]
    ndvi_band = bands[1]
    ndwi_band = bands[2]
    ndbi_band = bands[3]

    # Build validity mask: LST is not nodata AND LST != 0
    valid_mask = (lst_band != 0)
    if nodata is not None:
        valid_mask &= (lst_band != nodata)

    valid_rows, valid_cols = np.where(valid_mask)
    n_valid = len(valid_rows)
    n_total = width * height

    print(f"  Valid pixels: {n_valid:,} / {n_total:,} "
          f"({100 * n_valid / max(n_total, 1):.1f}%)")

    if n_valid == 0:
        print(f"  [WARN] No valid pixels found for {city_name}!")
        return None

    # Compute UTM coordinates for each valid pixel
    # rasterio transform: (col, row) → (x, y) for pixel upper-left corner
    # Pixel (r, c) has:
    #   left  = transform.c + c * transform.a
    #   top   = transform.f + r * transform.e
    #   right = left + transform.a   (pixel_size_x)
    #   bottom = top + transform.e   (pixel_size_y, negative for north-up)
    pixel_size_x = transform.a
    pixel_size_y = transform.e  # negative for north-up rasters

    lefts = transform.c + valid_cols * pixel_size_x
    tops = transform.f + valid_rows * pixel_size_y
    rights = lefts + pixel_size_x
    bottoms = tops + pixel_size_y

    # Build DataFrame
    df = pd.DataFrame({
        COL_ROW: valid_rows,
        COL_COL: valid_cols,
        COL_LEFT: lefts,
        COL_TOP: tops,
        COL_RIGHT: rights,
        COL_BOTTOM: bottoms,
        COL_LST: lst_band[valid_rows, valid_cols],
        COL_NDVI: ndvi_band[valid_rows, valid_cols],
        COL_NDWI: ndwi_band[valid_rows, valid_cols],
        COL_NDBI: ndbi_band[valid_rows, valid_cols],
    })

    # Save to grid CSV
    out_path = city_grid_csv(city_name)
    df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path} ({len(df):,} rows)")

    # Print summary
    print(f"  LST range: {df[COL_LST].min():.2f} – {df[COL_LST].max():.2f}")
    print(f"  BBox (UTM): "
          f"X=[{df[COL_LEFT].min():.1f}, {df[COL_RIGHT].max():.1f}]  "
          f"Y=[{df[COL_BOTTOM].min():.1f}, {df[COL_TOP].max():.1f}]")

    return df


# ---------------------------------------------------------------------------
# Standardize Mumbai legacy CSV
# ---------------------------------------------------------------------------
def standardize_mumbai():
    """Read Mumbai's original CSV and save a standardized copy."""
    print_subheader("Standardizing Mumbai legacy data")

    mapping = LEGACY_COLUMNS["Mumbai"]
    src_path = PROJECT_ROOT / mapping["source_csv"]
    print(f"  Source: {src_path}")

    if not src_path.exists():
        print(f"  [SKIP] Source CSV not found: {src_path}")
        return None

    df = pd.read_csv(src_path, low_memory=False)
    print(f"  Loaded: {len(df):,} rows, {len(df.columns)} columns")

    # Rename columns: legacy names → standardized names
    rename_map = {
        mapping["target"]: COL_LST,      # _LST_meanmean → LST
        mapping["NDVI"]: COL_NDVI,        # _NDVImean → NDVI
        mapping["NDWI"]: COL_NDWI,        # _ndwimean → NDWI
        mapping["NDBI"]: COL_NDBI,        # _ndbimean → NDBI
        # dist_to_water_m stays as is (same name)
    }
    df = df.rename(columns=rename_map)

    # Keep only standardized columns
    keep_cols = [
        COL_ROW, COL_COL, COL_LEFT, COL_TOP, COL_RIGHT, COL_BOTTOM,
        COL_LST, COL_NDVI, COL_NDWI, COL_NDBI, COL_DIST_WATER,
    ]
    available = [c for c in keep_cols if c in df.columns]
    missing = [c for c in keep_cols if c not in df.columns]
    if missing:
        print(f"  [WARN] Missing columns: {missing}")

    df = df[available].copy()

    out_path = COMPAT_DIR / "mumbai_grid_data_standardized.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path} ({len(df):,} rows, cols={list(df.columns)})")

    return df


# ---------------------------------------------------------------------------
# Standardize Delhi legacy CSV
# ---------------------------------------------------------------------------
def standardize_delhi():
    """Read Delhi's original CSV and save a standardized copy."""
    print_subheader("Standardizing Delhi legacy data")

    mapping = LEGACY_COLUMNS["Delhi"]
    src_path = PROJECT_ROOT / mapping["source_csv"]
    print(f"  Source: {src_path}")

    if not src_path.exists():
        print(f"  [SKIP] Source CSV not found: {src_path}")
        return None

    df = pd.read_csv(src_path, low_memory=False)
    print(f"  Loaded: {len(df):,} rows, {len(df.columns)} columns")

    # Rename columns: legacy names → standardized names
    rename_map = {
        mapping["target"]: COL_LST,      # _lstdelhimean → LST
        mapping["NDVI"]: COL_NDVI,        # _ndvimean → NDVI
        mapping["NDWI"]: COL_NDWI,        # _ndwimean → NDWI
        mapping["NDBI"]: COL_NDBI,        # _ndbimean → NDBI
    }
    df = df.rename(columns=rename_map)

    # Keep only standardized columns (no dist_to_water_m for Delhi)
    keep_cols = [
        COL_ROW, COL_COL, COL_LEFT, COL_TOP, COL_RIGHT, COL_BOTTOM,
        COL_LST, COL_NDVI, COL_NDWI, COL_NDBI,
    ]
    available = [c for c in keep_cols if c in df.columns]
    missing = [c for c in keep_cols if c not in df.columns]
    if missing:
        print(f"  [WARN] Missing columns: {missing}")

    df = df[available].copy()

    out_path = COMPAT_DIR / "delhi_grid_data_standardized.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path} ({len(df):,} rows, cols={list(df.columns)})")

    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    fix_windows_encoding()
    print_header("Stage 3: Grid Extraction from GeoTIFF Rasters")

    # --- Process new cities from config ---
    new_cities = get_new_cities()
    print(f"\nFound {len(new_cities)} cities with status='new': "
          f"{[c['name'] for c in new_cities]}")

    results = {}
    for city_cfg in new_cities:
        df = extract_city_grid(city_cfg)
        if df is not None:
            results[city_cfg["name"]] = len(df)

    # --- Standardize legacy cities ---
    standardize_mumbai()
    standardize_delhi()

    # --- Final summary ---
    print_header("Stage 3 Summary")
    for name, count in results.items():
        print(f"  {name:15s}: {count:>10,} valid pixels extracted")
    print("\nStage 3 complete.")


if __name__ == "__main__":
    main()
