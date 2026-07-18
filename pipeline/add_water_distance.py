"""
add_water_distance.py — Stage 4: Compute distance to nearest water body.
==========================================================================
For each city with status='new':
  1. Opens the city's raster, reads the NDWI band
  2. Creates a water mask (NDWI > 0.2)
  3. Computes Euclidean distance transform (in metres)
  4. Joins the distance to the grid CSV and saves with water distance column

Also computes water distance for Delhi using a reconstructed grid from the
standardized CSV (since Delhi has no exported raster).
"""

import sys
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import distance_transform_edt

from utils import (
    fix_windows_encoding,
    print_header,
    print_subheader,
    get_new_cities,
    city_export_path,
    city_grid_csv,
    city_grid_water_csv,
    WATER_NDWI_THRESHOLD,
    BAND_INDEX,
    COL_ROW,
    COL_COL,
    COL_LEFT,
    COL_TOP,
    COL_NDWI,
    COL_DIST_WATER,
    COMPAT_DIR,
)


# ---------------------------------------------------------------------------
# Water distance for raster-based cities (new cities)
# ---------------------------------------------------------------------------
def compute_water_distance_raster(city_cfg):
    """Compute dist_to_water_m from the city's raster NDWI band.

    Parameters
    ----------
    city_cfg : dict
        City entry from cities_config.json.

    Returns
    -------
    pd.DataFrame or None
        Grid DataFrame with dist_to_water_m added.
    """
    city_name = city_cfg["name"]
    raster_path = city_export_path(city_name)

    print_subheader(f"Processing {city_name}")
    print(f"  Raster: {raster_path}")

    if not raster_path.exists():
        print(f"  [SKIP] Raster not found: {raster_path}")
        return None

    # --- Read NDWI band from raster ---
    ndwi_band_idx = BAND_INDEX[COL_NDWI]  # 0-indexed band number
    with rasterio.open(raster_path) as src:
        ndwi = src.read(ndwi_band_idx + 1)  # rasterio uses 1-based band indexing
        transform = src.transform
        height, width = src.height, src.width

    # Pixel sizes from the transform (Y is typically negative for north-up)
    pixel_size_x = abs(transform.a)
    pixel_size_y = abs(transform.e)
    print(f"  Raster size: {width} x {height}")
    print(f"  Pixel size: {pixel_size_x:.1f}m x {pixel_size_y:.1f}m")

    # --- Water mask: NDWI > threshold ---
    water_mask = ndwi > WATER_NDWI_THRESHOLD
    n_water = int(water_mask.sum())
    water_area_km2 = n_water * pixel_size_x * pixel_size_y / 1e6
    print(f"  Water pixels: {n_water:,}")
    print(f"  Water area: {water_area_km2:.2f} sq km")

    # --- Euclidean distance transform ---
    # distance_transform_edt computes distance from each 0-cell to nearest 1-cell
    # We want distance from non-water to nearest water, so invert the mask:
    #   non-water pixels (mask=False → 1) get distance computed
    #   water pixels (mask=True → 0) get distance = 0
    distance_grid = distance_transform_edt(
        ~water_mask,
        sampling=(pixel_size_y, pixel_size_x),
    )

    dist_min = distance_grid.min()
    dist_max = distance_grid.max()
    print(f"  Distance range: {dist_min:.1f}m – {dist_max:.1f}m")

    # --- Load grid CSV and attach distance ---
    grid_path = city_grid_csv(city_name)
    if not grid_path.exists():
        print(f"  [SKIP] Grid CSV not found: {grid_path}")
        print(f"         Run grid_extract.py (Stage 3) first.")
        return None

    df = pd.read_csv(grid_path, low_memory=False)
    print(f"  Grid CSV: {len(df):,} rows")

    # Look up distance for each row using row_index, col_index
    row_idx = df[COL_ROW].values.astype(int)
    col_idx = df[COL_COL].values.astype(int)
    df[COL_DIST_WATER] = distance_grid[row_idx, col_idx]

    # --- Save ---
    out_path = city_grid_water_csv(city_name)
    df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path}")

    # --- Sanity checks ---
    print(f"\n  Sanity checks for {city_name}:")
    print(f"    dist_to_water_m  min = {df[COL_DIST_WATER].min():.1f}m  "
          f"(should be 0)")
    print(f"    dist_to_water_m  max = {df[COL_DIST_WATER].max():.1f}m")
    print(f"    dist_to_water_m mean = {df[COL_DIST_WATER].mean():.1f}m")
    print(f"    Compare: Mumbai reference ~163.6 sq km water area")

    return df


# ---------------------------------------------------------------------------
# Water distance for Delhi (no raster — reconstruct grid from CSV)
# ---------------------------------------------------------------------------
def compute_water_distance_delhi():
    """Compute dist_to_water_m for Delhi using the standardized CSV.

    Since Delhi has no exported raster, we reconstruct a 2D NDWI grid from
    the row_index/col_index columns in the standardized CSV, then apply the
    same water mask + distance transform approach.
    """
    print_subheader("Processing Delhi (from standardized CSV)")

    csv_path = COMPAT_DIR / "delhi_grid_data_standardized.csv"
    if not csv_path.exists():
        print(f"  [SKIP] Delhi standardized CSV not found: {csv_path}")
        print(f"         Run grid_extract.py (Stage 3) first.")
        return None

    df = pd.read_csv(csv_path, low_memory=False)
    print(f"  Loaded: {len(df):,} rows")

    # Reconstruct 2D grid dimensions
    max_row = df[COL_ROW].max()
    max_col = df[COL_COL].max()
    grid_height = int(max_row) + 1
    grid_width = int(max_col) + 1
    print(f"  Reconstructed grid: {grid_width} x {grid_height}")

    # Build 2D NDWI array (fill with NaN for missing pixels)
    ndwi_grid = np.full((grid_height, grid_width), np.nan, dtype=np.float64)
    row_idx = df[COL_ROW].values.astype(int)
    col_idx = df[COL_COL].values.astype(int)
    ndwi_grid[row_idx, col_idx] = df[COL_NDWI].values

    # Water mask
    water_mask = ndwi_grid > WATER_NDWI_THRESHOLD
    n_water = int(water_mask.sum())

    # Estimate pixel size from the coordinate columns
    # Use the difference between consecutive left values for X,
    # and consecutive top values for Y
    unique_cols = np.sort(df[COL_COL].unique())
    unique_rows = np.sort(df[COL_ROW].unique())

    if len(unique_cols) > 1:
        # Get the left coordinates for consecutive column indices
        col_lefts = df.groupby(COL_COL)[COL_LEFT].first().sort_index()
        diffs = col_lefts.diff().dropna()
        pixel_size_x = abs(diffs.median())
    else:
        # Fallback: use right - left from a single pixel
        pixel_size_x = abs(df[COL_RIGHT].iloc[0] - df[COL_LEFT].iloc[0])

    if len(unique_rows) > 1:
        row_tops = df.groupby(COL_ROW)[COL_TOP].first().sort_index()
        diffs = row_tops.diff().dropna()
        pixel_size_y = abs(diffs.median())
    else:
        pixel_size_y = abs(df[COL_TOP].iloc[0] - df[COL_BOTTOM].iloc[0])

    print(f"  Estimated pixel size: {pixel_size_x:.1f}m x {pixel_size_y:.1f}m")

    water_area_km2 = n_water * pixel_size_x * pixel_size_y / 1e6
    print(f"  Water pixels: {n_water:,}")
    print(f"  Water area: {water_area_km2:.2f} sq km")

    # Distance transform
    distance_grid = distance_transform_edt(
        ~water_mask,
        sampling=(pixel_size_y, pixel_size_x),
    )

    # Map distance back to DataFrame rows
    df[COL_DIST_WATER] = distance_grid[row_idx, col_idx]

    # Save (overwrite the standardized CSV with the new column)
    df.to_csv(csv_path, index=False)
    print(f"  Saved (overwritten): {csv_path}")

    # Sanity checks
    print(f"\n  Sanity checks for Delhi:")
    print(f"    dist_to_water_m  min = {df[COL_DIST_WATER].min():.1f}m  "
          f"(should be 0)")
    print(f"    dist_to_water_m  max = {df[COL_DIST_WATER].max():.1f}m")
    print(f"    dist_to_water_m mean = {df[COL_DIST_WATER].mean():.1f}m")
    print(f"    Compare: Mumbai reference ~163.6 sq km water area")

    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    fix_windows_encoding()
    print_header("Stage 4: Water Distance Computation")

    # --- Process new cities ---
    new_cities = get_new_cities()
    print(f"\nFound {len(new_cities)} cities with status='new': "
          f"{[c['name'] for c in new_cities]}")

    results = {}
    for city_cfg in new_cities:
        df = compute_water_distance_raster(city_cfg)
        if df is not None:
            results[city_cfg["name"]] = len(df)

    # --- Process Delhi (special case) ---
    df_delhi = compute_water_distance_delhi()
    if df_delhi is not None:
        results["Delhi"] = len(df_delhi)

    # --- Summary ---
    print_header("Stage 4 Summary")
    for name, count in results.items():
        print(f"  {name:15s}: {count:>10,} rows with dist_to_water_m")
    print("\nStage 4 complete.")


if __name__ == "__main__":
    main()
