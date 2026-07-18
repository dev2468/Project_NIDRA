"""
Diagnostic script for Kolkata and Lucknow broken results.
Checks raw raster band stats, CRS, pixel alignment, and cleaning rates.
"""
import rasterio
import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils import *

fix_windows_encoding()

CITIES_TO_CHECK = ['Kolkata', 'Lucknow']
# Also check a known-good city for comparison
REFERENCE_CITIES = ['Ahmedabad', 'Bangalore']

def check_raster(city_name):
    """Check 2 & 3: Raw raster band ranges and CRS."""
    tif_path = EXPORTS_DIR / f"{city_name.lower()}_feature_stack_2025.tif"
    
    print(f"\n{'='*60}")
    print(f"  RASTER CHECK: {city_name}")
    print(f"{'='*60}")
    
    if not tif_path.exists():
        print(f"  [!] MISSING: {tif_path}")
        return None
    
    with rasterio.open(tif_path) as src:
        print(f"  File: {tif_path.name}")
        print(f"  CRS: {src.crs}")
        print(f"  Shape: {src.height} rows x {src.width} cols")
        print(f"  Bands: {src.count}")
        print(f"  Transform: {src.transform}")
        print(f"  Pixel size X: {abs(src.transform[0]):.2f} m")
        print(f"  Pixel size Y: {abs(src.transform[4]):.2f} m")
        print(f"  NoData: {src.nodata}")
        print(f"  Bounds: {src.bounds}")
        
        band_names = ['LST', 'NDVI', 'NDWI', 'NDBI']
        band_stats = {}
        
        for band_idx in range(1, min(src.count + 1, 5)):
            data = src.read(band_idx)
            name = band_names[band_idx - 1] if band_idx <= 4 else f"Band{band_idx}"
            
            # Mask nodata
            if src.nodata is not None:
                valid = data[data != src.nodata]
            else:
                valid = data[~np.isnan(data)]
            
            # Also exclude exact zeros for LST (likely nodata)
            if name == 'LST':
                valid_nonzero = valid[valid != 0]
            else:
                valid_nonzero = valid
            
            total_px = data.size
            valid_px = len(valid)
            nonzero_px = len(valid_nonzero)
            
            print(f"\n  --- {name} (Band {band_idx}) ---")
            print(f"    Total pixels:    {total_px:,}")
            print(f"    Valid (!=nodata): {valid_px:,} ({100*valid_px/total_px:.1f}%)")
            if name == 'LST':
                print(f"    Valid & non-zero:{nonzero_px:,} ({100*nonzero_px/total_px:.1f}%)")
            
            if len(valid_nonzero) > 0:
                print(f"    Min:    {valid_nonzero.min():.4f}")
                print(f"    Max:    {valid_nonzero.max():.4f}")
                print(f"    Mean:   {valid_nonzero.mean():.4f}")
                print(f"    Std:    {valid_nonzero.std():.4f}")
                print(f"    Median: {np.median(valid_nonzero):.4f}")
                
                # Sanity checks
                if name == 'LST':
                    if valid_nonzero.min() < 0:
                        print(f"    [!] WARNING: LST has negative values!")
                    if valid_nonzero.max() > 100:
                        print(f"    [!] WARNING: LST > 100 C -- still in Kelvin?")
                    if valid_nonzero.min() < 10:
                        print(f"    [!] WARNING: LST < 10 C -- suspiciously cold for Indian hot season")
                    if valid_nonzero.max() > 60:
                        print(f"    [!] WARNING: LST > 60 C -- likely unrealistic")
                else:
                    if valid_nonzero.min() < -1.5 or valid_nonzero.max() > 1.5:
                        print(f"    [!] WARNING: {name} outside [-1, 1] range")
            else:
                print(f"    [!] ALL PIXELS ARE NODATA OR ZERO")
                
            band_stats[name] = {
                'min': float(valid_nonzero.min()) if len(valid_nonzero) > 0 else None,
                'max': float(valid_nonzero.max()) if len(valid_nonzero) > 0 else None,
                'mean': float(valid_nonzero.mean()) if len(valid_nonzero) > 0 else None,
                'valid_pct': 100 * valid_px / total_px,
            }
        
        return {
            'crs': str(src.crs),
            'shape': (src.height, src.width),
            'pixel_size': abs(src.transform[0]),
            'bands': band_stats,
        }


def check_pixel_alignment(city_name):
    """Check 4: Verify LST and NDVI/NDWI/NDBI are from same physical pixel."""
    tif_path = EXPORTS_DIR / f"{city_name.lower()}_feature_stack_2025.tif"
    
    print(f"\n{'='*60}")
    print(f"  PIXEL ALIGNMENT CHECK: {city_name}")
    print(f"{'='*60}")
    
    if not tif_path.exists():
        print(f"  [!] MISSING: {tif_path}")
        return
    
    with rasterio.open(tif_path) as src:
        # Read all bands
        lst = src.read(1)
        ndvi = src.read(2)
        ndwi = src.read(3)
        ndbi = src.read(4)
        
        # Find 10 random valid pixels
        if src.nodata is not None:
            valid_mask = (lst != src.nodata) & (lst != 0)
        else:
            valid_mask = (~np.isnan(lst)) & (lst != 0)
        
        valid_rows, valid_cols = np.where(valid_mask)
        
        np.random.seed(42)
        sample_idx = np.random.choice(len(valid_rows), min(10, len(valid_rows)), replace=False)
        
        print(f"\n  Spot-checking {len(sample_idx)} random valid pixels:")
        print(f"  {'Row':>6} {'Col':>6} {'LST':>8} {'NDVI':>8} {'NDWI':>8} {'NDBI':>8}  {'Notes'}")
        print(f"  {'-'*60}")
        
        issues = 0
        for i in sample_idx:
            r, c = valid_rows[i], valid_cols[i]
            l = lst[r, c]
            n = ndvi[r, c]
            w = ndwi[r, c]
            b = ndbi[r, c]
            
            notes = []
            if l < 10 or l > 60:
                notes.append("LST out of range!")
            if abs(n) > 1:
                notes.append("NDVI>1!")
            # Check if NDVI is strongly positive but LST is very low (misalignment signal)
            if n > 0.5 and l < 20:
                notes.append("SUSPICIOUS: high veg + cold")
                issues += 1
            
            note_str = " ".join(notes) if notes else "OK"
            print(f"  {r:>6} {c:>6} {l:>8.2f} {n:>8.4f} {w:>8.4f} {b:>8.4f}  {note_str}")
        
        # Correlation check between bands
        flat_lst = lst[valid_mask].flatten()
        flat_ndvi = ndvi[valid_mask].flatten()
        flat_ndbi = ndbi[valid_mask].flatten()
        
        # Subsample for speed
        if len(flat_lst) > 100000:
            idx = np.random.choice(len(flat_lst), 100000, replace=False)
            flat_lst = flat_lst[idx]
            flat_ndvi = flat_ndvi[idx]
            flat_ndbi = flat_ndbi[idx]
        
        corr_ndvi = np.corrcoef(flat_lst, flat_ndvi)[0, 1]
        corr_ndbi = np.corrcoef(flat_lst, flat_ndbi)[0, 1]
        
        print(f"\n  Correlation (100K sample):")
        print(f"    LST vs NDVI: {corr_ndvi:+.4f}  (expected: negative)")
        print(f"    LST vs NDBI: {corr_ndbi:+.4f}  (expected: positive)")
        
        if corr_ndvi > 0:
            print(f"    [!] WARNING: LST-NDVI correlation is POSITIVE -- wrong sign!")
        if corr_ndbi < 0:
            print(f"    [!] WARNING: LST-NDBI correlation is NEGATIVE -- wrong sign!")
        if abs(corr_ndvi) < 0.05:
            print(f"    [!] WARNING: LST-NDVI correlation near zero -- possible misalignment")
        if abs(corr_ndbi) < 0.05:
            print(f"    [!] WARNING: LST-NDBI correlation near zero -- possible misalignment")


def check_cleaning(city_name):
    """Check 5: Cleaning drop rates."""
    print(f"\n{'='*60}")
    print(f"  CLEANING STATS: {city_name}")
    print(f"{'='*60}")
    
    # Check the grid CSV (pre-water-distance)
    grid_csv = GRIDS_DIR / f"{city_name.lower()}_grid_data.csv"
    water_csv = city_grid_water_csv(city_name)
    
    for label, path in [("Grid CSV", grid_csv), ("Water CSV", water_csv)]:
        if path.exists():
            df = pd.read_csv(path, nrows=5)
            total = sum(1 for _ in open(path)) - 1  # fast line count
            print(f"\n  {label}: {path.name}")
            print(f"    Total rows: {total:,}")
            print(f"    Columns: {list(df.columns)}")
            
            if label == "Water CSV":
                # Load full to check cleaning
                df_full = pd.read_csv(path)
                n_before = len(df_full)
                
                # Check for NaN/zero LST
                nan_lst = df_full['LST'].isna().sum()
                zero_lst = (df_full['LST'] == 0).sum()
                cold_lst = (df_full['LST'] < 10).sum()
                
                print(f"    NaN LST:      {nan_lst:,} ({100*nan_lst/n_before:.1f}%)")
                print(f"    Zero LST:     {zero_lst:,} ({100*zero_lst/n_before:.1f}%)")
                print(f"    LST < 10 C:   {cold_lst:,} ({100*cold_lst/n_before:.1f}%)")
                print(f"    LST range:    [{df_full['LST'].min():.2f}, {df_full['LST'].max():.2f}]")
                
                # Check what clean_dataframe would drop
                n_clean = len(clean_dataframe(df_full.copy(), city_name))
                dropped = n_before - n_clean
                print(f"    After cleaning: {n_clean:,} ({100*dropped/n_before:.1f}% dropped)")
        else:
            print(f"\n  {label}: MISSING ({path})")


def check_crs_config(city_name):
    """Check 3: Verify CRS in config vs actual raster."""
    config = load_config()
    city_cfg = None
    for c in config['cities']:
        if c['name'] == city_name:
            city_cfg = c
            break
    
    if city_cfg:
        print(f"\n  Config EPSG for {city_name}: {city_cfg['epsg']}")
    else:
        print(f"\n  [!] {city_name} not found in config!")
        return
    
    tif_path = EXPORTS_DIR / f"{city_name.lower()}_feature_stack_2025.tif"
    if tif_path.exists():
        with rasterio.open(tif_path) as src:
            actual_crs = str(src.crs)
            print(f"  Actual raster CRS: {actual_crs}")
            
            expected = city_cfg['epsg'].replace('EPSG:', '')
            if expected in actual_crs:
                print(f"  CRS MATCH: OK")
            else:
                print(f"  [!] CRS MISMATCH: config says {city_cfg['epsg']} but raster has {actual_crs}")


if __name__ == '__main__':
    all_cities = CITIES_TO_CHECK + REFERENCE_CITIES
    
    for city in all_cities:
        check_raster(city)
        check_pixel_alignment(city)
        check_crs_config(city)
        check_cleaning(city)
    
    print(f"\n{'='*60}")
    print(f"  DIAGNOSTIC COMPLETE")
    print(f"{'='*60}")
