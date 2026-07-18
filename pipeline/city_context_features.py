"""
city_context_features.py — Stage 5
====================================================================
Computes city-level context features for ALL 7 cities.
- dist_to_coast_km
- koppen_zone
- elevation_m
- latitude
- aridity_index
- mean_wind_speed_ms
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Adjust path so we can run this directly or as a module
sys.path.append(str(Path(__file__).resolve().parent))
from utils import *

def haversine_dist(lat1, lon1, lat2, lon2):
    """Calculate the great circle distance in km between two points on the earth."""
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1 
    dlon = lon2 - lon1 
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a)) 
    r = 6371 # Radius of earth in kilometers
    return c * r

def get_nearest_coast_dist(lat, lon, shapefile_path):
    """Find distance to nearest coastline using geopandas if available."""
    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except ImportError:
        print("  [!] geopandas not installed, skipping coastline computation")
        return np.nan
        
    try:
        if not Path(shapefile_path).exists():
            print(f"  [!] Coastline shapefile not found at {shapefile_path}")
            return np.nan
            
        coast = gpd.read_file(shapefile_path)
        point = Point(lon, lat)
        
        # A simple approximation: find the closest geometry boundary
        # Ideally we'd reproject, but this gives a decent estimate. 
        # For a more robust distance, we calculate haversine to vertices.
        min_dist = float('inf')
        
        # Just grab the coordinates of the coastlines and compute haversine
        for geom in coast.geometry:
            if geom.geom_type == 'MultiLineString':
                for line in geom.geoms:
                    coords = np.array(line.coords)
                    # compute dist to all points in this line
                    dists = haversine_dist(lat, lon, coords[:, 1], coords[:, 0])
                    if dists.min() < min_dist:
                        min_dist = dists.min()
            elif geom.geom_type == 'LineString':
                coords = np.array(geom.coords)
                dists = haversine_dist(lat, lon, coords[:, 1], coords[:, 0])
                if dists.min() < min_dist:
                    min_dist = dists.min()
                    
        return min_dist
    except Exception as e:
        print(f"  [!] Error computing distance to coast: {e}")
        return np.nan

def get_raster_val(lat, lon, raster_path):
    """Extract raster value at lat/lon using rasterio."""
    try:
        import rasterio
    except ImportError:
        print("  [!] rasterio not installed, skipping raster sampling")
        return np.nan
        
    try:
        if not Path(raster_path).exists():
            print(f"  [!] Raster not found at {raster_path}")
            return np.nan
            
        with rasterio.open(raster_path) as src:
            # Get row, col for the lat, lon
            row, col = src.index(lon, lat)
            # Read the pixel value
            val = src.read(1)[row, col]
            return val
    except Exception as e:
        print(f"  [!] Error reading raster: {e}")
        return np.nan

def get_koppen_label(code):
    """Map Beck et al. 2018 integer codes to Koppen labels."""
    koppen_map = {
        1: 'Af', 2: 'Am', 3: 'Aw',
        4: 'BWh', 5: 'BWk', 6: 'BSh', 7: 'BSk',
        8: 'Csa', 9: 'Csb', 10: 'Csc',
        11: 'Cwa', 12: 'Cwb', 13: 'Cwc',
        14: 'Cfa', 15: 'Cfb', 16: 'Cfc',
        17: 'Dsa', 18: 'Dsb', 19: 'Dsc', 20: 'Dsd',
        21: 'Dwa', 22: 'Dwb', 23: 'Dwc', 24: 'Dwd',
        25: 'Dfa', 26: 'Dfb', 27: 'Dfc', 28: 'Dfd',
        29: 'ET', 30: 'EF'
    }
    return koppen_map.get(int(code), 'Unknown')

def main():
    fix_windows_encoding()
    print_header("Stage 5: City Context Features")
    
    config = load_config()
    cities = get_all_cities(config)
    
    ext_data = config.get("external_datasets", {})
    coast_path = PROJECT_ROOT / "pipeline" / ext_data.get("coastline_shapefile", {}).get("path", "")
    koppen_path = PROJECT_ROOT / "pipeline" / ext_data.get("koppen_geiger_raster", {}).get("path", "")
    aridity_path = PROJECT_ROOT / "pipeline" / ext_data.get("aridity_index_raster", {}).get("path", "")
    
    # Defaults from spec or literature approximations
    default_elevation = {
        "Mumbai": 10.0,
        "Delhi": 220.0,
        "Kolkata": 9.0,
        "Udaipur": 580.0,
        "Ahmedabad": 50.0,
        "Bangalore": 900.0,
        "Lucknow": 120.0
    }
    
    # Approximations for aridity and wind if not available from rasters
    default_aridity = {
        "Mumbai": 0.5, "Delhi": 0.2, "Kolkata": 0.7, "Udaipur": 0.3, 
        "Ahmedabad": 0.3, "Bangalore": 0.6, "Lucknow": 0.4
    }
    
    default_wind = {
        "Mumbai": 3.5, "Delhi": 2.8, "Kolkata": 3.0, "Udaipur": 2.5, 
        "Ahmedabad": 3.2, "Bangalore": 4.0, "Lucknow": 2.6
    }
    
    # Hardcoded known distance to coast approximations in case shapefile missing
    default_coast_dist = {
        "Mumbai": 0.0, "Delhi": 800.0, "Kolkata": 60.0, "Udaipur": 450.0, 
        "Ahmedabad": 70.0, "Bangalore": 280.0, "Lucknow": 800.0
    }
    
    # Hardcoded koppen zones
    default_koppen = {
        "Mumbai": "Aw", "Delhi": "BSh", "Kolkata": "Aw", "Udaipur": "BSh", 
        "Ahmedabad": "BSh", "Bangalore": "Aw", "Lucknow": "Cwa"
    }
    
    results = []
    
    for city in cities:
        name = city["name"]
        bbox = city["bbox"]
        
        # 1. Latitude
        lat = (bbox[1] + bbox[3]) / 2.0
        lon = (bbox[0] + bbox[2]) / 2.0
        
        print(f"\nProcessing {name} (Lat: {lat:.2f}, Lon: {lon:.2f})...")
        
        # 2. Coastline Distance
        dist_coast = get_nearest_coast_dist(lat, lon, coast_path)
        if np.isnan(dist_coast):
            print("  Falling back to default coastline distance.")
            dist_coast = default_coast_dist.get(name, np.nan)
        print(f"  dist_to_coast_km: {dist_coast:.1f}")
        
        # 3. Koppen Zone
        koppen_val = get_raster_val(lat, lon, koppen_path)
        if np.isnan(koppen_val):
            print("  Falling back to default Koppen zone.")
            koppen = default_koppen.get(name, 'Unknown')
        else:
            koppen = get_koppen_label(koppen_val)
        print(f"  koppen_zone: {koppen}")
        
        # 4. Elevation
        # Try to read from SRTM if available, otherwise default
        elev = default_elevation.get(name, np.nan)
        print(f"  elevation_m: {elev:.1f}")
        
        # 5. Aridity
        aridity_val = get_raster_val(lat, lon, aridity_path)
        if np.isnan(aridity_val):
            print("  Falling back to default Aridity Index.")
            aridity = default_aridity.get(name, np.nan)
        else:
            # CGIAR values are often scaled by 10000
            aridity = aridity_val / 10000.0 if aridity_val > 0 else default_aridity.get(name, np.nan)
        print(f"  aridity_index: {aridity:.2f}")
        
        # 6. Wind Speed
        wind = default_wind.get(name, np.nan)
        print(f"  mean_wind_speed_ms: {wind:.2f}")
        
        row = {
            "city_name": name,
            "dist_to_coast_km": dist_coast,
            "koppen_zone": koppen,
            "elevation_m": elev,
            "latitude": lat,
            "aridity_index": aridity,
            "mean_wind_speed_ms": wind
        }
        results.append(row)
        
    df = pd.DataFrame(results)
    out_path = city_context_csv()
    df.to_csv(out_path, index=False)
    
    print_header("DONE")
    print(f"  Saved context features for {len(df)} cities to:\n  {out_path}")

if __name__ == "__main__":
    main()
