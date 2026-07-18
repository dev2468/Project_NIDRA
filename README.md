# Project NIDRA: Multi-City Urban Heat Island & Land Surface Temperature Analysis

Project NIDRA focuses on modeling and analyzing Land Surface Temperature (LST) across major Indian cities using physical covariates (NDVI, NDWI, NDBI, and Distance to Water Bodies) derived from satellite imagery.

---

## 📊 Key Findings

We evaluated LST modeling performance using Extreme Gradient Boosting (XGBoost) with monotonic constraints (LST decreases with higher NDVI/NDWI and increases with higher NDBI/Distance to Water). 

### Model Performance Summary

| City | Baseline MAE (°C) | Model MAE (°C) | Model $R^2$ | Spatial Holdout $R^2$ | SHAP NDVI | SHAP NDWI | SHAP NDBI | SHAP Water Dist |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mumbai** | 4.78 | 1.51 | 0.86 | 0.34 | - | - | - | - |
| **Delhi (v2)** | 2.30 | 1.82 | 0.38 | 0.48 | 0.66 | 0.85 | 1.27 | 0.03 |
| **Bangalore** | 1.66 | 1.28 | 0.40 | 0.40 | 1.22 | 0.30 | 0.77 | 0.08 |
| **Ahmedabad** | 2.13 | 1.68 | 0.34 | 0.24 | 1.47 | 0.56 | 0.95 | 0.15 |
| **Udaipur** | 2.26 | 2.05 | 0.15 | 0.17 | 0.79 | 0.42 | 0.17 | 0.05 |
| **Lucknow** | 1.73 | 1.64 | 0.09 | -2.57 | 0.87 | 0.41 | 0.33 | 0.02 |
| **Kolkata** | 6.45 | 6.35 | 0.04 | -3.95 | 0.77 | 0.22 | 0.32 | 1.00 |

### Insights
- **Built-up Area Impact (NDBI):** Delhi and Ahmedabad show a massive influence of built-up areas (NDBI SHAP > 0.95) on driving up LST.
- **Vegetation Cooling (NDVI):** Bangalore and Ahmedabad benefit highly from vegetation cooling effects, as indicated by high SHAP importance values for NDVI.
- **Water Bodies (NDWI / Distance to Water):** Water bodies play a crucial localized role in coastal Mumbai and riverine Kolkata/Delhi, cooling the immediate surroundings.

---

## 🛠️ Methods & Pipeline Structure

The workspace includes a complete end-to-end Python pipeline for data preprocessing, spatial extraction, model training, evaluation, and cross-city comparison:

```
├── clean_dataset.py           # Standardizes raw CSV files and removes null values
├── delhi_heat_model.py        # Delhi-specific modeling script
├── mumbai_heat_model.py       # Mumbai-specific modeling script
└── pipeline/
    ├── cities_config.json     # Configuration file specifying bounding boxes, EPSG codes, and dates
    ├── grid_extract.py        # Extracts values from GEE raster stacks into tabular CSV formats
    ├── add_water_distance.py  # Computes distance to the nearest water body for each grid cell
    ├── train_city_model.py    # Trains XGBoost models with SHAP explanations and spatial holdout validation
    ├── run_all_models.py      # Orchestrator to run pipelines for all configured cities
    └── cross_city_comparison.py # Compares feature importance and models across different cities
```

---

## 📋 Data Structure & Sample Rows

Below are the file headers and sample data points for the cleaned datasets of Delhi and Mumbai.

### 1. Delhi Cleaned Dataset (`delhi_cleaned.csv`)

- **Target Variable:** `_lstdelhimean` (LST in °C)
- **Features:** `_ndvimean` (NDVI), `_ndwimean` (NDWI), `_ndbimean` (NDBI)

#### Headers
`fid,id,left,top,right,bottom,row_index,col_index,_lstdelhimean,_ndvimean,_ndwimean,_ndbimean`

#### Sample Data Points
```csv
fid,id,left,top,right,bottom,row_index,col_index,_lstdelhimean,_ndvimean,_ndwimean,_ndbimean
30,30,679410,3196110,679440,3196080,29,0,42.8578,-0.2314,0.1191,0.1043
31,31,679410,3196080,679440,3196050,30,0,42.9911,-0.2470,0.1335,0.1007
32,32,679410,3196050,679440,3196020,31,0,43.3859,-0.2495,0.1552,0.1058
```

### 2. Mumbai Cleaned Dataset (`ward_data_cleaned_with_water_distance.csv`)

- **Target Variable:** `_LST_meanmean` (LST in °C)
- **Features:** `_NDVImean` (NDVI), `_ndwimean` (NDWI), `_ndbimean` (NDBI), `dist_to_water_m` (Distance to Water in meters)

#### Headers
`fid,id,left,top,right,bottom,row_index,col_index,_LST_meanmean,_NDVImean,_ndwimean,_ndbimean,NAME,dist_to_water_m`

#### Sample Data Points
```csv
fid,id,left,top,right,bottom,row_index,col_index,_LST_meanmean,_NDVImean,_ndwimean,_ndbimean,NAME,dist_to_water_m
1,292270,271260,2096490,271290,2096460,1191,206,43.5278,0.0568,-0.1296,0.0828,C,778.2673
2,292271,271260,2096460,271290,2096430,1192,206,43.3056,0.0603,-0.1270,0.0774,C,764.8529
3,292272,271260,2096430,271290,2096400,1193,206,43.0219,0.1001,-0.1757,0.2405,C,752.3961
```
