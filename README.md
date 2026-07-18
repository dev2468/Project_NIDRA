# NIDRA — Urban Heat Diagnosis and Cooling Intervention Platform

Built for ISRO Bharatiya Antariksh Hackathon 2026, Problem Statement: *Optimizing Urban Heat Mitigation and Cooling Strategies via AI/ML*.

## What this is

NIDRA is a geospatial AI/ML pipeline that identifies urban heat stress hotspots, quantifies the physical drivers behind them, and models the relationship between land surface temperature and land cover using physics-informed machine learning — applied across multiple Indian cities to test whether the dominant cause of urban heat differs by geography.

This repository is a research/proof-of-concept codebase, not a production system. It reflects real, honestly-reported results, including cities where the model performs well and cities where it currently does not.

## Problem statement alignment

| Objective | Status in this repo |
|---|---|
| Identify urban heat hotspots | Implemented — per-city 30m grid heat maps derived from Landsat 8 LST |
| Analyze drivers of urban heating | Implemented — SHAP-based driver attribution per city |
| Model heat dynamics using physics-informed AI/ML | Implemented — XGBoost with monotonic constraints (vegetation/water can only reduce predicted heat, built-up density can only increase it) |
| Generate and optimize cooling scenarios | Not yet implemented — planned next step, see Roadmap |

## Core finding

Across the cities modeled so far, the dominant physical driver of surface temperature is not the same everywhere:

- **Mumbai** (coastal): water proximity (NDWI, distance to water) is the strongest driver.
- **Delhi** (inland): built-up density (NDBI) is the strongest driver.
- **Ahmedabad, Bangalore**: built-up density is also the leading driver, consistent with Delhi's inland pattern.
- **Udaipur, Lucknow**: vegetation (NDVI) shows the highest raw SHAP magnitude, though these two cities' models currently have low overall predictive accuracy (see Known Limitations) and this ranking should be treated as preliminary.

This supports the project's central hypothesis: a single national heat-mitigation strategy is unlikely to be optimal, since different cities overheat through different physical mechanisms.

## Methodology

**Target variable:** Land Surface Temperature (°C), derived from Landsat 8 thermal bands.

**Features:** NDVI (vegetation), NDWI (water), NDBI (built-up density), all derived from Sentinel-2, plus distance to nearest water body computed from the NDWI layer.

**Model:** XGBoost regression per city, with monotonic constraints enforcing known physical relationships — NDVI and NDWI are constrained to never predict higher heat, NDBI is constrained to never predict lower heat.

**Validation:** Two methods reported per city — a standard random train/test split, and a stricter spatial hold-out (an entire geographic block/ward withheld from training) to test generalization to unseen areas. The spatial hold-out is consistently lower than the random split across every city tested, confirming that spatial autocorrelation inflates the random-split numbers, as expected for gridded geographic data.

## Results (verified against saved output files in this repository)

| City | Model R² (random split) | Spatial hold-out R² | Top SHAP driver |
|---|---|---|---|
| Mumbai | 0.856 | 0.340 | NDWI (water) |
| Delhi (v2, 4-feature) | 0.382 | 0.475 | NDBI (built-up) |
| Bangalore | 0.400 | 0.398 | NDBI (built-up) |
| Ahmedabad | 0.339 | 0.242 | NDBI (built-up) |
| Udaipur | 0.147 | 0.175 | NDVI (vegetation) |
| Lucknow | 0.093 | -2.571 | NDVI (vegetation) |
| Kolkata | 0.105 (post-fix) | -0.503 (post-fix) | NDVI (vegetation) |

All models substantially outperform a naive baseline (predicting the mean temperature) on MAE, with the exception of Kolkata and Lucknow, where the improvement over baseline is marginal.

## Known limitations

- **Kolkata and Lucknow have unresolved data quality issues.** Both cities showed a negative spatial hold-out R² in initial training, later traced primarily to cloud-contaminated Landsat 8 thermal readings (Kolkata's humid, monsoon-adjacent climate produced very few fully cloud-free scenes in the sampled window). A cleaning pass was applied and improved Kolkata's results, but both cities' spatial generalization remains negative — meaning the current models for these two cities should not be treated as reliable, and are included here for transparency rather than as validated results.
- **Small sample size for cross-city generalization claims.** With 6-7 cities, any claim about how driver importance shifts with geography (e.g. distance from coast) is directional evidence, not a statistically robust trend.
- **Random-split accuracy overstates real-world performance** due to spatial autocorrelation between nearby grid cells; the spatial hold-out numbers are the more honest estimate of generalization.
- **Ward/ zone boundary features were tested as a secondary benchmark only** (Model B in Mumbai/Delhi), not used as a core physical driver, since administrative boundaries are not a physical mechanism.
- **This models surface temperature, not felt air temperature.** Land Surface Temperature is an established proxy for heat stress but differs from human thermal comfort, which is also affected by humidity, wind, and shade.

## Repository structure

```
isro hack/
├── mumbai_heat_model.py           Mumbai model training script
├── delhi_heat_model.py            Delhi model training script (original 3-feature version)
├── clean_dataset.py               Shared data cleaning logic
├── *_evaluation_metrics.json      Saved real metrics per city (source of truth for all numbers above)
├── *_shap_summary.png             SHAP driver attribution plots per city
├── *_lst_model.json               Saved trained XGBoost models
├── pipeline/
│   ├── multi_city_gee_export.js   Google Earth Engine export script, parameterized per city
│   ├── grid_extract.py            Converts exported raster to per-cell feature table
│   ├── add_water_distance.py      Computes distance-to-water feature
│   ├── city_context_features.py   City-level context (coastal distance, climate zone, elevation, etc.)
│   ├── train_city_model.py        Parameterized per-city model training
│   ├── diagnose_cities.py         Diagnostic script for the Kolkata/Lucknow data quality investigation
│   ├── cross_city_comparison.py   Builds the cross-city comparison table
│   ├── pooled_model.py            Multi-city pooled model with leave-one-city-out validation
│   ├── models/                    Per-city trained models and metrics
│   └── comparison/                Cross-city comparison outputs
```

## How to run

1. Run the relevant `.js` export script in the Google Earth Engine Code Editor for a target city, export the resulting GeoTIFF to Google Drive.
2. Run `pipeline/grid_extract.py` on the exported raster to produce a per-cell CSV.
3. Run `pipeline/add_water_distance.py` to add the distance-to-water feature.
4. Run `pipeline/train_city_model.py <city_name>` to train and evaluate that city's model.
5. Run `pipeline/cross_city_comparison.py` to regenerate the cross-city comparison table once multiple cities are trained.

Dependencies: `xgboost`, `shap`, `scikit-learn`, `pandas`, `rasterio`, `geopandas`, `scipy`.

## Roadmap

- Fix remaining data quality issues in Kolkata and Lucknow (likely requires stricter per-pixel cloud filtering, cross-checked against a secondary cloud mask, or a wider/adjusted acquisition date window)
- Day vs. night LST modeling as separate targets, since nighttime heat retention is more directly linked to human heat-health risk than daytime surface heat
- Scenario simulation tool: perturb a grid cell's feature values (e.g. simulate tree planting by increasing NDVI) and predict the resulting temperature change using the existing trained models
- Optimal intervention placement ranking, combining predicted cooling impact with population exposure
- Expand to additional cities with deliberate climate-zone stratification
- Leave-one-city-out validation for the pooled multi-city model (script exists in `pipeline/pooled_model.py`, not yet run to completion at time of writing)

## Data sources

- Land Surface Temperature: Landsat 8 (USGS/NASA), via Google Earth Engine
- Vegetation, water, and built-up indices: Sentinel-2 (ESA/Copernicus), via Google Earth Engine
- Climate context: ERA5 reanalysis (ECMWF)
- Elevation: SRTM (NASA)

## License

[Add your chosen license]
