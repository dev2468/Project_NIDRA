import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.dummy import DummyRegressor
from pathlib import Path
import json
from utils import *

fix_windows_encoding()

def main():
    print_header("Stage 8: Pooled Multi-City Model (Leave-One-City-Out CV)")

    # 1. Load city context features
    context_csv = PROJECT_ROOT / "pipeline" / "comparison" / "city_context_features.csv"
    if not context_csv.exists():
        print(f"Error: {context_csv} not found.")
        return
        
    df_context = pd.read_csv(context_csv)
    df_context['city_clean'] = df_context['city_name'].str.lower().str.strip()
    
    # 2. Gather all grid datasets
    all_dfs = []
    
    # Mumbai and Delhi standardized grids
    compat_files = {
        'Mumbai': COMPAT_DIR / 'mumbai_grid_data_standardized.csv',
        'Delhi': COMPAT_DIR / 'delhi_grid_data_standardized.csv'
    }
    
    for city, path in compat_files.items():
        if path.exists():
            print(f"Loading {city} from {path.name}...")
            df = pd.read_csv(path)
            df['city'] = city
            df['city_clean'] = city.lower()
            df = clean_dataframe(df, city)
            all_dfs.append(df)
        else:
            print(f"Warning: {path} not found.")
            
    # New cities
    cities_list = get_all_cities()
    new_cities = [c['name'] for c in cities_list if c['name'] not in ['Mumbai', 'Delhi']]
    
    for city in new_cities:
        path = city_grid_water_csv(city)
        if path.exists():
            print(f"Loading {city} from {path.name}...")
            df = pd.read_csv(path)
            df['city'] = city
            df['city_clean'] = city.lower()
            df = clean_dataframe(df, city)
            all_dfs.append(df)
        else:
            print(f"Warning: {path} not found.")
            
    if not all_dfs:
        print("Error: No data loaded.")
        return
        
    df_all = pd.concat(all_dfs, ignore_index=True)
    print(f"\nTotal pooled rows: {len(df_all):,}")
    
    # 3. Merge context features
    # Note: Using koppen_zone, dist_to_coast_km, elevation_m, latitude, mean_wind_speed_ms, aridity_index
    # We will one-hot encode koppen_zone
    
    context_cols = ['city_clean', 'dist_to_coast_km', 'elevation_m', 'latitude', 'mean_wind_speed_ms', 'aridity_index', 'koppen_zone']
    df_all = pd.merge(df_all, df_context[context_cols], on='city_clean', how='left')
    
    # One-hot encode koppen
    df_all = pd.get_dummies(df_all, columns=['koppen_zone'], prefix='koppen')
    
    # 4. Define features
    koppen_features = [c for c in df_all.columns if c.startswith('koppen_')]
    context_features = ['dist_to_coast_km', 'elevation_m', 'latitude', 'mean_wind_speed_ms', 'aridity_index'] + koppen_features
    physical_features = ['NDVI', 'NDWI', 'NDBI', 'dist_to_water_m']
    
    features = physical_features + context_features
    target = 'LST'
    
    print("\nFeatures used for pooled model:")
    print(f"  Physical: {physical_features}")
    print(f"  Context:  {context_features}")
    
    # Monotonic constraints: Apply to physical features, let context features be 0 (unconstrained)
    # NDVI: -1, NDWI: -1, NDBI: 1, dist_to_water_m: 1
    mc_dict = {'NDVI': -1, 'NDWI': -1, 'NDBI': 1, 'dist_to_water_m': 1}
    mono_tuple = tuple(mc_dict.get(f, 0) for f in features)
    
    # 5. Leave-One-City-Out CV
    unique_cities = df_all['city'].unique()
    print(f"\nStarting LOCO CV over {len(unique_cities)} cities: {list(unique_cities)}")
    
    loco_results = []
    
    out_dir = PROJECT_ROOT / "pipeline" / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for holdout_city in unique_cities:
        print(f"\n--- Testing on {holdout_city} (trained on others) ---")
        
        train_mask = df_all['city'] != holdout_city
        test_mask = df_all['city'] == holdout_city
        
        X_train = df_all.loc[train_mask, features]
        y_train = df_all.loc[train_mask, target]
        
        X_test = df_all.loc[test_mask, features]
        y_test = df_all.loc[test_mask, target]
        
        # Baseline
        dummy = DummyRegressor(strategy='mean')
        dummy.fit(X_train, y_train)
        preds_base = dummy.predict(X_test)
        base_mae = mean_absolute_error(y_test, preds_base)
        
        # XGBoost
        params = XGB_PARAMS.copy()
        params['monotone_constraints'] = mono_tuple
        
        model = xgb.XGBRegressor(**params, random_state=42)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        
        preds_model = model.predict(X_test)
        model_mae = mean_absolute_error(y_test, preds_model)
        model_rmse = np.sqrt(mean_squared_error(y_test, preds_model))
        model_r2 = r2_score(y_test, preds_model)
        
        print(f"  Baseline MAE: {base_mae:.3f} C")
        print(f"  Model MAE:    {model_mae:.3f} C  |  R2: {model_r2:.4f}")
        
        loco_results.append({
            'Holdout_City': holdout_city,
            'Train_Size': len(X_train),
            'Test_Size': len(X_test),
            'Baseline_MAE': base_mae,
            'Model_MAE': model_mae,
            'Model_RMSE': model_rmse,
            'Model_R2': model_r2
        })
        
    # 6. Final Model (Train on ALL cities)
    print_subheader("Training Final Pooled Model (All Cities)")
    X_all = df_all[features]
    y_all = df_all[target]
    
    final_model = xgb.XGBRegressor(**params, random_state=42)
    final_model.fit(X_all, y_all)
    
    final_model_path = out_dir / "pooled_model.json"
    final_model.save_model(str(final_model_path))
    print(f"Saved final pooled model to {final_model_path}")
    
    # 7. Save LOCO Results
    df_loco = pd.DataFrame(loco_results)
    
    print("\nLOCO Results Summary:")
    print(df_loco[['Holdout_City', 'Baseline_MAE', 'Model_MAE', 'Model_R2']].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    
    loco_path = out_dir / "pooled_model_loco_results.csv"
    df_loco.to_csv(loco_path, index=False)
    print(f"\nSaved LOCO results to {loco_path}")
    
    print("\n[LIMITATION NOTE]: Testing generalization on only 7 cities is a modest pilot.")
    print("True 'global' generalization claims require scaling to the planned 25-30 cities.")
    print_header("DONE")

if __name__ == "__main__":
    main()
