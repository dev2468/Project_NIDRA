"""
run_all_models.py — Stage 6 Orchestrator
====================================================================
Orchestrates training for all 5 new cities + Delhi v2 retraining.
"""

import sys
import pandas as pd
from pathlib import Path

# Adjust path so we can run this directly or as a module
sys.path.append(str(Path(__file__).resolve().parent))
from utils import *
from train_city_model import train_city

def main():
    fix_windows_encoding()
    print_header("Stage 6: Orchestrating Model Training")
    
    config = load_config()
    new_cities = get_new_cities(config)
    
    summary_results = []
    
    # 1. Train models for the 5 new cities
    for city in new_cities:
        name = city["name"]
        print_subheader(f"Training Model for NEW City: {name}")
        
        try:
            result = train_city(name)
            summary_results.append(result)
        except Exception as e:
            print(f"  [!] Failed to train model for {name}: {e}")
            import traceback
            traceback.print_exc()

    # 2. Delhi v2 Retraining
    print_subheader("Retraining Delhi v2 (4 features)")
    
    delhi_compat_csv = COMPAT_DIR / 'delhi_grid_data_standardized.csv'
    
    if not delhi_compat_csv.exists():
        print(f"  [!] Missing Delhi standardized CSV at {delhi_compat_csv}")
        print("  [!] Run Stage 3 and Stage 4 first to generate it.")
    else:
        # Check if dist_to_water_m is present
        test_df = pd.read_csv(delhi_compat_csv, nrows=5)
        if 'dist_to_water_m' not in test_df.columns:
            print("  [!] dist_to_water_m missing from Delhi standardized CSV. Run Stage 4 first.")
        else:
            try:
                result = train_city('Delhi', data_path=str(delhi_compat_csv), suffix='v2')
                # Modify city name for the summary table
                result['city'] = 'Delhi_v2'
                summary_results.append(result)
                
                print("\n  Delhi v1 vs v2 Comparison:")
                print("  - v1 (3 features): R2 = 0.436")
                print(f"  - v2 (4 features): R2 = {result['model_r2']:.3f}")
                print("\n  SHAP Importances for v2:")
                for feat, shap_val in result['shap'].items():
                    print(f"  - {feat}: {shap_val:.3f}")
                
                # Check if dist_to_water_m is meaningful
                water_shap = result['shap'].get('dist_to_water_m', 0)
                mean_shap = np.mean(list(result['shap'].values()))
                
                if water_shap < mean_shap * 0.1:
                    print("\n  -> dist_to_water_m has minimal impact on Delhi (expected due to sparse water coverage).")
                else:
                    print("\n  -> dist_to_water_m has a meaningful impact on Delhi's model.")
                    
            except Exception as e:
                print(f"  [!] Failed to retrain Delhi v2: {e}")
                import traceback
                traceback.print_exc()

    # 3. Collect and save summary
    if summary_results:
        print_subheader("All Cities Training Summary")
        
        # Build dataframe for summary
        rows = []
        for r in summary_results:
            row = {
                'City': r['city'],
                'Baseline_MAE': r['baseline_mae'],
                'Model_MAE': r['model_mae'],
                'Model_R2': r['model_r2'],
                'Spatial_Holdout_R2': r['spatial_r2']
            }
            # Add SHAP values
            for feat, shap_val in r['shap'].items():
                row[f'SHAP_{feat}'] = shap_val
            rows.append(row)
            
        summary_df = pd.DataFrame(rows)
        
        # Nicely print the table
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        
        out_path = MODELS_DIR / 'all_cities_training_summary.csv'
        summary_df.to_csv(out_path, index=False)
        print(f"\n  Saved summary to {out_path}")
    else:
        print("  [!] No models were successfully trained.")
        
    print_header("DONE")

if __name__ == "__main__":
    main()
