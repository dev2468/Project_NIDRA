import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
from pathlib import Path
from utils import *

def main():
    print_header("Stage 7: Cross-City Comparison")

    models_dir = MODELS_DIR
    context_csv = PROJECT_ROOT / "pipeline" / "comparison" / "city_context_features.csv"
    summary_csv = models_dir / "all_cities_training_summary.csv"
    
    if not summary_csv.exists():
        print(f"Error: {summary_csv} not found. Run run_all_models.py first.")
        return
        
    if not context_csv.exists():
        print(f"Error: {context_csv} not found. Run city_context_features.py first.")
        return

    # Load data
    df_models = pd.read_csv(summary_csv)
    df_context = pd.read_csv(context_csv)
    
    # Standardize city names for merging
    df_models['city_clean'] = df_models['City'].str.replace('_v2', '', regex=False).str.lower().str.strip()
    df_context['city_clean'] = df_context['city_name'].str.lower().str.strip()
    
    # Merge
    df_merged = pd.merge(df_models, df_context, on='city_clean', how='inner')
    
    if len(df_merged) == 0:
        print("Error: Merge resulted in 0 rows. Check city names.")
        return
        
    print(f"Successfully merged {len(df_merged)} cities.")
    
    # Save the merged comparison table
    out_dir = PROJECT_ROOT / "pipeline" / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    out_csv = out_dir / "cross_city_comparison.csv"
    df_merged.to_csv(out_csv, index=False)
    print(f"Saved master comparison table to {out_csv}")
    
    # Generate Scatter Plots (dist_to_coast vs SHAP importance)
    features = ['NDVI', 'NDWI', 'NDBI', 'dist_to_water_m']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Cross-City Comparison: Distance to Coast vs. SHAP Importance', fontsize=16)
    
    for i, feature in enumerate(features):
        ax = axes[i // 2, i % 2]
        shap_col = f'SHAP_{feature}'
        
        if shap_col not in df_merged.columns:
            print(f"Warning: {shap_col} not found in summary, skipping.")
            continue
            
        ax.scatter(
            df_merged['dist_to_coast_km'],
            df_merged[shap_col],
            s=100,
            color='teal',
            edgecolor='black',
            zorder=5,
        )
        
        # Add city labels
        for idx, row in df_merged.iterrows():
            ax.text(
                row['dist_to_coast_km'] + 10, 
                row[shap_col], 
                row['City'], 
                fontsize=9
            )
            
        ax.set_title(f'{feature} Importance vs. Coastal Distance')
        ax.set_xlabel('Distance to Coast (km)')
        ax.set_ylabel(f'Mean |SHAP| for {feature}')
        ax.grid(True, linestyle='--', alpha=0.7)
        
    plt.tight_layout()
    out_plot = out_dir / "cross_city_shap_vs_coast.png"
    plt.savefig(str(out_plot), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved scatter plots to {out_plot}")
    print_header("DONE")

if __name__ == "__main__":
    main()
