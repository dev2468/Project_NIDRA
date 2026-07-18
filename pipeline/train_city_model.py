"""
train_city_model.py — Stage 6: Per-City XGBoost Model Trainer
==============================================================
Parameterized model trainer that mirrors the Mumbai script's approach
but uses standardized column names and shared constants from utils.py.

Usage:
    python train_city_model.py                   # interactive prompt
    python train_city_model.py Kolkata            # train a specific city
    python train_city_model.py Kolkata path.csv   # train with explicit CSV
"""

import sys
import json
import warnings
import numpy as np
import pandas as pd

from utils import (
    fix_windows_encoding,
    print_header, print_subheader,
    PHYSICAL_FEATURES, PHYSICAL_MONOTONE, TARGET, COL_LST,
    COL_ROW, COL_COL, COL_CITY,
    XGB_PARAMS, RANDOM_STATE, TEST_SIZE, SHAP_SAMPLE_N,
    SPATIAL_BLOCK_SIZE,
    MODELS_DIR,
    city_grid_water_csv, city_model_path, city_metrics_path, city_shap_path,
    clean_dataframe,
)

fix_windows_encoding()

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — safe for headless runs
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.dummy import DummyRegressor
import shap

warnings.filterwarnings('ignore', category=FutureWarning)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN TRAINING FUNCTION
# ═══════════════════════════════════════════════════════════════════════════

def train_city(city_name, data_path=None, suffix=None):
    """Train an XGBoost model for a single city and return evaluation results.

    Parameters
    ----------
    city_name : str
        City name (used for file naming and display).
    data_path : str or Path, optional
        Path to the CSV. If None, auto-detects via city_grid_water_csv().

    Returns
    -------
    dict
        Dictionary with key metrics, SHAP importances, and file paths.
    """
    from pathlib import Path

    print_header(f"Training Model for {city_name}")

    # ------------------------------------------------------------------
    # 1. LOAD DATA
    # ------------------------------------------------------------------
    print_subheader("Step 1 — Load Data")

    if data_path is not None:
        csv_path = Path(data_path)
    else:
        csv_path = city_grid_water_csv(city_name)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {csv_path}\n"
            f"Run earlier pipeline stages first (grid builder + water distance)."
        )

    df = pd.read_csv(csv_path, low_memory=False)
    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns from {csv_path.name}")

    # ------------------------------------------------------------------
    # 2. CLEAN DATA
    # ------------------------------------------------------------------
    print_subheader("Step 2 — Clean Data")
    df = clean_dataframe(df, city_name)

    # Verify all required features exist
    missing = [f for f in PHYSICAL_FEATURES if f not in df.columns]
    if missing:
        raise ValueError(
            f"Missing features in {csv_path.name}: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    # Quick stats
    print(f"\n  Feature ranges:")
    for feat in PHYSICAL_FEATURES:
        print(f"    {feat:>20s}: [{df[feat].min():.4f}, {df[feat].max():.4f}]")

    # ------------------------------------------------------------------
    # 3. PREPARE FEATURES AND TARGET
    # ------------------------------------------------------------------
    print_subheader("Step 3 — Prepare Features & Split")

    X = df[PHYSICAL_FEATURES].copy()
    y = df[TARGET].values

    # Monotonic constraints as tuple in PHYSICAL_FEATURES order
    mono_tuple = tuple(PHYSICAL_MONOTONE[f] for f in PHYSICAL_FEATURES)
    print(f"  Features: {PHYSICAL_FEATURES}")
    print(f"  Monotone constraints: {mono_tuple}")
    print(f"  Target: {TARGET}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # ------------------------------------------------------------------
    # 4. BASELINE MODEL
    # ------------------------------------------------------------------
    print_subheader("Step 4 — Baseline (predict mean)")

    baseline = DummyRegressor(strategy='mean')
    baseline.fit(X_train, y_train)
    baseline_preds = baseline.predict(X_test)
    baseline_mae = mean_absolute_error(y_test, baseline_preds)
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test, baseline_preds)))
    baseline_r2 = r2_score(y_test, baseline_preds)
    print(f"  Baseline MAE: {baseline_mae:.3f} C  |  RMSE: {baseline_rmse:.3f}  |  R2: {baseline_r2:.4f}")

    # ------------------------------------------------------------------
    # 5. MODEL A — XGBoost with monotonic constraints
    # ------------------------------------------------------------------
    print_subheader("Step 5 — Model A: XGBoost (physical features, monotonic)")

    model_A = xgb.XGBRegressor(
        **XGB_PARAMS,
        random_state=RANDOM_STATE,
        monotone_constraints=mono_tuple,
    )
    model_A.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=50)

    preds_A = model_A.predict(X_test)
    mae_A = mean_absolute_error(y_test, preds_A)
    rmse_A = float(np.sqrt(mean_squared_error(y_test, preds_A)))
    r2_A = r2_score(y_test, preds_A)
    print(f"  Model A — MAE: {mae_A:.3f} C  |  RMSE: {rmse_A:.3f}  |  R2: {r2_A:.4f}")

    # ------------------------------------------------------------------
    # 6. SPATIAL HOLD-OUT
    # ------------------------------------------------------------------
    print_subheader("Step 6 — Spatial Hold-Out (block-based)")

    spatial_results = _spatial_holdout(df, X, y, mono_tuple)

    # ------------------------------------------------------------------
    # 7. SHAP ANALYSIS
    # ------------------------------------------------------------------
    print_subheader("Step 7 — SHAP Analysis")

    shap_importance = _shap_analysis(model_A, X_test, y_test, city_name, suffix=suffix)

    # ------------------------------------------------------------------
    # 8. SAVE ARTIFACTS
    # ------------------------------------------------------------------
    print_subheader("Step 8 — Save Artifacts")

    # Model JSON
    model_path = city_model_path(city_name, suffix=suffix)
    model_A.save_model(str(model_path))
    print(f"  Saved model: {model_path.name}")

    # Feature columns
    feat_cols_path = MODELS_DIR / f'{city_name.lower()}_feature_columns.json'
    with open(feat_cols_path, 'w') as f:
        json.dump(PHYSICAL_FEATURES, f, indent=2)
    print(f"  Saved feature columns: {feat_cols_path.name}")

    # Evaluation metrics JSON
    metrics = {
        'city': city_name,
        'n_rows_clean': len(df),
        'baseline': {
            'mae': round(baseline_mae, 4),
            'rmse': round(baseline_rmse, 4),
            'r2': round(baseline_r2, 4),
        },
        'model_A_physical_only': {
            'mae': round(mae_A, 4),
            'rmse': round(rmse_A, 4),
            'r2': round(r2_A, 4),
        },
        'spatial_holdout': spatial_results,
        'shap_importance': {k: round(v, 6) for k, v in shap_importance.items()},
        'notes': {
            'features': PHYSICAL_FEATURES,
            'monotonic_constraints': str(mono_tuple),
            'random_split': f'test_size={TEST_SIZE}, random_state={RANDOM_STATE}. '
                            f'Likely overstates performance due to spatial autocorrelation.',
            'spatial_split': 'Largest synthesized block held out as test set. '
                             'More realistic generalization estimate.',
        }
    }

    metrics_path = city_metrics_path(city_name, suffix=suffix)
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved metrics: {metrics_path.name}")

    # ------------------------------------------------------------------
    # 9. SUMMARY TABLE
    # ------------------------------------------------------------------
    print_subheader("Results Summary")

    print(f"\n  {'Model':<30} {'MAE (C)':>10} {'RMSE (C)':>11} {'R2':>8}")
    print(f"  {'-' * 63}")
    print(f"  {'Baseline (predict mean)':<30} {baseline_mae:>10.3f} {baseline_rmse:>11.3f} {baseline_r2:>8.4f}")
    print(f"  {'Model A (physical only)':<30} {mae_A:>10.3f} {rmse_A:>11.3f} {r2_A:>8.4f}")
    print(f"  {'Spatial hold-out':<30} {spatial_results['mae']:>10.3f} {spatial_results['rmse']:>11.3f} {spatial_results['r2']:>8.4f}")

    improvement = (baseline_mae - mae_A) / baseline_mae * 100
    print(f"\n  Model A improves over baseline MAE by {improvement:.1f}%")

    print(f"\n  SHAP importance ranking:")
    for rank, (feat, val) in enumerate(
        sorted(shap_importance.items(), key=lambda x: -x[1]), 1
    ):
        print(f"    {rank}. {feat:<20s}  mean|SHAP| = {val:.4f} C")

    # ------------------------------------------------------------------
    # Return dict for aggregation
    # ------------------------------------------------------------------
    return {
        'city': city_name,
        'n_rows': len(df),
        'baseline_mae': round(baseline_mae, 4),
        'baseline_r2': round(baseline_r2, 4),
        'model_mae': round(mae_A, 4),
        'model_rmse': round(rmse_A, 4),
        'model_r2': round(r2_A, 4),
        'spatial_r2': round(spatial_results['r2'], 4),
        'spatial_mae': round(spatial_results['mae'], 4),
        'shap': shap_importance,
        'model_path': str(model_path),
        'metrics_path': str(metrics_path),
    }


# ═══════════════════════════════════════════════════════════════════════════
# HELPER — Spatial Hold-Out
# ═══════════════════════════════════════════════════════════════════════════

def _spatial_holdout(df, X, y, mono_tuple):
    """Synthesize spatial blocks and hold out the largest for evaluation.

    Uses row_index and col_index (if available) to create grid blocks.
    Falls back to quantile-based partitioning if spatial indices are absent.
    """
    # Synthesize zone labels
    if COL_ROW in df.columns and COL_COL in df.columns:
        block_r = df[COL_ROW] // SPATIAL_BLOCK_SIZE
        block_c = df[COL_COL] // SPATIAL_BLOCK_SIZE
        zone_labels = 'block_' + block_r.astype(str) + '_' + block_c.astype(str)
    else:
        # Fallback: create zones from row number quantiles
        print("  Warning: row_index/col_index not found — using index-based blocks")
        block_idx = np.arange(len(df)) // SPATIAL_BLOCK_SIZE
        zone_labels = pd.Series(['block_' + str(b) for b in block_idx], index=df.index)

    df_with_zone = df.copy()
    df_with_zone['_zone'] = zone_labels.values

    # Find the largest zone
    zone_counts = df_with_zone['_zone'].value_counts()
    holdout_zone = zone_counts.idxmax()
    holdout_n = zone_counts.max()
    print(f"  Holding out zone '{holdout_zone}' ({holdout_n:,} rows) as spatial test set")

    holdout_mask = df_with_zone['_zone'] == holdout_zone
    X_spatial_train = X.loc[~holdout_mask]
    y_spatial_train = y[~holdout_mask]
    X_spatial_test = X.loc[holdout_mask]
    y_spatial_test = y[holdout_mask]

    print(f"  Spatial train: {len(X_spatial_train):,}  |  Spatial test: {len(X_spatial_test):,}")

    model_spatial = xgb.XGBRegressor(
        **XGB_PARAMS,
        random_state=RANDOM_STATE,
        monotone_constraints=mono_tuple,
    )
    model_spatial.fit(X_spatial_train, y_spatial_train, verbose=0)
    preds_spatial = model_spatial.predict(X_spatial_test)

    mae_sp = mean_absolute_error(y_spatial_test, preds_spatial)
    rmse_sp = float(np.sqrt(mean_squared_error(y_spatial_test, preds_spatial)))
    r2_sp = r2_score(y_spatial_test, preds_spatial)

    print(f"  Spatial hold-out — MAE: {mae_sp:.3f} C  |  RMSE: {rmse_sp:.3f}  |  R2: {r2_sp:.4f}")

    return {
        'zone': holdout_zone,
        'n_rows': int(holdout_n),
        'mae': round(mae_sp, 4),
        'rmse': round(rmse_sp, 4),
        'r2': round(r2_sp, 4),
    }


# ═══════════════════════════════════════════════════════════════════════════
# HELPER — SHAP Analysis
# ═══════════════════════════════════════════════════════════════════════════

def _shap_analysis(model, X_test, y_test, city_name, suffix=None):
    """Compute SHAP values and generate summary + waterfall plots.

    Returns dict of {feature_name: mean_abs_shap_value}.
    """
    # Subsample for SHAP
    n_sample = min(SHAP_SAMPLE_N, len(X_test))
    shap_sample = X_test.sample(n=n_sample, random_state=RANDOM_STATE)

    print(f"  Computing SHAP values for {len(shap_sample):,} sampled test points...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(shap_sample)

    # --- Beeswarm / Summary plot ---
    print("  Generating SHAP summary (beeswarm) plot...")
    summary_path = city_shap_path(city_name, 'summary', suffix=suffix)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, shap_sample, show=False, plot_size=(10, 6))
    plt.title(f'SHAP Feature Importance — {city_name} (Model A)', fontsize=13)
    plt.tight_layout()
    plt.savefig(str(summary_path), dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"  Saved: {summary_path.name}")

    # --- Waterfall plots for 3 interesting cells ---
    preds_sample = model.predict(shap_sample)

    idx_hot = int(np.argmax(preds_sample))
    idx_cool = int(np.argmin(preds_sample))
    idx_avg = int(np.argmin(np.abs(preds_sample - np.mean(preds_sample))))

    shap_explanation = shap.Explanation(
        values=shap_values,
        base_values=explainer.expected_value,
        data=shap_sample.values,
        feature_names=shap_sample.columns.tolist(),
    )

    waterfall_specs = [
        (idx_hot,  'Hotspot',      'waterfall_hotspot'),
        (idx_cool, 'Cool Spot',    'waterfall_coolspot'),
        (idx_avg,  'Near-Average', 'waterfall_average'),
    ]

    for idx, label, plot_key in waterfall_specs:
        pred_val = preds_sample[idx]
        print(f"\n  {label}: predicted LST = {pred_val:.2f} C")
        for feat, val, sv in zip(
            shap_sample.columns,
            shap_sample.iloc[idx].values,
            shap_values[idx],
        ):
            print(f"    {feat}: value={val:.4f}, SHAP={sv:+.3f} C")

        wf_path = city_shap_path(city_name, plot_key, suffix=suffix)
        plt.figure(figsize=(8, 5))
        shap.plots.waterfall(shap_explanation[idx], show=False)
        plt.title(f'SHAP Waterfall — {city_name} {label} ({pred_val:.1f} C)', fontsize=12)
        plt.tight_layout()
        plt.savefig(str(wf_path), dpi=150, bbox_inches='tight')
        plt.close('all')
        print(f"  Saved: {wf_path.name}")

    # --- Compute mean |SHAP| per feature ---
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = {
        feat: float(mean_abs_shap[i])
        for i, feat in enumerate(shap_sample.columns)
    }

    # Domain sanity check
    top_feat = max(shap_importance, key=shap_importance.get)
    print(f"\n  Top SHAP driver: {top_feat}")

    return shap_importance


# ═══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    if len(sys.argv) >= 2:
        city = sys.argv[1]
        path = sys.argv[2] if len(sys.argv) >= 3 else None
        result = train_city(city, data_path=path)
    else:
        print("Usage: python train_city_model.py <CityName> [data_path.csv]")
        print("Example: python train_city_model.py Kolkata")
        sys.exit(1)

    print_header("DONE")
    print(f"  Model R2: {result['model_r2']:.4f}  |  MAE: {result['model_mae']:.3f} C")
    print(f"  Spatial R2: {result['spatial_r2']:.4f}")
    print(f"  Model saved to: {result['model_path']}")
