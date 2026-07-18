"""
Delhi Urban Heat Model — Physics-Informed XGBoost with SHAP Attribution
=========================================================================
Predicts Land Surface Temperature (LST) from physical/spatial features for
~2.95M 30×30m grid cells in Delhi.

"Physics-informed" justification: monotonic constraints hard-code known
physical relationships (more vegetation → never higher heat, etc.) into the
model structure itself.

Output artifacts for downstream scenario simulation:
  - delhi_lst_model.json              (primary Model A, no ward features)
  - delhi_lst_model_with_ward.json    (secondary Model B, benchmark only)
  - delhi_feature_columns.json        (ordered feature list for Model A)
  - delhi_feature_columns_with_ward.json
  - delhi_cleaned_data.parquet        (cleaned DataFrame, all rows)
  - delhi_model_evaluation.png        (pred vs actual scatter)
  - delhi_shap_summary.png            (SHAP beeswarm)
  - delhi_shap_waterfall_hotspot.png  (individual hotspot explanation)
  - delhi_shap_waterfall_coolspot.png (individual cool spot explanation)
  - delhi_shap_waterfall_average.png  (near-average cell explanation)
  - delhi_evaluation_metrics.json     (model metrics as JSON)
"""

import sys
import json
import warnings
import numpy as np
import pandas as pd

# Fix Windows cp1252 console encoding — allow Unicode symbols in output
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — safe for headless runs
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.dummy import DummyRegressor
import shap

warnings.filterwarnings('ignore', category=FutureWarning)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
CSV_PATH = 'delhi_cleaned.csv'
RANDOM_STATE = 42
TEST_SIZE = 0.2
SHAP_SAMPLE_N = 10_000  # subsample for SHAP plots (full test set is ~590K)

# XGBoost hyperparameters (per spec)
XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
)

# Features that carry physical meaning — the ONLY ones used for the primary model
# Note: Delhi dataset does not have 'dist_to_water_m', so we use NDVI, NDWI, and NDBI.
PHYSICAL_FEATURES = ['_ndvimean', '_ndwimean', '_ndbimean']

# Monotonic constraints on physical features:
#   NDVI  → -1 (more vegetation must never predict HIGHER heat)
#   NDWI  → -1 (more water-like must never predict HIGHER heat)
#   NDBI  → +1 (more built-up must never predict LOWER heat)
PHYSICAL_MONOTONE = {
    '_ndvimean': -1,
    '_ndwimean': -1,
    '_ndbimean': +1,
}

TARGET = '_lstdelhimean'

# Columns to EXCLUDE from features (per spec):
#   row_index/col_index = array positions, not physical quantities
#   left/top/right/bottom = UTM coordinates — using them would let the model
#     "cheat" by memorizing spatial location instead of learning physics
EXCLUDE_COLS = {'fid', 'id', 'left', 'top', 'right', 'bottom',
                'row_index', 'col_index', TARGET, 'NAME'}


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1 — Data Cleaning & Exploratory Checks
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 72)
print("STEP 1 — Data Cleaning & EDA")
print("=" * 72)

df = pd.read_csv(CSV_PATH, low_memory=False)
print(f"\nRows loaded: {len(df):,}")

# Synthesize spatial zones to act as pseudo-wards (since Delhi CSV lacks a NAME/ward column)
# We partition the grid into 400x400 cell bins to create 25 geographic zones.
# This allows us to replicate the exact same Model B (spatial benchmark) and spatial split validation.
df['NAME'] = 'zone_' + (df['row_index'] // 400).astype(str) + '_' + (df['col_index'] // 400).astype(str)

# Drop rows where LST is NaN or 0 (0 likely = no valid Landsat pixel / cloud mask)
n_before = len(df)
df = df[df[TARGET].notna() & (df[TARGET] != 0)].copy()
n_after = len(df)
print(f"Rows after dropping LST NaN/zero: {n_after:,}  (dropped {n_before - n_after:,})")

# NaN counts
print("\nNaN counts per column:")
print(df.isnull().sum().to_string())

# Numeric summary
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print("\nNumeric column statistics:")
print(df[numeric_cols].describe().T[['min', 'max', 'mean', 'std']].to_string())

# Sanity checks
lst_min, lst_max = df[TARGET].min(), df[TARGET].max()
print(f"\nLST range: {lst_min:.2f} – {lst_max:.2f} °C", end="")
if 20 < lst_min and lst_max < 65:
    print("  ✓ plausible for Delhi")
else:
    print("  ⚠ OUTSIDE expected range — investigate!")

for idx_col in ['_ndvimean', '_ndwimean', '_ndbimean']:
    cmin, cmax = df[idx_col].min(), df[idx_col].max()
    ok = "✓" if -1.01 <= cmin and cmax <= 1.01 else "⚠"
    print(f"{idx_col}: [{cmin:.4f}, {cmax:.4f}]  {ok}")

# --- Ward diagnostic ---
water_like_pct = (df['_ndwimean'] > 0.2).mean() * 100
print(f"\nOverall water-like pixels (NDWI>0.2): {water_like_pct:.1f}%")
print("Note: Delhi CSV lacks a ward column, so we synthesized 25 spatial zones of 400x400 pixels to act as pseudo-wards.")

print(f"\nUnique synthesized zones: {df['NAME'].nunique()}")
print(df['NAME'].value_counts().to_string())


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2 — Feature Engineering & Train/Test Split
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("STEP 2 — Feature Engineering & Train/Test Split")
print("=" * 72)

y = df[TARGET].values

# --- Model A features: 3 physical features only ---
X_A = df[PHYSICAL_FEATURES].copy()
print(f"\nModel A features ({len(PHYSICAL_FEATURES)}): {PHYSICAL_FEATURES}")

# --- Model B features: physical + one-hot zone dummies ---
X_B = df[PHYSICAL_FEATURES].copy()
ward_dummies = pd.get_dummies(df['NAME'], prefix='ward', drop_first=True, dtype=float)
X_B = pd.concat([X_B, ward_dummies], axis=1)
ward_dummy_cols = ward_dummies.columns.tolist()
print(f"Model B features ({len(X_B.columns)}): {PHYSICAL_FEATURES} + "
      f"{len(ward_dummy_cols)} zone dummies")

# Train/test split (same split for both models — fair comparison)
X_A_train, X_A_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X_A, y, df.index, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
X_B_train = X_B.loc[idx_train]
X_B_test = X_B.loc[idx_test]

print(f"\nTrain size: {len(X_A_train):,}   Test size: {len(X_A_test):,}")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3 — Model Training
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("STEP 3 — Model Training")
print("=" * 72)

# --- Baseline (predict mean) ---
print("\n--- Baseline (predict mean) ---")
baseline = DummyRegressor(strategy='mean')
baseline.fit(X_A_train, y_train)
baseline_preds = baseline.predict(X_A_test)
baseline_mae = mean_absolute_error(y_test, baseline_preds)
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_preds))
baseline_r2 = r2_score(y_test, baseline_preds)
print(f"Baseline MAE: {baseline_mae:.3f} °C  |  RMSE: {baseline_rmse:.3f}  |  R²: {baseline_r2:.4f}")

# --- Model A: XGBoost, 3 physical features, monotonic constraints ---
print("\n--- Model A: XGBoost (3 physical features, monotonic constraints) ---")
model_A = xgb.XGBRegressor(
    **XGB_PARAMS,
    monotone_constraints=PHYSICAL_MONOTONE,
)
model_A.fit(X_A_train, y_train, eval_set=[(X_A_test, y_test)], verbose=50)
preds_A = model_A.predict(X_A_test)
mae_A = mean_absolute_error(y_test, preds_A)
rmse_A = np.sqrt(mean_squared_error(y_test, preds_A))
r2_A = r2_score(y_test, preds_A)
print(f"Model A — MAE: {mae_A:.3f} °C  |  RMSE: {rmse_A:.3f}  |  R²: {r2_A:.4f}")

# --- Model B: XGBoost, physical + zone dummies (SECONDARY benchmark) ---
print("\n--- Model B: XGBoost (physical + zone dummies, benchmark) ---")

# Build monotonic constraints dict for Model B:
monotone_B = dict(PHYSICAL_MONOTONE)  # copy
for col in ward_dummy_cols:
    monotone_B[col] = 0  # no monotonic assumption for categorical dummies

model_B = xgb.XGBRegressor(
    **XGB_PARAMS,
    monotone_constraints=monotone_B,
)
model_B.fit(X_B_train, y_train, eval_set=[(X_B_test, y_test)], verbose=50)
preds_B = model_B.predict(X_B_test)
mae_B = mean_absolute_error(y_test, preds_B)
rmse_B = np.sqrt(mean_squared_error(y_test, preds_B))
r2_B = r2_score(y_test, preds_B)
print(f"Model B — MAE: {mae_B:.3f} °C  |  RMSE: {rmse_B:.3f}  |  R²: {r2_B:.4f}")

# Verify monotonic constraints actually applied on Model B
print("\nModel B monotonic constraints from get_params():")
print(model_B.get_params()['monotone_constraints'])
print(f"(Should show -1/-1/+1 for physical features, 0 for {len(ward_dummy_cols)} zone dummies)")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 4 — Evaluation Summary & Scatter Plot
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("STEP 4 — Evaluation Summary")
print("=" * 72)

print(f"\n{'Model':<30} {'MAE (°C)':>10} {'RMSE (°C)':>11} {'R²':>8}")
print("-" * 63)
print(f"{'Baseline (predict mean)':<30} {baseline_mae:>10.3f} {baseline_rmse:>11.3f} {baseline_r2:>8.4f}")
print(f"{'Model A (physical only)':<30} {mae_A:>10.3f} {rmse_A:>11.3f} {r2_A:>8.4f}")
print(f"{'Model B (physical + zone)':<30} {mae_B:>10.3f} {rmse_B:>11.3f} {r2_B:>8.4f}")

improvement_A = (baseline_mae - mae_A) / baseline_mae * 100
improvement_B_over_A = (mae_A - mae_B) / mae_A * 100
print(f"\nModel A improves over baseline MAE by {improvement_A:.1f}%")
print(f"Model B improves over Model A MAE by {improvement_B_over_A:.1f}%")
if abs(improvement_B_over_A) < 5:
    print("→ Zone dummies add negligible accuracy — physical features alone explain "
          "LST well. This is the CLEANER result for driver attribution.")
else:
    print("→ Zone dummies add meaningful accuracy — note as limitation: model partly "
          "relies on location rather than pure physics.")

# Scatter plot: predicted vs actual
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, preds, title, r2, mae in [
    (axes[0], preds_A, f'Model A (physical only)\nR²={r2_A:.4f}, MAE={mae_A:.2f}°C', r2_A, mae_A),
    (axes[1], preds_B, f'Model B (physical + zone)\nR²={r2_B:.4f}, MAE={mae_B:.2f}°C', r2_B, mae_B),
]:
    # Subsample for plotting (dense dataset)
    rng = np.random.RandomState(42)
    plot_idx = rng.choice(len(y_test), size=min(20_000, len(y_test)), replace=False)
    ax.scatter(preds[plot_idx], y_test[plot_idx], alpha=0.1, s=2, c='orangered')  # Orange theme for Delhi
    lims = [min(preds.min(), y_test.min()) - 1, max(preds.max(), y_test.max()) + 1]
    ax.plot(lims, lims, 'k--', linewidth=1.5, label='Perfect prediction')
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel('Predicted LST (°C)', fontsize=12)
    ax.set_ylabel('Actual LST (°C)', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10)
    ax.set_aspect('equal')

fig.suptitle('Delhi Urban Heat Model — Predicted vs Actual LST', fontsize=15, y=1.02)
fig.tight_layout()
fig.savefig('delhi_model_evaluation.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("\nSaved: delhi_model_evaluation.png")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 5 — SHAP Driver Attribution (Model A only)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("STEP 5 — SHAP Driver Attribution (Model A — primary model)")
print("=" * 72)

# Subsample test set for SHAP
shap_sample = X_A_test.sample(n=min(SHAP_SAMPLE_N, len(X_A_test)),
                               random_state=RANDOM_STATE)

print(f"Computing SHAP values for {len(shap_sample):,} sampled test points...")
explainer = shap.TreeExplainer(model_A)
shap_values = explainer.shap_values(shap_sample)

# --- SHAP beeswarm / summary plot ---
print("Generating SHAP summary (beeswarm) plot...")
fig_shap = plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, shap_sample, show=False, plot_size=(10, 6))
plt.title('SHAP Feature Importance — Drivers of Urban Heat (Delhi Model A)', fontsize=13)
plt.tight_layout()
plt.savefig('delhi_shap_summary.png', dpi=150, bbox_inches='tight')
plt.close('all')
print("Saved: delhi_shap_summary.png")

# --- SHAP waterfall plots for individual interesting cells ---
preds_sample = model_A.predict(shap_sample)
idx_hot = np.argmax(preds_sample)
idx_cool = np.argmin(preds_sample)
idx_avg = np.argmin(np.abs(preds_sample - np.mean(preds_sample)))

shap_explanation = shap.Explanation(
    values=shap_values,
    base_values=explainer.expected_value,
    data=shap_sample.values,
    feature_names=shap_sample.columns.tolist()
)

for idx, label, fname in [
    (idx_hot, 'Hotspot', 'delhi_shap_waterfall_hotspot.png'),
    (idx_cool, 'Cool Spot', 'delhi_shap_waterfall_coolspot.png'),
    (idx_avg, 'Near-Average', 'delhi_shap_waterfall_average.png'),
]:
    pred_val = preds_sample[idx]
    print(f"\n{label}: predicted LST = {pred_val:.2f}°C")
    for feat, val, sv in zip(
        shap_sample.columns,
        shap_sample.iloc[idx].values,
        shap_values[idx]
    ):
        print(f"  {feat}: value={val:.4f}, SHAP={sv:+.3f}°C")

    fig_wf = plt.figure(figsize=(8, 5))
    shap.plots.waterfall(shap_explanation[idx], show=False)
    plt.title(f'SHAP Waterfall — {label} (predicted {pred_val:.1f}°C)', fontsize=12)
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close('all')
    print(f"Saved: {fname}")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 6 — Sanity Checks
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("STEP 6 — Sanity Checks & Domain Validation")
print("=" * 72)

# Global SHAP importance ranking
mean_abs_shap = np.abs(shap_values).mean(axis=0)
importance_order = np.argsort(mean_abs_shap)[::-1]
print("\nSHAP feature importance ranking (mean |SHAP value|):")
for rank, i in enumerate(importance_order, 1):
    print(f"  {rank}. {shap_sample.columns[i]:<20s}  mean|SHAP| = {mean_abs_shap[i]:.4f} °C")

top_feat = shap_sample.columns[importance_order[0]]
print(f"\nTop driver: {top_feat}")

# Domain check: NDVI and NDBI should be near the top
top_two = set(shap_sample.columns[importance_order[:2]])
if {'_ndvimean', '_ndbimean'} & top_two:
    print("✓ NDVI/NDBI among top-2 features — consistent with UHI literature")
else:
    print("⚠ NDVI/NDBI NOT in top-2 — investigate potential artifact or leakage")

# Monotonic constraint verification
print("\nMonotonic constraint spot-check (NDVI):")
test_row = X_A_test.iloc[[0]].copy()
test_low = test_row.copy()
test_high = test_row.copy()
test_low['_ndvimean'] = 0.0
test_high['_ndvimean'] = 0.5
pred_low = model_A.predict(test_low)[0]
pred_high = model_A.predict(test_high)[0]
print(f"  NDVI=0.0 → predicted {pred_low:.2f}°C")
print(f"  NDVI=0.5 → predicted {pred_high:.2f}°C")
if pred_high <= pred_low:
    print("  ✓ Higher NDVI → lower or equal predicted LST (constraint works)")
else:
    print("  ✗ CONSTRAINT VIOLATED — investigate!")

print("\nMonotonic constraint spot-check (NDBI):")
test_low_b = test_row.copy()
test_high_b = test_row.copy()
test_low_b['_ndbimean'] = -0.2
test_high_b['_ndbimean'] = 0.4
pred_low_b = model_A.predict(test_low_b)[0]
pred_high_b = model_A.predict(test_high_b)[0]
print(f"  NDBI=-0.2 → predicted {pred_low_b:.2f}°C")
print(f"  NDBI=0.4  → predicted {pred_high_b:.2f}°C")
if pred_high_b >= pred_low_b:
    print("  ✓ Higher NDBI → higher or equal predicted LST (constraint works)")
else:
    print("  ✗ CONSTRAINT VIOLATED — investigate!")


# ═══════════════════════════════════════════════════════════════════════════
# SPATIAL SPLIT — Secondary Comparison
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("SPATIAL SPLIT — Secondary Comparison")
print("=" * 72)

# Hold out one entire zone as the test set to test generalization.
# We pick the largest zone by row count.
ward_counts = df['NAME'].value_counts()
holdout_ward = ward_counts.idxmax()
holdout_n = ward_counts.max()
print(f"\nHolding out synthesized zone '{holdout_ward}' ({holdout_n:,} rows) as spatial test set")

spatial_test_mask = df['NAME'] == holdout_ward
X_spatial_test = X_A.loc[spatial_test_mask]
y_spatial_test = y[spatial_test_mask]
X_spatial_train = X_A.loc[~spatial_test_mask]
y_spatial_train = y[~spatial_test_mask]

print(f"Spatial train: {len(X_spatial_train):,}  |  Spatial test: {len(X_spatial_test):,}")

model_spatial = xgb.XGBRegressor(
    **XGB_PARAMS,
    monotone_constraints=PHYSICAL_MONOTONE,
)
model_spatial.fit(X_spatial_train, y_spatial_train, verbose=0)
preds_spatial = model_spatial.predict(X_spatial_test)
mae_spatial = mean_absolute_error(y_spatial_test, preds_spatial)
rmse_spatial = np.sqrt(mean_squared_error(y_spatial_test, preds_spatial))
r2_spatial = r2_score(y_spatial_test, preds_spatial)

print(f"\nSpatial hold-out results (zone '{holdout_ward}'):")
print(f"  MAE: {mae_spatial:.3f} °C  |  RMSE: {rmse_spatial:.3f}  |  R²: {r2_spatial:.4f}")
print(f"\nComparison — Random split Model A:")
print(f"  MAE: {mae_A:.3f} °C  |  RMSE: {rmse_A:.3f}  |  R²: {r2_A:.4f}")
if mae_spatial > mae_A * 1.3:
    print("⚠ Spatial split MAE is >30% worse than random split — confirms "
          "significant spatial autocorrelation. Random split R² is overstated.")
else:
    print("✓ Spatial split performance is within 30% of random split — model "
          "generalizes reasonably to unseen areas.")


# ═══════════════════════════════════════════════════════════════════════════
# OUTPUT ARTIFACTS
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("Saving Output Artifacts")
print("=" * 72)

# 1. Trained models
model_A.save_model('delhi_lst_model.json')
model_A.save_model('delhi_lst_model_no_ward.json')
print("Saved: delhi_lst_model.json (primary Model A)")
print("Saved: delhi_lst_model_no_ward.json (same, explicit name)")

model_B.save_model('delhi_lst_model_with_ward.json')
print("Saved: delhi_lst_model_with_ward.json (benchmark Model B)")

# 2. Feature column lists
with open('delhi_feature_columns.json', 'w') as f:
    json.dump(PHYSICAL_FEATURES, f, indent=2)
print("Saved: delhi_feature_columns.json")

with open('delhi_feature_columns_with_ward.json', 'w') as f:
    json.dump(list(X_B.columns), f, indent=2)
print("Saved: delhi_feature_columns_with_ward.json")

# 3. Cleaned DataFrame as parquet
df.to_parquet('delhi_cleaned_data.parquet', index=False)
print("Saved: delhi_cleaned_data.parquet")

# 4. Evaluation metrics as JSON
metrics = {
    'baseline': {'mae': baseline_mae, 'rmse': baseline_rmse, 'r2': baseline_r2},
    'model_A_physical_only': {'mae': mae_A, 'rmse': rmse_A, 'r2': r2_A},
    'model_B_with_ward': {'mae': mae_B, 'rmse': rmse_B, 'r2': r2_B},
    'spatial_holdout': {
        'ward': holdout_ward,
        'mae': mae_spatial, 'rmse': rmse_spatial, 'r2': r2_spatial
    },
    'notes': {
        'random_split': 'test_size=0.2, random_state=42. Likely overstates '
                        'performance due to spatial autocorrelation.',
        'spatial_split': f'Entire synthesized zone "{holdout_ward}" held out as test set. '
                         f'More realistic generalization estimate.',
        'monotonic_constraints': 'NDVI→-1, NDWI→-1, NDBI→+1',
        'primary_model': 'Model A (physical features only) — used for SHAP '
                         'attribution and scenario simulation.',
    }
}
with open('delhi_evaluation_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print("Saved: delhi_evaluation_metrics.json")


print("\n" + "=" * 72)
print("✓ ALL STEPS COMPLETE")
print("=" * 72)
print(f"""
Summary:
  • Model A (primary, 3 physical features): R²={r2_A:.4f}, MAE={mae_A:.3f}°C
  • Model B (benchmark, +zone dummies):     R²={r2_B:.4f}, MAE={mae_B:.3f}°C
  • Spatial hold-out (zone '{holdout_ward}'): R²={r2_spatial:.4f}, MAE={mae_spatial:.3f}°C
  • Baseline (predict mean):                 MAE={baseline_mae:.3f}°C

Output files:
  delhi_lst_model.json                  ← primary model for scenario simulation
  delhi_feature_columns.json            ← feature order for Model A
  delhi_cleaned_data.parquet            ← cleaned data for scenario simulation
  delhi_model_evaluation.png            ← pred vs actual scatter
  delhi_shap_summary.png                ← SHAP beeswarm (global driver ranking)
  delhi_shap_waterfall_hotspot.png      ← individual hotspot explanation
  delhi_shap_waterfall_coolspot.png     ← individual cool spot explanation
  delhi_shap_waterfall_average.png      ← near-average cell explanation
  delhi_evaluation_metrics.json         ← all metrics as JSON
""")
