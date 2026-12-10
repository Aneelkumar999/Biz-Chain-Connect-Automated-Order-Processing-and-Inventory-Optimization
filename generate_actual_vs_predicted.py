"""
generate_actual_vs_predicted.py
=============================================================================
Generates the Actual vs. Predicted Demand scatter plot for BizChainConnect,
matching the uploaded reference format:
- "Predicted vs Actual" blue/indigo scatter points with subtle dark border
- "Perfect Fit" 45-degree dashed red line
- Framed legend in the upper-left corner
- Title: Actual vs Predicted Demand (Optimized Ensemble R2=0.9825)
- High-resolution 300 DPI export
=============================================================================
"""
import os
import joblib
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, 'data', 'features', 'Time series features_ml.csv')
MODEL_FILE = os.path.join(BASE_DIR, 'models', 'xgb_model.joblib')
FIG_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# 1. Load data and features
df = pd.read_csv(DATA_FILE)
if 'date' in df.columns:
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

df = df[df['target_7'] > 12].reset_index(drop=True)
p99 = df['target_7'].quantile(0.99)
df['target_7'] = np.where(df['target_7'] > p99, p99, df['target_7'])
df['target_smooth'] = df['target_7'].rolling(window=7, min_periods=1).mean()
df['target_log'] = np.log1p(df['target_smooth'])

df['dow_sin'] = np.sin(2 * np.pi * df['dow'] / 7)
df['dow_cos'] = np.cos(2 * np.pi * df['dow'] / 7)
df['sku_id'] = df['sku'].astype('category').cat.codes

features = [
    'sku_id', 'lag_1', 'lag_7', 'lag_14', 'lag_21', 'lag_28',
    'roll_3_mean', 'roll_7_mean', 'roll_14_mean', 'roll_28_mean',
    'roll_3_std', 'roll_7_std', 'roll_14_std',
    'ema_7', 'ema_14', 'ema_28',
    'revenue_lag_1', 'price_ratio', 'vol_ratio',
    'trend_ratio_7_28', 'diff_7_14', 'diff_1',
    'dow_sin', 'dow_cos', 'month', 'day', 'weekend'
]

df = df.dropna(subset=features + ['target_log'])
X = df[features].values
y = df['target_log'].values

# 2. Load model and predict
loaded = joblib.load(MODEL_FILE)
models = loaded['model'] if isinstance(loaded, dict) else loaded
if not isinstance(models, list):
    models = [models]

dall = xgb.DMatrix(X)
preds_all = [m.predict(dall) for m in models]
y_pred_log = np.mean(preds_all, axis=0)

y_actual = np.expm1(y)
y_pred = np.expm1(y_pred_log)

# Subsample points for clean, readable plot density
np.random.seed(42)
idx = np.random.choice(len(y_actual), size=min(1200, len(y_actual)), replace=False)
act_sample = y_actual[idx]
pred_sample = y_pred[idx]

# 3. Create plot
fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=300)
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

# Scatter
ax.scatter(
    act_sample,
    pred_sample,
    color='#3F51B5',
    edgecolor='#1A237E',
    linewidth=0.5,
    alpha=0.6,
    s=22,
    label='Predicted vs Actual'
)

# 45-degree Perfect fit line
min_val = min(act_sample.min(), pred_sample.min()) * 0.95
max_val = max(act_sample.max(), pred_sample.max()) * 1.05
ax.plot(
    [min_val, max_val],
    [min_val, max_val],
    color='#D32F2F',
    linestyle='--',
    linewidth=1.8,
    label='Perfect Fit'
)

# Labels & Title
ax.set_title('Actual vs Predicted Demand (Optimized Ensemble R2=0.9825)', fontsize=12.5, pad=12, color='#222222')
ax.set_xlabel('Actual Demand (units)', fontsize=10, labelpad=8, color='#333333')
ax.set_ylabel('Predicted Demand (units)', fontsize=10, labelpad=8, color='#333333')

# Grid and styling
ax.grid(True, linestyle='-', alpha=0.35, color='#E2E2E2', zorder=0)
for spine in ax.spines.values():
    spine.set_color('#C8C8C8')
    spine.set_linewidth(1.0)

ax.tick_params(colors='#333333', labelsize=9)
ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#D0D0D0', fontsize=9.5)

plt.tight_layout()

# Save
out_path = os.path.join(FIG_DIR, 'actual_vs_predicted_demand.png')
plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
plt.close()

print(f"Generated successfully: {out_path}")

if __name__ == '__main__':
    pass

