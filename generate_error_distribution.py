"""
generate_error_distribution.py
=============================================================================
Generates the Error Distribution (Residual Analysis) plot for the XGBoost
model in BizChainConnect, matching the target academic visual format:
- Centered zero-error red dashed line
- Orchid/purple histogram bars with white separation borders
- Kernel Density Estimate (KDE) curve overlay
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
import seaborn as sns
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, 'data', 'features', 'Time series features_ml.csv')
MODEL_FILE = os.path.join(BASE_DIR, 'models', 'xgb_model.joblib')
FIG_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# 1. Load and prepare feature dataset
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

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05, random_state=42, shuffle=True)

# 2. Load model and compute test set residuals
loaded = joblib.load(MODEL_FILE)
models = loaded['model'] if isinstance(loaded, dict) else loaded
if not isinstance(models, list):
    models = [models]

dtest = xgb.DMatrix(X_test)
preds_test = [m.predict(dtest) for m in models]
y_pred_log_test = np.mean(preds_test, axis=0)
y_pred_test = np.rint(np.expm1(y_pred_log_test))
y_true_test = np.expm1(y_test)
residuals = y_true_test - y_pred_test

# 3. Create plot matching requested design
fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=300)

fig.patch.set_facecolor('white')
ax.set_facecolor('white')

# Histogram + KDE
sns.histplot(
    residuals,
    bins=25,
    kde=True,
    color='#A24B97',
    edgecolor='white',
    linewidth=0.9,
    line_kws={'color': '#6E1A69', 'linewidth': 1.8},
    ax=ax
)

# Reference red dashed line at x = 0
ax.axvline(0, color='red', linestyle='--', linewidth=1.8, zorder=5)

# Styling and labels
ax.set_title('Error Distribution (Residuals)', fontsize=12.5, pad=12, color='#222222', weight='normal')
ax.set_xlabel('Residuals (Actual - Predicted)', fontsize=10, labelpad=8, color='#333333')
ax.set_ylabel('Count', fontsize=10, labelpad=8, color='#333333')

# Faint grid lines and bordered box
ax.grid(True, linestyle='-', alpha=0.35, color='#E2E2E2', zorder=0)
for spine in ax.spines.values():
    spine.set_color('#C8C8C8')
    spine.set_linewidth(1.0)

ax.tick_params(colors='#333333', labelsize=9)

plt.tight_layout()

# Save figure
out_path = os.path.join(FIG_DIR, 'error_distribution_residuals.png')
plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
plt.close()

print(f"Generated successfully: {out_path}")

if __name__ == "__main__":
    pass

