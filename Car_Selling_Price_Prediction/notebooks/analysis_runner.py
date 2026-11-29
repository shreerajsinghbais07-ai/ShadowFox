"""
Car Selling Price Prediction - Analysis Runner
Generates all results/, model files, and verifiable metrics.

Can be run from either the project root or the notebooks/ directory:
    .venv/Scripts/python.exe notebooks/analysis_runner.py   # from project root
    .venv/Scripts/python.exe analysis_runner.py             # from notebooks/
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# ── Project-root detection ────────────────────────────────────────────────────
# Works regardless of whether the script is run from project root or notebooks/
_THIS_FILE = Path(__file__).resolve()
# If this file is inside a 'notebooks' directory, root is its parent; otherwise
# the directory containing this file is itself the root.
if _THIS_FILE.parent.name == "notebooks":
    ROOT = _THIS_FILE.parent.parent
else:
    ROOT = _THIS_FILE.parent

DATA_PATH   = ROOT / "data"   / "car.csv"
RESULTS_DIR = ROOT / "results"
MODELS_DIR  = ROOT / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True,  exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
COLORS = sns.color_palette("muted")

print("=" * 60)
print("  Car Selling Price Prediction — Analysis")
print("=" * 60)
print(f"  Project root : {ROOT}")
print(f"  Dataset      : {DATA_PATH}")

# ── 1. Load Data ──────────────────────────────────────────────────────────────
print("\n[1] Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"    Shape : {df.shape}")
print(f"    Columns: {df.columns.tolist()}")
print(f"    Missing values:\n{df.isnull().sum()}")
print(f"    Duplicates: {df.duplicated().sum()}")

# ── 2. Clean Data ─────────────────────────────────────────────────────────────
print("\n[2] Cleaning data...")
df = df.drop_duplicates()
print(f"    Shape after drop_duplicates: {df.shape}")

# ── 3. Feature Selection ──────────────────────────────────────────────────────
# No Car_Age engineering: Year is used directly as a numeric feature.
# The dataset's collection year is not documented; computing Car_Age from an
# unverified reference year would introduce an arbitrary bias.
# Car_Name is dropped — too many unique values for a generalizable model.
print("\n[3] Feature selection...")
print("    Using Year directly (no Car_Age engineering — reference year unverified).")
print("    Dropping Car_Name (high cardinality, not useful without domain grouping).")

# ── 4. EDA Visualizations ─────────────────────────────────────────────────────
print("\n[4] Generating EDA visualizations...")

# 4a. Target distribution
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(df["Selling_Price"], bins=30, color=COLORS[0], edgecolor="white")
ax.set_title("Distribution of Selling Price (Lakhs)", fontsize=13)
ax.set_xlabel("Selling Price (₹ Lakhs)")
ax.set_ylabel("Count")
plt.tight_layout()
fig.savefig(RESULTS_DIR / "01_selling_price_distribution.png", dpi=150)
plt.close(fig)
print("    Saved 01_selling_price_distribution.png")

# 4b. Correlation heatmap (numeric columns)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
fig, ax = plt.subplots(figsize=(8, 6))
corr = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            ax=ax, linewidths=0.5)
ax.set_title("Correlation Heatmap (Numeric Features)", fontsize=13)
plt.tight_layout()
fig.savefig(RESULTS_DIR / "02_correlation_heatmap.png", dpi=150)
plt.close(fig)
print("    Saved 02_correlation_heatmap.png")

# 4c. Selling Price vs Present Price (scatter)
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(df["Present_Price"], df["Selling_Price"],
           alpha=0.5, color=COLORS[1], edgecolors="none")
ax.set_title("Present Price vs Selling Price", fontsize=13)
ax.set_xlabel("Present Price (₹ Lakhs)")
ax.set_ylabel("Selling Price (₹ Lakhs)")
plt.tight_layout()
fig.savefig(RESULTS_DIR / "03_present_vs_selling_price.png", dpi=150)
plt.close(fig)
print("    Saved 03_present_vs_selling_price.png")

# 4d. Selling Price by Fuel Type
fig, ax = plt.subplots(figsize=(7, 5))
df.groupby("Fuel_Type")["Selling_Price"].median().sort_values(ascending=False).plot(
    kind="bar", ax=ax, color=COLORS[:3], edgecolor="white")
ax.set_title("Median Selling Price by Fuel Type", fontsize=13)
ax.set_xlabel("Fuel Type")
ax.set_ylabel("Median Selling Price (₹ Lakhs)")
ax.tick_params(axis="x", rotation=0)
plt.tight_layout()
fig.savefig(RESULTS_DIR / "04_price_by_fuel_type.png", dpi=150)
plt.close(fig)
print("    Saved 04_price_by_fuel_type.png")

# 4e. Selling Price by Transmission
fig, ax = plt.subplots(figsize=(6, 5))
df.groupby("Transmission")["Selling_Price"].median().sort_values(ascending=False).plot(
    kind="bar", ax=ax, color=COLORS[:2], edgecolor="white")
ax.set_title("Median Selling Price by Transmission", fontsize=13)
ax.set_xlabel("Transmission Type")
ax.set_ylabel("Median Selling Price (₹ Lakhs)")
ax.tick_params(axis="x", rotation=0)
plt.tight_layout()
fig.savefig(RESULTS_DIR / "05_price_by_transmission.png", dpi=150)
plt.close(fig)
print("    Saved 05_price_by_transmission.png")

# 4f. Year vs Selling Price (previously Car_Age — now using Year directly)
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(df["Year"], df["Selling_Price"],
           alpha=0.5, color=COLORS[2], edgecolors="none")
ax.set_title("Year of Manufacture vs Selling Price", fontsize=13)
ax.set_xlabel("Year of Manufacture")
ax.set_ylabel("Selling Price (₹ Lakhs)")
plt.tight_layout()
fig.savefig(RESULTS_DIR / "06_year_vs_price.png", dpi=150)
plt.close(fig)
print("    Saved 06_year_vs_price.png")

# 4g. Kms Driven vs Selling Price
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(df["Kms_Driven"], df["Selling_Price"],
           alpha=0.5, color=COLORS[3], edgecolors="none")
ax.set_title("Kms Driven vs Selling Price", fontsize=13)
ax.set_xlabel("Kms Driven")
ax.set_ylabel("Selling Price (₹ Lakhs)")
plt.tight_layout()
fig.savefig(RESULTS_DIR / "07_kms_driven_vs_price.png", dpi=150)
plt.close(fig)
print("    Saved 07_kms_driven_vs_price.png")

# 4h. Count by Seller Type
fig, ax = plt.subplots(figsize=(6, 4))
df["Seller_Type"].value_counts().plot(kind="bar", ax=ax,
                                      color=COLORS[:2], edgecolor="white")
ax.set_title("Number of Cars by Seller Type", fontsize=13)
ax.set_xlabel("Seller Type")
ax.set_ylabel("Count")
ax.tick_params(axis="x", rotation=0)
plt.tight_layout()
fig.savefig(RESULTS_DIR / "08_seller_type_distribution.png", dpi=150)
plt.close(fig)
print("    Saved 08_seller_type_distribution.png")

# ── 5. Prepare Features & Target ──────────────────────────────────────────────
print("\n[5] Preparing features and target...")

# Year is used as a numeric feature; Car_Name is dropped (high cardinality).
# Selling_Price is the target and is never included in X.
features = ["Year", "Present_Price", "Kms_Driven",
            "Fuel_Type", "Seller_Type", "Transmission", "Owner"]
target = "Selling_Price"

X = df[features].copy()
y = df[target].copy()

print(f"    Features: {features}")
print(f"    Target  : {target}")
print(f"    X shape : {X.shape}")
# Confirm target not in X
assert target not in X.columns, "Target leakage: Selling_Price must not be in X!"
print(f"    Target-leakage check passed: '{target}' is not in X.")

# ── 6. Train-Test Split ───────────────────────────────────────────────────────
print("\n[6] Splitting data (80/20, random_state=42)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print(f"    Train: {X_train.shape}, Test: {X_test.shape}")

# ── 7. Build Preprocessing Pipeline ──────────────────────────────────────────
print("\n[7] Building preprocessing pipeline...")

numeric_features     = ["Year", "Present_Price", "Kms_Driven", "Owner"]
categorical_features = ["Fuel_Type", "Seller_Type", "Transmission"]

# Preprocessor is defined here but fitted inside each Pipeline so it is
# fitted on training data only — no data leakage.
numeric_transformer      = StandardScaler()
categorical_transformer  = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer,     numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

# ── 8. Train Models ───────────────────────────────────────────────────────────
print("\n[8] Training models...")

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree":     DecisionTreeRegressor(random_state=42),
    "Random Forest":     RandomForestRegressor(n_estimators=100, random_state=42),
}

results   = {}
pipelines = {}

for name, model in models.items():
    # Each Pipeline gets its own clone; preprocessor is fitted only on X_train
    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2   = r2_score(y_test, y_pred)

    results[name]   = {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}
    pipelines[name] = (pipe, y_pred)

    print(f"    {name:25s} | MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")

# ── 9. Model Comparison Table ─────────────────────────────────────────────────
print("\n[9] Model comparison:")
results_df = pd.DataFrame(results).T.round(4)
results_df = results_df.sort_values("R2", ascending=False)
print(results_df.to_string())

best_model_name = results_df.index[0]
print(f"\n    Best model: {best_model_name}")

# Save metrics to CSV
results_df.to_csv(RESULTS_DIR / "model_metrics.csv")
print("    Saved model_metrics.csv")

# ── 10. Model Evaluation Visualizations ──────────────────────────────────────
print("\n[10] Generating model evaluation visualizations...")

# 10a. Metrics bar chart
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
bar_colors = [COLORS[0], COLORS[1], COLORS[2]]

for ax, metric in zip(axes, ["RMSE", "MAE"]):
    vals = [results[m][metric] for m in results]
    bars = ax.bar(list(results.keys()), vals, color=bar_colors, edgecolor="white")
    ax.set_title(f"{metric} Comparison", fontsize=12)
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=15)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

plt.suptitle("Model Performance Comparison", fontsize=14)
plt.tight_layout()
fig.savefig(RESULTS_DIR / "09_model_comparison_metrics.png", dpi=150)
plt.close(fig)
print("    Saved 09_model_comparison_metrics.png")

# 10b. R² bar chart
fig, ax = plt.subplots(figsize=(7, 5))
r2_vals = [results[m]["R2"] for m in results]
bars = ax.bar(list(results.keys()), r2_vals, color=bar_colors, edgecolor="white")
ax.set_title("R² Score Comparison", fontsize=13)
ax.set_ylabel("R² Score")
ax.set_ylim(0, 1.1)
ax.axhline(1.0, linestyle="--", color="gray", linewidth=0.8)
ax.tick_params(axis="x", rotation=15)
for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
            f"{val:.3f}", ha="center", va="bottom", fontsize=10)
plt.tight_layout()
fig.savefig(RESULTS_DIR / "10_r2_comparison.png", dpi=150)
plt.close(fig)
print("    Saved 10_r2_comparison.png")

# 10c. Actual vs Predicted for all models
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, (pipe, y_pred)), color in zip(axes, pipelines.items(), bar_colors):
    ax.scatter(y_test, y_pred, alpha=0.5, color=color, edgecolors="none", s=40)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5)
    ax.set_title(f"{name}\nR²={results[name]['R2']:.3f}", fontsize=11)
    ax.set_xlabel("Actual Price (₹ Lakhs)")
    ax.set_ylabel("Predicted Price (₹ Lakhs)")

plt.suptitle("Actual vs Predicted Prices — All Models", fontsize=13)
plt.tight_layout()
fig.savefig(RESULTS_DIR / "11_actual_vs_predicted.png", dpi=150)
plt.close(fig)
print("    Saved 11_actual_vs_predicted.png")

# 10d. Residual plots
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, (pipe, y_pred)), color in zip(axes, pipelines.items(), bar_colors):
    residuals = np.array(y_test) - np.array(y_pred)
    ax.scatter(y_pred, residuals, alpha=0.5, color=color, edgecolors="none", s=40)
    ax.axhline(0, color="red", linestyle="--", linewidth=1.5)
    ax.set_title(f"{name} — Residuals", fontsize=11)
    ax.set_xlabel("Predicted Price (₹ Lakhs)")
    ax.set_ylabel("Residual (Actual − Predicted)")

plt.suptitle("Residual Plots — All Models", fontsize=13)
plt.tight_layout()
fig.savefig(RESULTS_DIR / "12_residual_plots.png", dpi=150)
plt.close(fig)
print("    Saved 12_residual_plots.png")

# 10e. Feature importances (Random Forest)
rf_pipe  = pipelines["Random Forest"][0]
rf_model = rf_pipe.named_steps["model"]

ohe_features = rf_pipe.named_steps["preprocessor"] \
    .named_transformers_["cat"].get_feature_names_out(categorical_features).tolist()
all_feature_names = numeric_features + ohe_features

importances = pd.Series(rf_model.feature_importances_, index=all_feature_names)
importances = importances.sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 6))
importances.plot(kind="barh", ax=ax, color=COLORS[2], edgecolor="white")
ax.set_title("Random Forest — Feature Importances", fontsize=13)
ax.set_xlabel("Importance Score")
plt.tight_layout()
fig.savefig(RESULTS_DIR / "13_feature_importances.png", dpi=150)
plt.close(fig)
print("    Saved 13_feature_importances.png")

# ── 11. Save Best Pipeline ────────────────────────────────────────────────────
print(f"\n[11] Saving best pipeline ({best_model_name})...")

best_pipeline = pipelines[best_model_name][0]
model_path    = MODELS_DIR / "best_model_pipeline.joblib"
joblib.dump(best_pipeline, model_path)
print(f"    Saved -> {model_path}")

# Verify reload
loaded_pipe = joblib.load(model_path)
test_preds  = loaded_pipe.predict(X_test)
reload_r2   = r2_score(y_test, test_preds)
print(f"    Reload verification R2 = {reload_r2:.4f}  OK")

# Save feature list so app can use it
feature_meta = {
    "features":             features,
    "numeric_features":     numeric_features,
    "categorical_features": categorical_features,
    "best_model_name":      best_model_name,
    "metrics":              results[best_model_name],
}
meta_path = MODELS_DIR / "feature_meta.joblib"
joblib.dump(feature_meta, meta_path)
print(f"    Saved -> {meta_path}")

# ── 12. Sample Prediction ─────────────────────────────────────────────────────
print("\n[12] Sample prediction using saved pipeline...")
sample = pd.DataFrame([{
    "Year":          2015,
    "Present_Price": 6.0,
    "Kms_Driven":    30000,
    "Fuel_Type":     "Petrol",
    "Seller_Type":   "Dealer",
    "Transmission":  "Manual",
    "Owner":         0,
}])
sample_pred = loaded_pipe.predict(sample)[0]
print(f"    Input : Year=2015, Present_Price=6.0L, Kms=30000, Petrol, Dealer, Manual, 0 owners")
print(f"    Predicted Selling Price: Rs. {sample_pred:.2f} Lakhs")

# ── 13. Print Final Summary ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL MODEL COMPARISON")
print("=" * 60)
print(results_df.to_string())
print(f"\n  Best model  : {best_model_name}")
print(f"  R2          : {results[best_model_name]['R2']:.4f}")
print(f"  RMSE        : {results[best_model_name]['RMSE']:.4f} Lakhs")
print(f"  MAE         : {results[best_model_name]['MAE']:.4f} Lakhs")
print(f"  MSE         : {results[best_model_name]['MSE']:.4f}")
print("\n  All artifacts saved:")
print(f"    results/  : {len(list(RESULTS_DIR.iterdir()))} files")
print(f"    models/   : {len(list(MODELS_DIR.iterdir()))} files")
print("=" * 60)
print("\n  Analysis complete!")
