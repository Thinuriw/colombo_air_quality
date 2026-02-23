# xai.py

import json
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------
# Load model and metadata
# ----------------------------
model = joblib.load("artifacts/co2_model.joblib")

with open("artifacts/feature_columns.json", "r") as f:
    feature_cols = json.load(f)

with open("artifacts/metadata.json", "r") as f:
    metadata = json.load(f)

datetime_col = metadata["datetime_col"]
target_col = metadata["target_col"]

# ----------------------------
# Reload dataset
# ----------------------------
df = pd.read_csv("air_quality_colombo.csv")

# Parse datetime safely
df[datetime_col] = pd.to_datetime(df[datetime_col], errors="coerce")
df = df.dropna(subset=[datetime_col])

# Coerce target to numeric (fault tokens become NaN)
df[target_col] = pd.to_numeric(df[target_col], errors="coerce")

# Sort
df = df.sort_values(datetime_col)

# ----------------------------
# ✅ FIX: Handle duplicate timestamps BEFORE setting index/reindexing
# ----------------------------
# If multiple rows share the same hourly timestamp, aggregate them
# Median is robust for sensor anomalies (Sri Lanka sensor faults/spikes).
df = df.groupby(datetime_col, as_index=False)[target_col].median()

# Set as index
df = df.set_index(datetime_col).sort_index()

# ----------------------------
# Reindex to continuous hourly timestamps
# ----------------------------
full_range = pd.date_range(
    start=df.index.min().floor("h"),
    end=df.index.max().ceil("h"),
    freq="h"
)

df = df.reindex(full_range)

# Forward-fill missing values (chronology-preserving)
df[target_col] = df[target_col].ffill()

# Drop initial missing if any
df = df.dropna(subset=[target_col])

# ----------------------------
# Feature Engineering
# ----------------------------
df["Hour"] = df.index.hour
df["Month"] = df.index.month
df["DayOfWeek"] = df.index.dayofweek
df["Weekend"] = (df["DayOfWeek"] >= 5).astype(int)

df["Hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
df["Hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)
df["Month_sin"] = np.sin(2 * np.pi * (df["Month"] - 1) / 12)
df["Month_cos"] = np.cos(2 * np.pi * (df["Month"] - 1) / 12)

# Lag features
df["Lag1"] = df[target_col].shift(1)
df["Lag2"] = df[target_col].shift(2)

df = df.dropna(subset=["Lag1", "Lag2"])

X = df[feature_cols]

# ----------------------------
# SHAP Explanation
# ----------------------------
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

shap.summary_plot(shap_values, X, show=False)
plt.tight_layout()
plt.savefig("artifacts/shap_summary.png", dpi=300)
plt.close()

print("✅ SHAP summary plot saved to artifacts/shap_summary.png")