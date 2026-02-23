# model.py
import os
import json
import joblib
import numpy as np
import pandas as pd

from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class Config:
    data_path: str = "air_quality_colombo.csv"   # <-- change to your Kaggle CSV filename/path
    datetime_col: str = "Time"              # <-- change if your column name differs (e.g., "Datetime")
    target_col: str = "CO2"                     # <-- target variable (ppm)
    # Optional meteorological feature (only used if present)
    temp_col_candidates: Tuple[str, ...] = ("Temp", "Temperature", "TEMP", "AirTemperature")

    model_type: str = "gbr"  # "gbr" or "rf"
    test_ratio: float = 0.2
    random_state: int = 42

    # Handling abnormal CO2 readings (robustness against sensor anomalies)
    clip_outliers: bool = True
    clip_lower_q: float = 0.01
    clip_upper_q: float = 0.99

    artifacts_dir: str = "artifacts"


def ensure_artifacts_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_and_clean(cfg: Config) -> pd.DataFrame:
    df = pd.read_csv(cfg.data_path)

    # 1) Parse DateTime
    if cfg.datetime_col not in df.columns:
        raise ValueError(f"DateTime column '{cfg.datetime_col}' not found. Available: {list(df.columns)}")

    df[cfg.datetime_col] = pd.to_datetime(df[cfg.datetime_col], errors="coerce")
    df = df.dropna(subset=[cfg.datetime_col])

    # 2) Convert malfunction markers & non-numeric tokens to NaN, coerce numeric
    # We apply coercion column-wise for robustness.
    # Explicitly coerce the target; other columns can remain if not used.
    if cfg.target_col not in df.columns:
        raise ValueError(f"Target column '{cfg.target_col}' not found. Available: {list(df.columns)}")

    # Common fault markers -> NaN (extend this list as you discover dataset-specific codes)
    fault_markers = ["MF", "NaN", "nan", "NA", "N/A", "--", "-", "null", "NULL", " "]
    df[cfg.target_col] = df[cfg.target_col].replace(fault_markers, np.nan)
    df[cfg.target_col] = pd.to_numeric(df[cfg.target_col], errors="coerce")

    # 3) Sort by DateTime
    df = df.sort_values(cfg.datetime_col).reset_index(drop=True)

    # 4) Ensure continuous hourly timestamps by reindexing
    # Build complete hourly index
    full_idx = pd.date_range(
        start=df[cfg.datetime_col].min().floor("H"),
        end=df[cfg.datetime_col].max().ceil("H"),
        freq="H"
    )
    df = df.set_index(cfg.datetime_col).reindex(full_idx)
    df.index.name = cfg.datetime_col

    # 5) Forward-fill missing values (chronology-preserving)
    # Only forward-fill numeric columns we might use; start with target.
    df[cfg.target_col] = df[cfg.target_col].ffill()

    # Optional: if temperature exists, coerce and ffill it too
    temp_col = None
    for c in cfg.temp_col_candidates:
        if c in df.columns:
            temp_col = c
            break
    if temp_col is not None:
        df[temp_col] = df[temp_col].replace(fault_markers, np.nan)
        df[temp_col] = pd.to_numeric(df[temp_col], errors="coerce").ffill()

    # 6) Optional outlier clipping (limits the influence of sensor anomalies)
    if cfg.clip_outliers:
        lo = df[cfg.target_col].quantile(cfg.clip_lower_q)
        hi = df[cfg.target_col].quantile(cfg.clip_upper_q)
        df[cfg.target_col] = df[cfg.target_col].clip(lo, hi)

    # Drop rows where target is still missing (e.g., if series starts with NaNs)
    df = df.dropna(subset=[cfg.target_col])

    return df


def add_time_features(df: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, Optional[str]]:
    dt = df.index

    df_feat = df.copy()
    df_feat["Hour"] = dt.hour
    df_feat["Month"] = dt.month
    df_feat["DayOfWeek"] = dt.dayofweek
    df_feat["Weekend"] = (df_feat["DayOfWeek"] >= 5).astype(int)

    # Cyclic encoding for Hour (P=24) and Month (P=12)
    df_feat["Hour_sin"] = np.sin(2 * np.pi * df_feat["Hour"] / 24)
    df_feat["Hour_cos"] = np.cos(2 * np.pi * df_feat["Hour"] / 24)
    df_feat["Month_sin"] = np.sin(2 * np.pi * (df_feat["Month"] - 1) / 12)
    df_feat["Month_cos"] = np.cos(2 * np.pi * (df_feat["Month"] - 1) / 12)

    # Optional temperature col detection
    temp_col = None
    for c in cfg.temp_col_candidates:
        if c in df_feat.columns:
            temp_col = c
            break

    return df_feat, temp_col


def add_lags(df_feat: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df_lag = df_feat.copy()
    df_lag["Lag1"] = df_lag[cfg.target_col].shift(1)
    df_lag["Lag2"] = df_lag[cfg.target_col].shift(2)

    # Drop rows with NaNs introduced by lagging
    df_lag = df_lag.dropna(subset=["Lag1", "Lag2", cfg.target_col])
    return df_lag


def build_xy(df_lag: pd.DataFrame, cfg: Config, temp_col: Optional[str]) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    # Feature set: time features (cyclic) + calendar + lags (+ temperature if available)
    features = [
        "Hour_sin", "Hour_cos",
        "Month_sin", "Month_cos",
        "DayOfWeek", "Weekend",
        "Lag1", "Lag2",
    ]
    if temp_col is not None:
        features.append(temp_col)

    X = df_lag[features].copy()
    y = df_lag[cfg.target_col].copy()
    return X, y, features


def time_series_split(X: pd.DataFrame, y: pd.Series, test_ratio: float) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    n = len(X)
    test_size = int(np.ceil(n * test_ratio))
    train_size = n - test_size

    X_train = X.iloc[:train_size]
    X_test = X.iloc[train_size:]
    y_train = y.iloc[:train_size]
    y_test = y.iloc[train_size:]

    return X_train, X_test, y_train, y_test


def train_model(cfg: Config):
    df = load_and_clean(cfg)
    df_feat, temp_col = add_time_features(df, cfg)
    df_lag = add_lags(df_feat, cfg)
    X, y, feature_cols = build_xy(df_lag, cfg, temp_col)

    X_train, X_test, y_train, y_test = time_series_split(X, y, cfg.test_ratio)

    if cfg.model_type.lower() == "rf":
        model = RandomForestRegressor(
            n_estimators=400,
            random_state=cfg.random_state,
            n_jobs=-1
        )
    else:
        model = GradientBoostingRegressor(
            random_state=cfg.random_state,
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3
        )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    # Risk thresholds based on training distribution (Sri Lanka local baseline)
    # Low/Moderate/High can be defined via quantiles.
    q_low = float(y_train.quantile(0.50))   # median baseline
    q_high = float(y_train.quantile(0.85))  # upper quantile as "high risk" threshold

    metrics = {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2)}
    thresholds = {"low_max": q_low, "moderate_max": q_high}  # > moderate_max => High

    # Save artifacts
    ensure_artifacts_dir(cfg.artifacts_dir)
    joblib.dump(model, os.path.join(cfg.artifacts_dir, "co2_model.joblib"))
    with open(os.path.join(cfg.artifacts_dir, "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)
    with open(os.path.join(cfg.artifacts_dir, "metadata.json"), "w") as f:
        json.dump(
            {
                "datetime_col": cfg.datetime_col,
                "target_col": cfg.target_col,
                "model_type": cfg.model_type,
                "temp_col_used": temp_col,
                "metrics": metrics,
                "risk_thresholds": thresholds
            },
            f,
            indent=2
        )

    print("Training complete.")
    print("Metrics:", metrics)
    print("Risk thresholds:", thresholds)
    print("Artifacts saved to:", cfg.artifacts_dir)


if __name__ == "__main__":
    cfg = Config(
        data_path="air_quality_colombo.csv",  # <-- set your CSV path
        datetime_col="Time",              # <-- adjust if needed
        target_col="CO2",                     # <-- adjust if needed
        model_type="gbr",                     # "gbr" or "rf"
        test_ratio=0.2,
        clip_outliers=True
    )
    train_model(cfg)