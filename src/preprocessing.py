"""Shared data validation, preprocessing, artifact loading, and prediction helpers.

Both training (src/train.py) and inference (app.py, tests) import from this
module so feature order, transformations, and scaler usage stay identical.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT / "data" / "raw" / "wholesale_customers.csv"
PROCESSED_DATA_PATH = ROOT / "data" / "processed" / "segmented_customers.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

FEATURES: list[str] = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
]
METADATA_COLUMNS: list[str] = ["Channel", "Region"]
REQUIRED_COLUMNS: list[str] = METADATA_COLUMNS + FEATURES

EXPECTED_ROWS = 440
CHANNEL_LABELS: dict[int, str] = {1: "Horeca", 2: "Retail"}
REGION_LABELS: dict[int, str] = {1: "Lisbon", 2: "Oporto", 3: "Other"}

TRANSFORM_METHOD = "log1p_then_StandardScaler"
SEED = 42
N_INIT = 20


def load_raw_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw wholesale customers CSV without modifying it."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {csv_path}. "
            "Place wholesale_customers.csv inside data/raw/."
        )
    return pd.read_csv(csv_path)


def validate_dataset(
    df: pd.DataFrame,
    expected_rows: int = EXPECTED_ROWS,
    check_row_count: bool = True,
) -> dict[str, Any]:
    """Validate dataset schema, types, values, and codes before training.

    Raises ValueError with an explicit message if any required check fails.
    Valid high-spending outliers and duplicate rows are reported, not deleted.
    """
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    # Check column spelling and leading/trailing whitespace explicitly.
    whitespace_cols = [c for c in df.columns if isinstance(c, str) and c != c.strip()]
    if whitespace_cols:
        raise ValueError(
            f"Columns contain unexpected leading/trailing whitespace: {whitespace_cols}. "
            f"Expected exact column names: {REQUIRED_COLUMNS}."
        )

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. "
            f"Found columns: {list(df.columns)}. "
            f"Expected exact column names: {REQUIRED_COLUMNS}."
        )

    if check_row_count and len(df) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} records, but found {len(df)} records."
        )

    # Check spending columns: numeric, no missing, no infinite, no negative.
    for col in FEATURES:
        series = df[col]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            raise ValueError(
                f"Spending column '{col}' must be numeric, found dtype {series.dtype}."
            )
        if series.isna().any():
            n_missing = int(series.isna().sum())
            raise ValueError(
                f"Spending column '{col}' contains {n_missing} missing value(s)."
            )
        vals = series.to_numpy(dtype=float)
        if not np.isfinite(vals).all():
            n_inf = int((~np.isfinite(vals)).sum())
            raise ValueError(
                f"Spending column '{col}' contains {n_inf} infinite or invalid value(s)."
            )
        if (vals < 0).any():
            n_neg = int((vals < 0).sum())
            raise ValueError(
                f"Spending column '{col}' contains {n_neg} negative value(s)."
            )

    # Check Channel and Region codes.
    code_rules = {
        "Channel": set(CHANNEL_LABELS.keys()),
        "Region": set(REGION_LABELS.keys()),
    }
    for col, valid_codes in code_rules.items():
        series = df[col]
        if series.isna().any():
            raise ValueError(f"Column '{col}' contains missing value(s).")
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            raise ValueError(
                f"Column '{col}' must contain integer codes {sorted(valid_codes)}, "
                f"found dtype {series.dtype}."
            )
        vals = series.to_numpy(dtype=float)
        if not np.isfinite(vals).all() or not np.all(vals == np.floor(vals)):
            raise ValueError(
                f"Column '{col}' must contain integer codes {sorted(valid_codes)}."
            )
        invalid = sorted(set(int(v) for v in vals) - valid_codes)
        if invalid:
            raise ValueError(
                f"Column '{col}' contains invalid code(s): {invalid}. "
                f"Valid codes are {sorted(valid_codes)}."
            )

    # Report duplicates and IQR outliers without silently dropping any rows.
    duplicate_rows = int(df.duplicated().sum())
    spending = df[FEATURES].astype(float)
    q1 = spending.quantile(0.25)
    q3 = spending.quantile(0.75)
    iqr = q3 - q1
    outlier_mask = (spending < (q1 - 1.5 * iqr)) | (spending > (q3 + 1.5 * iqr))

    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_values": int(df[REQUIRED_COLUMNS].isna().sum().sum()),
        "infinite_values": 0,
        "negative_values": 0,
        "duplicate_rows": duplicate_rows,
        "outlier_counts_iqr": {col: int(outlier_mask[col].sum()) for col in FEATURES},
        "rows_with_any_outlier": int(outlier_mask.any(axis=1).sum()),
        "channel_counts": {
            CHANNEL_LABELS[k]: int((df["Channel"] == k).sum())
            for k in sorted(CHANNEL_LABELS)
        },
        "region_counts": {
            REGION_LABELS[k]: int((df["Region"] == k).sum())
            for k in sorted(REGION_LABELS)
        },
    }


def load_and_validate_data(
    path: Path | str = RAW_DATA_PATH,
    check_row_count: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convenience wrapper to load and validate the raw dataset."""
    df = load_raw_data(path)
    report = validate_dataset(df, check_row_count=check_row_count)
    return df, report


def _extract_ordered_spending(
    df: pd.DataFrame,
    features: list[str] | tuple[str, ...] = FEATURES,
) -> pd.DataFrame:
    """Validate and return spending columns in the exact configured order."""
    feature_list = list(features)
    missing = [f for f in feature_list if f not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required spending feature(s): {missing}. "
            f"Expected order: {feature_list}."
        )

    ordered = df[feature_list].copy()
    for col in feature_list:
        series = ordered[col]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            raise ValueError(f"Feature '{col}' must be numeric, found dtype {series.dtype}.")
    ordered = ordered.astype(float)
    arr = ordered.to_numpy()
    if np.isnan(arr).any():
        raise ValueError("Spending values must not contain missing (NaN) values.")
    if not np.isfinite(arr).all():
        raise ValueError("Spending values must be finite (no inf or -inf).")
    if (arr < 0).any():
        raise ValueError("Spending values must be non-negative (>= 0).")
    return ordered


def fit_transform_features(
    df: pd.DataFrame,
    features: list[str] | tuple[str, ...] = FEATURES,
) -> tuple[np.ndarray, StandardScaler]:
    """Fit StandardScaler on log1p-transformed spending features and transform."""
    ordered = _extract_ordered_spending(df, features)
    logged = np.log1p(ordered)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(logged)
    return X_scaled, scaler


def transform_features(
    df: pd.DataFrame,
    scaler: StandardScaler,
    features: list[str] | tuple[str, ...] = FEATURES,
) -> np.ndarray:
    """Apply the exact saved preprocessing pipeline: order -> log1p -> scaler."""
    ordered = _extract_ordered_spending(df, features)
    logged = np.log1p(ordered)
    return scaler.transform(logged)


def validate_customer_input(
    values: Mapping[str, Any] | pd.Series,
    features: list[str] | tuple[str, ...] = FEATURES,
) -> pd.DataFrame:
    """Validate a single customer's spending dictionary and return a 1-row DataFrame."""
    if not isinstance(values, (Mapping, pd.Series)):
        raise ValueError("Customer input must be a mapping or pandas Series.")

    feature_list = list(features)
    missing = [f for f in feature_list if f not in values]
    if missing:
        raise ValueError(f"Missing required spending feature(s): {missing}.")

    row: dict[str, float] = {}
    for feat in feature_list:
        raw_val = values[feat]
        if isinstance(raw_val, (bool, np.bool_)):
            raise ValueError(f"Feature '{feat}' must be a numeric spending value, not a boolean.")
        try:
            num = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{feat}' must be a valid number, got {raw_val!r}.") from exc
        if np.isnan(num):
            raise ValueError(f"Feature '{feat}' cannot be NaN.")
        if not np.isfinite(num):
            raise ValueError(f"Feature '{feat}' must be finite, got {raw_val!r}.")
        if num < 0:
            raise ValueError(f"Feature '{feat}' cannot be negative, got {num}.")
        row[feat] = num

    return pd.DataFrame([row], columns=feature_list)


def predict_segment(
    values: Mapping[str, Any] | pd.Series,
    model: Any,
    scaler: StandardScaler,
    features: list[str] | tuple[str, ...] = FEATURES,
) -> int:
    """Predict the cluster ID for one customer using the saved scaler and model."""
    row = validate_customer_input(values, features=features)
    X_customer = transform_features(row, scaler=scaler, features=features)
    return int(model.predict(X_customer)[0])


def load_feature_config(path: Path | str = MODELS_DIR / "feature_config.json") -> dict[str, Any]:
    """Load the saved feature configuration JSON."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Feature config not found at {config_path}. Run `python src/train.py` first."
        )
    return json.loads(config_path.read_text(encoding="utf-8"))


def check_artifact_compatibility(feature_config: dict[str, Any]) -> tuple[bool, str | None]:
    """Warn if saved model artifacts were built with a different scikit-learn version."""
    saved_sklearn = feature_config.get("library_versions", {}).get("scikit-learn")
    current_sklearn = sklearn.__version__
    if saved_sklearn and saved_sklearn != current_sklearn:
        msg = (
            f"Artifacts were trained with scikit-learn {saved_sklearn}, "
            f"but the current environment has {current_sklearn}. "
            "Retrain with `python src/train.py` for guaranteed compatibility."
        )
        return False, msg
    return True, None


def load_artifacts(
    models_dir: Path | str = MODELS_DIR,
) -> tuple[Any, StandardScaler, dict[str, Any], dict[str, Any]]:
    """Load model, scaler, cluster profiles, and feature config from disk."""
    base = Path(models_dir)
    required = {
        "kmeans_model.pkl": base / "kmeans_model.pkl",
        "scaler.pkl": base / "scaler.pkl",
        "cluster_profiles.json": base / "cluster_profiles.json",
        "feature_config.json": base / "feature_config.json",
    }
    missing = [name for name, p in required.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifact(s): {missing}. Run `python src/train.py` first."
        )

    model = joblib.load(required["kmeans_model.pkl"])
    scaler = joblib.load(required["scaler.pkl"])
    profiles = json.loads(required["cluster_profiles.json"].read_text(encoding="utf-8"))
    feature_config = json.loads(required["feature_config.json"].read_text(encoding="utf-8"))
    return model, scaler, profiles, feature_config
