"""Automated tests for data validation, preprocessing, model artifacts, and Streamlit app."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    EXPECTED_ROWS,
    FEATURES,
    MODELS_DIR,
    PROCESSED_DATA_PATH,
    REQUIRED_COLUMNS,
    check_artifact_compatibility,
    fit_transform_features,
    load_and_validate_data,
    load_artifacts,
    predict_segment,
    transform_features,
    validate_dataset,
)
from src.train import describe_cluster


@pytest.fixture(scope="module")
def raw_data():
    df, report = load_and_validate_data()
    return df, report


@pytest.fixture(scope="module")
def artifacts():
    return load_artifacts(MODELS_DIR)


# ---------------------------------------------------------------------------
# Dataset & validation tests
# ---------------------------------------------------------------------------
def test_dataset_loads_with_expected_rows_and_columns(raw_data):
    df, report = raw_data
    assert len(df) == EXPECTED_ROWS
    assert report["rows"] == EXPECTED_ROWS
    for col in REQUIRED_COLUMNS:
        assert col in df.columns
    assert report["missing_values"] == 0
    assert report["infinite_values"] == 0
    assert report["negative_values"] == 0


def test_feature_ordering_is_fixed(artifacts):
    _, _, _, feature_config = artifacts
    expected_order = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
    assert FEATURES == expected_order
    assert feature_config["features"] == expected_order


def test_validation_rejects_bad_columns_and_values(raw_data):
    df, _ = raw_data

    # Whitespace in column name
    bad_ws = df.rename(columns={"Fresh": "Fresh "})
    with pytest.raises(ValueError, match="whitespace"):
        validate_dataset(bad_ws)

    # Missing required column
    bad_missing = df.drop(columns=["Milk"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataset(bad_missing)

    # Negative spending
    bad_neg = df.copy()
    bad_neg.loc[0, "Grocery"] = -10
    with pytest.raises(ValueError, match="negative"):
        validate_dataset(bad_neg)

    # Missing value
    bad_nan = df.copy()
    bad_nan["Fresh"] = bad_nan["Fresh"].astype(float)
    bad_nan.loc[0, "Fresh"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        validate_dataset(bad_nan)

    # Infinite value
    bad_inf = df.copy()
    bad_inf["Frozen"] = bad_inf["Frozen"].astype(float)
    bad_inf.loc[0, "Frozen"] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        validate_dataset(bad_inf)

    # Invalid Channel code
    bad_ch = df.copy()
    bad_ch.loc[0, "Channel"] = 99
    with pytest.raises(ValueError, match="Channel"):
        validate_dataset(bad_ch)

    # Invalid Region code
    bad_reg = df.copy()
    bad_reg.loc[0, "Region"] = 5
    with pytest.raises(ValueError, match="Region"):
        validate_dataset(bad_reg)


# ---------------------------------------------------------------------------
# Artifact loading, consistency & profile tests
# ---------------------------------------------------------------------------
def test_model_scaler_and_profiles_load(artifacts):
    model, scaler, profiles, feature_config = artifacts
    assert model is not None
    assert scaler is not None
    assert len(profiles) == feature_config["selected_k"]
    assert feature_config["transform"] == "log1p_then_StandardScaler"
    is_compat, msg = check_artifact_compatibility(feature_config)
    assert is_compat, f"Artifact compatibility mismatch: {msg}"


def test_cluster_profiles_are_complete_and_uniquely_named(artifacts):
    _, _, profiles, feature_config = artifacts
    expected_keys = {str(i) for i in range(feature_config["selected_k"])}
    assert set(profiles.keys()) == expected_keys

    names = []
    for cid, info in profiles.items():
        for field in ["name", "characteristics", "strategy", "offers", "count", "percentage", "mean_spending", "channels", "regions"]:
            assert field in info, f"Cluster {cid} missing profile field '{field}'"
        assert info["count"] > 0
        assert len(info["offers"]) >= 1
        assert list(info["mean_spending"].keys()) == FEATURES
        names.append(info["name"])

    assert len(names) == len(set(names)), f"Duplicate cluster names found: {names}"


def test_describe_cluster_distinguishes_multiple_segments():
    overall = pd.Series(
        {"Fresh": 12000, "Milk": 5800, "Grocery": 8000, "Frozen": 3000, "Detergents_Paper": 2900, "Delicassen": 1500}
    )
    cluster_means = [
        pd.Series({"Fresh": 20000, "Milk": 2000, "Grocery": 2500, "Frozen": 5000, "Detergents_Paper": 400, "Delicassen": 1000}),
        pd.Series({"Fresh": 5000, "Milk": 11000, "Grocery": 16000, "Frozen": 1200, "Detergents_Paper": 7000, "Delicassen": 2000}),
        pd.Series({"Fresh": 32000, "Milk": 18000, "Grocery": 25000, "Frozen": 11000, "Detergents_Paper": 9000, "Delicassen": 6000}),
        pd.Series({"Fresh": 2500, "Milk": 1200, "Grocery": 1800, "Frozen": 700, "Detergents_Paper": 300, "Delicassen": 300}),
    ]
    used = set()
    names = [describe_cluster(m, overall, used_names=used)["name"] for m in cluster_means]
    assert len(names) == len(set(names)), f"Expected unique names for K=4, got {names}"


def test_training_and_prediction_preprocessing_consistency(raw_data, artifacts):
    df, _ = raw_data
    model, scaler, _, feature_config = artifacts
    features = feature_config["features"]

    # Re-running transform_features with saved scaler must match model.predict on log1p+scaled data.
    X_saved = transform_features(df, scaler=scaler, features=features)
    X_fresh, fresh_scaler = fit_transform_features(df, features=features)
    assert np.allclose(scaler.mean_, fresh_scaler.mean_)
    assert np.allclose(scaler.scale_, fresh_scaler.scale_)
    assert np.allclose(X_saved, X_fresh)

    # Single-customer dict with shuffled key order must match batch transform prediction.
    sample_row = df.iloc[10]
    shuffled_dict = {f: float(sample_row[f]) for f in reversed(features)}
    pred_single = predict_segment(shuffled_dict, model=model, scaler=scaler, features=features)
    pred_batch = int(model.predict(X_saved[10:11])[0])
    assert pred_single == pred_batch


def test_saved_labels_match_model_predictions(raw_data, artifacts):
    df, _ = raw_data
    model, scaler, _, feature_config = artifacts
    saved_df = pd.read_csv(PROCESSED_DATA_PATH)
    X = transform_features(df, scaler=scaler, features=feature_config["features"])
    preds = model.predict(X)
    assert len(saved_df) == len(df)
    assert (saved_df["Cluster"].to_numpy() == preds).all()


# ---------------------------------------------------------------------------
# Single-customer prediction input validation tests
# ---------------------------------------------------------------------------
def test_valid_customer_prediction(artifacts):
    model, scaler, profiles, feature_config = artifacts
    features = feature_config["features"]
    sample_a = {"Fresh": 18000, "Milk": 1500, "Grocery": 2000, "Frozen": 4500, "Detergents_Paper": 200, "Delicassen": 900}
    sample_b = {"Fresh": 4000, "Milk": 12000, "Grocery": 18000, "Frozen": 1000, "Detergents_Paper": 8000, "Delicassen": 1500}

    pred_a = predict_segment(sample_a, model, scaler, features=features)
    pred_b = predict_segment(sample_b, model, scaler, features=features)
    assert isinstance(pred_a, int) and str(pred_a) in profiles
    assert isinstance(pred_b, int) and str(pred_b) in profiles
    # Very different spending profiles should be separable.
    assert pred_a != pred_b


def test_rejects_negative_input(artifacts):
    model, scaler, _, _ = artifacts
    bad = dict.fromkeys(FEATURES, 1000.0)
    bad["Fresh"] = -1.0
    with pytest.raises(ValueError, match="negative"):
        predict_segment(bad, model, scaler)


def test_rejects_nan_input(artifacts):
    model, scaler, _, _ = artifacts
    bad = dict.fromkeys(FEATURES, 1000.0)
    bad["Milk"] = math.nan
    with pytest.raises(ValueError, match="NaN"):
        predict_segment(bad, model, scaler)


def test_rejects_infinite_input(artifacts):
    model, scaler, _, _ = artifacts
    for inf_val in [math.inf, -math.inf]:
        bad = dict.fromkeys(FEATURES, 1000.0)
        bad["Grocery"] = inf_val
        with pytest.raises(ValueError, match="finite"):
            predict_segment(bad, model, scaler)


def test_rejects_missing_feature(artifacts):
    model, scaler, _, _ = artifacts
    incomplete = {f: 1000.0 for f in FEATURES[:-1]}
    with pytest.raises(ValueError, match="Missing required"):
        predict_segment(incomplete, model, scaler)


def test_rejects_non_numeric_and_boolean_input(artifacts):
    model, scaler, _, _ = artifacts
    bad_str = dict.fromkeys(FEATURES, 1000.0)
    bad_str["Frozen"] = "abc"
    with pytest.raises(ValueError, match="valid number"):
        predict_segment(bad_str, model, scaler)

    bad_bool = dict.fromkeys(FEATURES, 1000.0)
    bad_bool["Frozen"] = True
    with pytest.raises(ValueError, match="boolean"):
        predict_segment(bad_bool, model, scaler)


# ---------------------------------------------------------------------------
# Streamlit app tests (startup, prediction button, reset button)
# ---------------------------------------------------------------------------
def _navigate_to(app, section_name: str):
    app.radio[0].set_value(section_name).run()
    return app


def test_streamlit_app_startup():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert len(at.title) >= 1


def test_streamlit_prediction_and_reset_buttons(raw_data):
    from streamlit.testing.v1 import AppTest

    df, _ = raw_data
    expected_fresh_median = float(round(df["Fresh"].median(), 0))

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception

    _navigate_to(at, "Customer Segmentation")
    assert not at.exception

    # Modify Fresh spending input to a very high value.
    fresh_input = [ni for ni in at.number_input if "Fresh" in ni.label][0]
    fresh_input.set_value(50000.0).run()

    # Click Predict Segment button.
    predict_btn = [b for b in at.button if b.label == "Predict Segment"][0]
    predict_btn.click().run()
    assert not at.exception
    assert len(at.success) >= 1
    assert "Predicted Segment" in at.success[0].value

    # Click Reset Inputs button and verify Fresh returns to dataset median and old result clears.
    reset_btn = [b for b in at.button if b.label == "Reset Inputs"][0]
    reset_btn.click().run()
    assert not at.exception
    fresh_after = [ni for ni in at.number_input if "Fresh" in ni.label][0]
    assert fresh_after.value == expected_fresh_median
    assert len(at.success) == 0


def test_streamlit_other_pages_render_without_errors():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
    for section in ["Segment Insights", "Model Performance", "Dataset Explorer"]:
        _navigate_to(at, section)
        assert not at.exception, f"Error rendering section '{section}': {at.exception}"
