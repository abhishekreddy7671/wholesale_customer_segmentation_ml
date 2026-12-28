"""Automated tests for explainability, benchmarking, ML Agent tools, and upgraded UI."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent_tools import (
    compute_what_if_flip,
    parse_customer_description,
    run_agent_workflow,
)
from src.explainability import (
    DISPLAY_LABELS,
    explain_prediction,
    get_display_label,
    predict_customer,
)
from src.model_benchmark import (
    compute_gmm_preview_for_customer,
    run_model_scaler_benchmark,
    summarize_best_benchmark,
)
from src.preprocessing import (
    FEATURES,
    MODELS_DIR,
    load_and_validate_data,
    load_artifacts,
    predict_segment,
)


@pytest.fixture(scope="module")
def bundle():
    df, _ = load_and_validate_data()
    model, scaler, profiles, feature_config = load_artifacts(MODELS_DIR)
    return df, model, scaler, profiles, feature_config


def test_display_label_maps_delicassen_to_delicatessen():
    assert "Delicassen" in FEATURES
    assert get_display_label("Delicassen") == "Delicatessen"
    assert DISPLAY_LABELS["Delicassen"] == "Delicatessen"


def test_predict_customer_and_exact_explainability_identity(bundle):
    _, model, scaler, profiles, feature_config = bundle
    sample = {
        "Fresh": 18000,
        "Milk": 1600,
        "Grocery": 2200,
        "Frozen": 4500,
        "Detergents_Paper": 250,
        "Delicassen": 900,
    }
    pred = predict_customer(sample, model=model, scaler=scaler, features=feature_config["features"])
    assert pred["cluster"] == predict_segment(sample, model=model, scaler=scaler, features=feature_config["features"])
    assert set(pred["distances"].keys()) == {0, 1}
    assert pred["assigned_distance"] <= pred["other_distance"]
    assert pred["distance_margin"] >= 0
    assert pred["boundary_label"] in {
        "Firmly inside segment",
        "Moderate segment fit",
        "Near segment boundary",
    }

    expl = explain_prediction(sample, model=model, scaler=scaler, features=feature_config["features"], profiles=profiles)
    pull_sum = float(expl["feature_table"]["pull_score"].sum())
    expected_diff = pred["other_distance"] ** 2 - pred["assigned_distance"] ** 2
    assert np.isclose(pull_sum, expected_diff, atol=1e-2)
    assert "Delicatessen" in expl["feature_table"]["label"].tolist()


def test_model_scaler_benchmark_and_gmm_preview(bundle):
    df, _, scaler, _, feature_config = bundle
    bench = run_model_scaler_benchmark(df, k_values=(2, 3), features=feature_config["features"])
    assert set(bench["Scaler"].unique()) == {"StandardScaler", "RobustScaler"}
    assert set(bench["Model"].unique()) == {"K-Means", "GMM (full)", "Agglomerative (Ward)"}
    assert bench["Silhouette"].notna().all()
    assert bench["Davies_Bouldin"].notna().all()
    assert bench.loc[bench["Model"] == "GMM (full)", "BIC"].notna().all()

    summary = summarize_best_benchmark(bench, target_k=2)
    assert summary["k"] == 2
    assert summary["best_silhouette"]["score"] > 0

    gmm_prev = compute_gmm_preview_for_customer(
        {"Fresh": 15000, "Milk": 2000, "Grocery": 2500, "Frozen": 4000, "Detergents_Paper": 300, "Delicassen": 900},
        training_df=df,
        scaler=scaler,
        n_components=2,
        features=feature_config["features"],
    )
    assert np.isclose(sum(gmm_prev["probabilities"].values()), 100.0, atol=0.5)


def test_nl_parser_explicit_and_relative_phrases(bundle):
    df, _, _, _, feature_config = bundle
    parsed = parse_customer_description(
        "A mid-sized cafe buying lots of milk and fresh produce, very little detergent",
        training_df=df,
        features=feature_config["features"],
    )
    assert parsed["detected_archetype"] == "Cafe / Bakery"
    est = parsed["estimates"]
    assert est["Milk"] > est["Detergents_Paper"]
    assert est["Fresh"] > est["Detergents_Paper"]
    json.dumps(parsed["tool_call"])  # Must be strictly JSON-serializable.

    parsed_explicit = parse_customer_description(
        "Fresh: 20k, Milk 12,000, Grocery 1500, Frozen 3000, detergent 200, delicatessen 800",
        training_df=df,
        features=feature_config["features"],
    )
    assert parsed_explicit["estimates"]["Fresh"] == 20000.0
    assert parsed_explicit["estimates"]["Milk"] == 12000.0
    assert parsed_explicit["estimates"]["Detergents_Paper"] == 200.0
    assert parsed_explicit["estimates"]["Delicassen"] == 800.0


def test_what_if_flip_actually_changes_segment(bundle):
    df, model, scaler, _, feature_config = bundle
    sample = {
        "Fresh": 18000,
        "Milk": 1600,
        "Grocery": 2200,
        "Frozen": 4500,
        "Detergents_Paper": 250,
        "Delicassen": 900,
    }
    orig_cluster = predict_segment(sample, model=model, scaler=scaler, features=feature_config["features"])
    what_if = compute_what_if_flip(sample, model=model, scaler=scaler, features=feature_config["features"], training_df=df)
    assert what_if["available"] is True
    assert what_if["current_cluster"] == orig_cluster
    assert what_if["combined_verified"] is True

    flipped_cluster = predict_segment(
        what_if["combined_target_values"],
        model=model,
        scaler=scaler,
        features=feature_config["features"],
    )
    assert flipped_cluster == what_if["target_cluster"]
    assert flipped_cluster != orig_cluster

    for opt in what_if["single_feature_options"]:
        cand = dict(sample)
        cand[opt["feature"]] = opt["target"]
        assert predict_segment(cand, model=model, scaler=scaler, features=feature_config["features"]) == what_if["target_cluster"]


def test_agent_workflow_end_to_end(bundle):
    df, model, scaler, profiles, feature_config = bundle
    res = run_agent_workflow(
        "A mid-sized cafe buying lots of milk and fresh produce, very little detergent",
        model=model,
        scaler=scaler,
        profiles=profiles,
        training_df=df,
        features=feature_config["features"],
    )
    assert 2 <= len(res["recommendations"]) <= 3
    assert len(res["tool_trace"]) == 3
    json.dumps(res["tool_trace"])  # Tool-calling trace must be JSON-serializable.


def test_upgraded_streamlit_pages_render_without_errors():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90).run()
    assert not at.exception

    # Customer Segmentation: check Delicatessen label, 2x2 presets, and explainability flow.
    at.radio[0].set_value("Customer Segmentation").run()
    assert not at.exception
    assert any("Delicatessen" in ni.label for ni in at.number_input)
    assert all(b.label in {"Fresh & Frozen", "Grocery & Retail", "High-Volume", "Compact", "Predict Segment", "Reset Inputs"} for b in at.button)

    predict_btn = [b for b in at.button if b.label == "Predict Segment"][0]
    predict_btn.click().run()
    assert not at.exception
    assert any("Predicted Segment" in s.value for s in at.success)

    # ML Agent page: run end-to-end tool workflow.
    at.radio[0].set_value("ML Agent").run()
    assert not at.exception
    run_agent_btn = [b for b in at.button if b.label == "Run ML Agent"][0]
    run_agent_btn.click().run()
    assert not at.exception
    assert any("Agent Assignment" in s.value for s in at.success)

    # Model Performance page: interactive GMM & RobustScaler benchmark renders cleanly.
    at.radio[0].set_value("Model Performance").run()
    assert not at.exception
