"""Explainability, distance diagnostics, and counterfactual helpers for segmentation.

Strictly leak-free: every helper reuses the already-fitted scaler and K-Means model
without ever refitting on user inputs.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.preprocessing import FEATURES, transform_features, validate_customer_input

# User-facing display labels (keeps internal model feature name "Delicassen" unchanged).
DISPLAY_LABELS: dict[str, str] = {
    "Fresh": "Fresh",
    "Milk": "Milk",
    "Grocery": "Grocery",
    "Frozen": "Frozen",
    "Detergents_Paper": "Detergents & Paper",
    "Delicassen": "Delicatessen",
}


def get_display_label(feature: str) -> str:
    """Return the user-friendly label for an internal feature name."""
    return DISPLAY_LABELS.get(feature, feature)


def _compute_distance_affinity(distances: dict[int, float]) -> dict[int, float]:
    """Convert Euclidean centroid distances into distance-based affinity percentages.

    Uses a softmax over negative squared distances strictly as an intuitive
    proximity indicator — NOT a calibrated class probability.
    """
    cids = sorted(distances.keys())
    sq_dists = np.array([distances[cid] ** 2 for cid in cids], dtype=float)
    # Softmax over negative distance (scaled smoothly so moderate margins stay readable).
    logits = -np.sqrt(sq_dists)
    logits -= np.max(logits)
    exp_vals = np.exp(logits)
    probs = exp_vals / np.sum(exp_vals)
    return {cid: round(float(p * 100.0), 1) for cid, p in zip(cids, probs)}


def classify_boundary_fit(assigned_dist: float, nearest_other_dist: float) -> tuple[str, str]:
    """Classify whether a customer sits firmly inside a cluster or near a boundary."""
    if nearest_other_dist <= 0:
        return "Near segment boundary", "Distances to both centroids are effectively equal."
    ratio = assigned_dist / nearest_other_dist
    if ratio <= 0.65:
        return (
            "Firmly inside segment",
            "Customer is substantially closer to the assigned centroid than to the alternative segment.",
        )
    if ratio <= 0.85:
        return (
            "Moderate segment fit",
            "Customer leans clearly toward the assigned segment, with some overlap with the other segment.",
        )
    return (
        "Near segment boundary",
        "Customer sits close to the midpoint between segments; small spending shifts could change the assignment.",
    )


def predict_customer(
    values: Mapping[str, Any] | pd.Series,
    model: Any,
    scaler: Any,
    features: list[str] | tuple[str, ...] = FEATURES,
) -> dict[str, Any]:
    """Predict segment and compute leak-free centroid distances & boundary diagnostics.

    Supports centroid-based models (e.g., KMeans) and soft-probability models (e.g., GMM).
    """
    feature_list = list(features)
    row = validate_customer_input(values, features=feature_list)
    x_scaled_2d = transform_features(row, scaler=scaler, features=feature_list)
    x_scaled = x_scaled_2d[0]

    cluster_id = int(model.predict(x_scaled_2d)[0])

    # Centroid distances in log1p + StandardScaler space.
    if hasattr(model, "cluster_centers_"):
        centers = np.asarray(model.cluster_centers_, dtype=float)
    elif hasattr(model, "means_"):
        centers = np.asarray(model.means_, dtype=float)
    else:
        raise ValueError("Model must expose `cluster_centers_` or `means_` for explainability.")

    distances: dict[int, float] = {
        int(cid): float(np.linalg.norm(x_scaled - centers[cid]))
        for cid in range(len(centers))
    }

    assigned_dist = distances[cluster_id]
    other_cids = [cid for cid in distances if cid != cluster_id]
    if other_cids:
        nearest_other_id = min(other_cids, key=lambda cid: distances[cid])
        nearest_other_dist = distances[nearest_other_id]
        distance_margin = float(nearest_other_dist - assigned_dist)
        distance_ratio = float(assigned_dist / nearest_other_dist) if nearest_other_dist > 0 else 1.0
        boundary_label, boundary_note = classify_boundary_fit(assigned_dist, nearest_other_dist)
    else:
        nearest_other_id = cluster_id
        nearest_other_dist = assigned_dist
        distance_margin = 0.0
        distance_ratio = 1.0
        boundary_label, boundary_note = "Single cluster", "Only one cluster exists."

    # Optional soft probabilities (only true probabilities when model supports predict_proba, e.g., GMM).
    has_native_proba = hasattr(model, "predict_proba")
    if has_native_proba:
        raw_probs = model.predict_proba(x_scaled_2d)[0]
        affinity_pct = {int(cid): round(float(p * 100.0), 1) for cid, p in enumerate(raw_probs)}
        affinity_type = "model_probability"
    else:
        affinity_pct = _compute_distance_affinity(distances)
        affinity_type = "distance_affinity"

    return {
        "cluster": cluster_id,
        "nearest_other_cluster": int(nearest_other_id),
        "raw_values": {f: float(row.iloc[0][f]) for f in feature_list},
        "x_log1p": np.log1p(row[feature_list].to_numpy(dtype=float)[0]),
        "x_scaled": x_scaled,
        "centers": centers,
        "distances": distances,
        "assigned_distance": round(assigned_dist, 4),
        "other_distance": round(nearest_other_dist, 4),
        "distance_margin": round(distance_margin, 4),
        "distance_ratio": round(distance_ratio, 4),
        "boundary_label": boundary_label,
        "boundary_note": boundary_note,
        "affinity_pct": affinity_pct,
        "affinity_type": affinity_type,
        "is_calibrated_probability": bool(has_native_proba),
    }


def explain_prediction(
    values: Mapping[str, Any] | pd.Series,
    model: Any,
    scaler: Any,
    features: list[str] | tuple[str, ...] = FEATURES,
    profiles: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build exact feature-level explainability in log1p + scaled space.

    For K-Means (comparing assigned centroid c_a vs nearest other centroid c_b),
    each feature's squared-distance pull is:
        contribution_i = (x_i - c_b,i)^2 - (x_i - c_a,i)^2
    Positive values pull the customer toward the assigned cluster; negative values
    pull the customer toward the alternative cluster. Their sum equals
    d(x, c_b)^2 - d(x, c_a)^2 exactly.
    """
    feature_list = list(features)
    pred = predict_customer(values, model=model, scaler=scaler, features=feature_list)
    x_scaled = pred["x_scaled"]
    centers = pred["centers"]
    cid = pred["cluster"]
    other_cid = pred["nearest_other_cluster"]

    c_assigned = centers[cid]
    c_other = centers[other_cid]
    # Global average in StandardScaler(log1p(X)) space is 0.0 per feature.
    global_scaled = np.zeros(len(feature_list), dtype=float)

    # Exact signed squared-distance contribution toward assigned cluster.
    sq_dist_pull = (x_scaled - c_other) ** 2 - (x_scaled - c_assigned) ** 2
    total_abs = float(np.sum(np.abs(sq_dist_pull))) or 1.0

    rows = []
    for idx, feat in enumerate(feature_list):
        display_name = get_display_label(feat)
        seg_avg = None
        if profiles and str(cid) in profiles:
            seg_avg = float(profiles[str(cid)]["mean_spending"].get(feat, 0.0))
        pull = float(sq_dist_pull[idx])
        rows.append(
            {
                "feature": feat,
                "label": display_name,
                "raw_spend": pred["raw_values"][feat],
                "segment_avg_spend": seg_avg,
                "customer_scaled": round(float(x_scaled[idx]), 4),
                "global_avg_scaled": round(float(global_scaled[idx]), 4),
                "assigned_centroid_scaled": round(float(c_assigned[idx]), 4),
                "other_centroid_scaled": round(float(c_other[idx]), 4),
                "pull_score": round(pull, 4),
                "pull_direction": f"Cluster {cid}" if pull >= 0 else f"Cluster {other_cid}",
                "relative_impact_pct": round(100.0 * abs(pull) / total_abs, 1),
            }
        )

    feature_table = pd.DataFrame(rows)
    drivers_toward = (
        feature_table[feature_table["pull_score"] > 0]
        .sort_values("pull_score", ascending=False)
        .to_dict(orient="records")
    )
    drivers_against = (
        feature_table[feature_table["pull_score"] < 0]
        .sort_values("pull_score", ascending=True)
        .to_dict(orient="records")
    )

    return {
        **pred,
        "feature_table": feature_table,
        "drivers_toward": drivers_toward,
        "drivers_against": drivers_against,
    }
