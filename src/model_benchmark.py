"""Benchmarking module comparing clustering models and scalers.

Runs read-only evaluation on the raw dataset for the Model Performance page.
Never overwrites or refits the deployed inference model/scaler artifacts.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.preprocessing import FEATURES, N_INIT, SEED, _extract_ordered_spending


def scale_log_features(
    df: pd.DataFrame,
    scaler_name: str = "StandardScaler",
    features: list[str] | tuple[str, ...] = FEATURES,
) -> tuple[np.ndarray, Any]:
    """Apply log1p followed by the requested scaler for benchmark comparison."""
    ordered = _extract_ordered_spending(df, features)
    logged = np.log1p(ordered)
    if scaler_name == "StandardScaler":
        scaler = StandardScaler()
    elif scaler_name == "RobustScaler":
        scaler = RobustScaler()
    else:
        raise ValueError(f"Unsupported scaler: {scaler_name!r}. Use 'StandardScaler' or 'RobustScaler'.")
    return scaler.fit_transform(logged), scaler


def run_model_scaler_benchmark(
    df: pd.DataFrame,
    k_values: list[int] | tuple[int, ...] = (2, 3, 4),
    scalers: tuple[str, ...] = ("StandardScaler", "RobustScaler"),
    features: list[str] | tuple[str, ...] = FEATURES,
    random_state: int = SEED,
    n_init: int = N_INIT,
) -> pd.DataFrame:
    """Benchmark K-Means, GMM, and Agglomerative (Ward) across scalers and K values.

    Returns a tidy DataFrame with Silhouette (higher better), Davies-Bouldin (lower better),
    cluster size balance, native soft probability support, and GMM BIC where applicable.
    """
    rows: list[dict[str, Any]] = []

    for scaler_name in scalers:
        X, _ = scale_log_features(df, scaler_name=scaler_name, features=features)

        for k in k_values:
            # 1. K-Means
            km = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)
            km_labels = km.fit_predict(X)
            km_sizes = pd.Series(km_labels).value_counts()
            rows.append(
                {
                    "Scaler": scaler_name,
                    "Model": "K-Means",
                    "K": int(k),
                    "Silhouette": round(float(silhouette_score(X, km_labels)), 4),
                    "Davies_Bouldin": round(float(davies_bouldin_score(X, km_labels)), 4),
                    "Min_Cluster_Size": int(km_sizes.min()),
                    "Max_Cluster_Size": int(km_sizes.max()),
                    "Soft_Probabilities": "No (distance only)",
                    "New_Customer_Predict": "Yes",
                    "BIC": None,
                }
            )

            # 2. Gaussian Mixture Model (full covariance)
            gmm = GaussianMixture(
                n_components=k,
                covariance_type="full",
                n_init=10,
                random_state=random_state,
            )
            gmm_labels = gmm.fit_predict(X)
            gmm_sizes = pd.Series(gmm_labels).value_counts()
            rows.append(
                {
                    "Scaler": scaler_name,
                    "Model": "GMM (full)",
                    "K": int(k),
                    "Silhouette": round(float(silhouette_score(X, gmm_labels)), 4),
                    "Davies_Bouldin": round(float(davies_bouldin_score(X, gmm_labels)), 4),
                    "Min_Cluster_Size": int(gmm_sizes.min()),
                    "Max_Cluster_Size": int(gmm_sizes.max()),
                    "Soft_Probabilities": "Yes (predict_proba)",
                    "New_Customer_Predict": "Yes",
                    "BIC": round(float(gmm.bic(X)), 1),
                }
            )

            # 3. Agglomerative Clustering (Ward linkage)
            agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
            agg_labels = agg.fit_predict(X)
            agg_sizes = pd.Series(agg_labels).value_counts()
            rows.append(
                {
                    "Scaler": scaler_name,
                    "Model": "Agglomerative (Ward)",
                    "K": int(k),
                    "Silhouette": round(float(silhouette_score(X, agg_labels)), 4),
                    "Davies_Bouldin": round(float(davies_bouldin_score(X, agg_labels)), 4),
                    "Min_Cluster_Size": int(agg_sizes.min()),
                    "Max_Cluster_Size": int(agg_sizes.max()),
                    "Soft_Probabilities": "No",
                    "New_Customer_Predict": "No",
                    "BIC": None,
                }
            )

    return pd.DataFrame(rows)


def summarize_best_benchmark(bench_df: pd.DataFrame, target_k: int = 2) -> dict[str, Any]:
    """Summarize top Silhouette and Davies-Bouldin configurations at `target_k`."""
    sub = bench_df[bench_df["K"] == target_k].copy()
    if sub.empty:
        sub = bench_df.copy()

    best_sil = sub.loc[sub["Silhouette"].idxmax()]
    best_db = sub.loc[sub["Davies_Bouldin"].idxmin()]

    return {
        "k": int(target_k),
        "best_silhouette": {
            "model": str(best_sil["Model"]),
            "scaler": str(best_sil["Scaler"]),
            "score": float(best_sil["Silhouette"]),
        },
        "best_davies_bouldin": {
            "model": str(best_db["Model"]),
            "scaler": str(best_db["Scaler"]),
            "score": float(best_db["Davies_Bouldin"]),
        },
    }


def compute_gmm_preview_for_customer(
    customer_values: dict[str, float],
    training_df: pd.DataFrame,
    scaler: Any,
    n_components: int = 2,
    features: list[str] | tuple[str, ...] = FEATURES,
    random_state: int = SEED,
) -> dict[str, Any]:
    """Fit a read-only GMM on the training set strictly for comparative soft-probability display."""
    from src.preprocessing import transform_features, validate_customer_input

    X_train = transform_features(training_df, scaler=scaler, features=features)
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        n_init=10,
        random_state=random_state,
    ).fit(X_train)

    row = validate_customer_input(customer_values, features=features)
    x_cust = transform_features(row, scaler=scaler, features=features)
    proba = gmm.predict_proba(x_cust)[0]
    return {
        "predicted_component": int(np.argmax(proba)),
        "probabilities": {int(i): round(float(p * 100.0), 1) for i, p in enumerate(proba)},
    }
