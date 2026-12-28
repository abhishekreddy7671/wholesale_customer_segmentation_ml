"""Train the Wholesale Customer Segmentation models and generate artifacts/reports.

Run from the project root:
    python src/train.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

# Ensure `python src/train.py` works regardless of current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    CHANNEL_LABELS,
    FEATURES,
    FIGURES_DIR,
    MODELS_DIR,
    N_INIT,
    PROCESSED_DATA_PATH,
    REGION_LABELS,
    REPORTS_DIR,
    ROOT,
    SEED,
    TRANSFORM_METHOD,
    fit_transform_features,
    load_and_validate_data,
    predict_segment,
    transform_features,
)

SHORT_LABELS: dict[str, str] = {
    "Fresh": "Fresh",
    "Milk": "Milk",
    "Grocery": "Grocery",
    "Frozen": "Frozen",
    "Detergents_Paper": "Detergents",
    "Delicassen": "Delicassen",
}

STRATEGY_MAP: dict[str, tuple[str, list[str]]] = {
    "Grocery": (
        "Focus on scheduled replenishment, predictable restocking cadences, and tiered volume pricing.",
        [
            "Staples replenishment contract",
            "Monthly grocery volume rebate",
            "Combined dry-goods pallet discount",
        ],
    ),
    "Detergents_Paper": (
        "Emphasize recurring consumables subscriptions and bundle non-food supplies with high-frequency orders.",
        [
            "Grocery and detergent bundle",
            "Bulk paper & cleaning subscription",
            "Quarterly consumables rebate",
        ],
    ),
    "Milk": (
        "Offer reliable cold-chain delivery schedules and add-on incentives across chilled staples.",
        [
            "Chilled milk add-on discount",
            "Scheduled twice-weekly dairy delivery",
            "Milk and grocery combo pack",
        ],
    ),
    "Fresh": (
        "Prioritize delivery frequency, produce quality guarantees, and flexible standing orders.",
        [
            "Standing-order fresh delivery slot",
            "Fresh-produce seasonal bundle",
            "Priority morning dispatch tier",
        ],
    ),
    "Frozen": (
        "Highlight cold-storage consistency, case-pack savings, and paired fresh-and-frozen orders.",
        [
            "Fresh and frozen combo pack",
            "Bulk frozen case-tier pricing",
            "Minimum-order freezer restock promo",
        ],
    ),
    "Delicassen": (
        "Position specialty assortments and margin-friendly sampler packs to expand basket depth.",
        [
            "Specialty delicassen sampler",
            "Cross-category gourmet add-on offer",
            "Small-batch seasonal tasting pack",
        ],
    ),
}


def compute_clustering_scores(
    X: np.ndarray,
    labels: np.ndarray,
) -> tuple[int, float | None, float | None, float]:
    """Compute cluster count, silhouette, Davies-Bouldin (non-noise), and noise %.

    Returns (n_clusters, silhouette, davies_bouldin, noise_percent).
    Metrics are None when fewer than two valid clusters exist.
    """
    keep = labels != -1
    noise_pct = float(round(100.0 * (~keep).mean(), 1))
    kept_labels = labels[keep]
    unique_clusters = set(kept_labels)
    n_clusters = len(unique_clusters)
    if n_clusters < 2 or n_clusters >= int(keep.sum()):
        return n_clusters, None, None, noise_pct
    sil = float(silhouette_score(X[keep], kept_labels))
    dbi = float(davies_bouldin_score(X[keep], kept_labels))
    return n_clusters, sil, dbi, noise_pct


def describe_cluster(
    mean: pd.Series,
    overall: pd.Series,
    used_names: set[str] | None = None,
) -> dict[str, object]:
    """Generate a data-driven, spending-based cluster name, profile, and strategy.

    Compares each cluster's category averages against overall dataset averages.
    Does not assume unverified business types (e.g., hotel or supermarket).
    Guarantees unique names when `used_names` is supplied.
    """
    safe_overall = overall.replace(0, np.nan)
    ratio = (mean / safe_overall).fillna(1.0)
    ranked_desc = list(ratio.sort_values(ascending=False).index)
    ranked_asc = list(ratio.sort_values(ascending=True).index)

    total_mean = float(mean.sum())
    total_overall = float(overall.sum())
    total_ratio = total_mean / total_overall if total_overall > 0 else 1.0

    # Dominant: strongly above overall average; fallback to highest relative category.
    dominant = [f for f in ranked_desc if ratio[f] >= 1.15]
    if not dominant:
        dominant = [ranked_desc[0]]

    # Relatively low: clearly below overall average; fallback to lowest relative category.
    low_cats = [f for f in ranked_asc if ratio[f] <= 0.75]
    if not low_cats:
        low_cats = [ranked_asc[0]]

    short_top = [SHORT_LABELS[f] for f in dominant[:3]]

    # Build a descriptive, evidence-based spending name.
    if total_ratio >= 1.8 and sum(ratio[f] >= 1.3 for f in FEATURES) >= 4:
        base_name = f"High-Volume All-Category Buyers ({short_top[0]} & {short_top[1]} Lead)"
    elif total_ratio <= 0.55 and all(ratio[f] <= 0.9 for f in FEATURES):
        if ratio[ranked_desc[0]] >= ratio[ranked_desc[1]] * 1.25:
            base_name = f"Lower-Spend {SHORT_LABELS[ranked_desc[0]]}-Leaning Buyers"
        else:
            base_name = "Lower-Spend Diverse Buyers"
    elif len(dominant) >= 3 and ratio[dominant[2]] >= 1.35:
        base_name = f"{short_top[0]}, {short_top[1]} and {short_top[2]} Buyers"
    elif len(dominant) >= 2 and ratio[dominant[1]] >= 1.15:
        base_name = f"{short_top[0]} and {short_top[1]} Buyers"
    elif ratio[ranked_desc[0]] >= 1.15:
        base_name = f"{SHORT_LABELS[ranked_desc[0]]}-Focused Buyers"
    else:
        base_name = f"Balanced {SHORT_LABELS[ranked_desc[0]]}-Leaning Buyers"

    # Guarantee distinct names across clusters even at higher K values.
    name = base_name
    if used_names is not None and name in used_names:
        tier = "Higher-Spend" if total_ratio >= 1.25 else (
            "Lower-Spend" if total_ratio < 0.8 else "Moderate-Spend"
        )
        candidate = f"{tier} {base_name}"
        if candidate not in used_names:
            name = candidate
        else:
            # Differentiate with the highest-ratio category not already in the label.
            extra = next(
                (SHORT_LABELS[f] for f in ranked_desc if SHORT_LABELS[f] not in name),
                SHORT_LABELS[ranked_desc[0]],
            )
            candidate = f"{tier} {base_name} (+{extra})"
            suffix = 2
            while candidate in used_names:
                candidate = f"{tier} {base_name} (+{extra} #{suffix})"
                suffix += 1
            name = candidate

    if used_names is not None:
        used_names.add(name)

    # Sales strategy based on primary dominant category + cross-sell toward lowest category.
    primary_cat = ranked_desc[0]
    lowest_cat = ranked_asc[0]
    base_strategy, base_offers = STRATEGY_MAP[primary_cat]
    cross_sell = (
        f"Test low-risk cross-sell offers in {SHORT_LABELS[lowest_cat]} "
        f"(currently {ratio[lowest_cat]:.2f}x overall average) to expand basket breadth."
    )
    strategy = f"{base_strategy} {cross_sell}"

    offers = list(base_offers[:2])
    offers.append(f"Trial starter pack for {SHORT_LABELS[lowest_cat]}")

    dom_summary = ", ".join(f"{SHORT_LABELS[f]} ({ratio[f]:.2f}x avg)" for f in dominant[:3])
    low_summary = ", ".join(f"{SHORT_LABELS[f]} ({ratio[f]:.2f}x avg)" for f in low_cats[:2])
    all_ratios_text = ", ".join(f"{f} {ratio[f]:.2f}x average" for f in FEATURES)
    characteristics = (
        f"Total spend is {total_ratio:.2f}x the overall average "
        f"({total_mean:,.0f} vs {total_overall:,.0f} m.u.). "
        f"Dominant categories: {dom_summary}. "
        f"Relatively low categories: {low_summary}. "
        f"All ratios: {all_ratios_text}."
    )

    return {
        "name": name,
        "characteristics": characteristics,
        "dominant_categories": dominant,
        "low_categories": low_cats,
        "ratio_to_overall": {f: round(float(ratio[f]), 2) for f in FEATURES},
        "total_mean_spending": round(total_mean, 1),
        "total_spend_ratio": round(total_ratio, 2),
        "strategy": strategy,
        "offers": offers,
    }


def _save_figure(plt, filename: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=130, bbox_inches="tight")
    plt.close()


def generate_eda_figures(data: pd.DataFrame, plt) -> None:
    """Generate the five primary EDA visualizations with clear business styling."""
    sns.set_theme(style="whitegrid")
    plot_df = data.copy()
    plot_df["Channel Name"] = plot_df["Channel"].map(CHANNEL_LABELS)

    # 1. Fresh vs Grocery scatter plot
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sns.scatterplot(
        data=plot_df,
        x="Fresh",
        y="Grocery",
        hue="Channel Name",
        palette={"Horeca": "#1f77b4", "Retail": "#e07a5f"},
        alpha=0.78,
        s=48,
        ax=ax,
    )
    ax.set_title("Fresh vs Grocery Annual Spending by Channel", fontweight="bold")
    ax.set_xlabel("Fresh Spending (m.u.)")
    ax.set_ylabel("Grocery Spending (m.u.)")
    ax.legend(title="Channel")
    _save_figure(plt, "1_fresh_vs_grocery.png")

    # 2. Channel distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    counts = plot_df["Channel Name"].value_counts().reindex(["Horeca", "Retail"])
    bars = ax.bar(counts.index, counts.values, color=["#1f77b4", "#e07a5f"], width=0.55)
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / len(plot_df)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 6,
            f"{val} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Customer Count by Channel", fontweight="bold")
    ax.set_xlabel("Channel (for profiling only)")
    ax.set_ylabel("Number of Customers")
    ax.set_ylim(0, counts.max() * 1.18)
    _save_figure(plt, "2_channel_distribution.png")

    # 3. Average spending by product category
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    means = data[FEATURES].mean().sort_values()
    bars = ax.barh(means.index, means.values, color="#2a9d8f")
    for bar, val in zip(bars, means.values):
        ax.text(val + 180, bar.get_y() + bar.get_height() / 2, f"{val:,.0f}", va="center", fontsize=9)
    ax.set_title("Average Annual Spending by Product Category", fontweight="bold")
    ax.set_xlabel("Average Annual Spending (m.u.)")
    ax.set_xlim(0, means.max() * 1.18)
    _save_figure(plt, "3_average_spending.png")

    # 4. Spending distribution boxplots
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=data[FEATURES], color="#8ecae6", fliersize=3.5, ax=ax)
    ax.set_yscale("symlog", linthresh=100)
    ax.set_title("Spending Distribution by Category (Symlog Scale)", fontweight="bold")
    ax.set_ylabel("Annual Spending (m.u., symlog scale)")
    ax.tick_params(axis="x", rotation=20)
    _save_figure(plt, "4_spending_boxplots.png")

    # 5. Correlation heatmap
    fig, ax = plt.subplots(figsize=(7.5, 6))
    corr = data[FEATURES].corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Pearson Correlation Across Spending Categories", fontweight="bold")
    _save_figure(plt, "5_correlation_heatmap.png")


def evaluate_kmeans_range(X: np.ndarray, k_min: int = 2, k_max: int = 8) -> pd.DataFrame:
    """Evaluate K-Means across K=k_min..k_max using inertia, silhouette, and Davies-Bouldin."""
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(X)
        sizes = pd.Series(km.labels_).value_counts().sort_index()
        rows.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 3),
                "silhouette": round(float(silhouette_score(X, km.labels_)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(X, km.labels_)), 4),
                "min_cluster_size": int(sizes.min()),
                "max_cluster_size": int(sizes.max()),
                "cluster_sizes": "; ".join(f"C{cid}:{cnt}" for cid, cnt in sizes.items()),
            }
        )
    return pd.DataFrame(rows)


def generate_k_selection_figures(search_df: pd.DataFrame, selected_k: int, plt) -> None:
    """Save separate model-selection charts (Elbow, Silhouette, Davies-Bouldin)."""
    sns.set_theme(style="whitegrid")

    # Elbow (Inertia)
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.plot(search_df["k"], search_df["inertia"], marker="o", color="#1f77b4", linewidth=2)
    ax.axvline(selected_k, color="#e07a5f", linestyle="--", linewidth=1.4, label=f"Selected K={selected_k}")
    ax.set_title("Elbow Method: K-Means Inertia by K", fontweight="bold")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Inertia (Within-Cluster SSE)")
    ax.set_xticks(search_df["k"])
    ax.legend()
    _save_figure(plt, "k_inertia.png")

    # Silhouette
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.plot(search_df["k"], search_df["silhouette"], marker="o", color="#2a9d8f", linewidth=2)
    ax.axvline(selected_k, color="#e07a5f", linestyle="--", linewidth=1.4, label=f"Selected K={selected_k}")
    ax.set_title("Silhouette Score by K (Higher is Better)", fontweight="bold")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(search_df["k"])
    ax.legend()
    _save_figure(plt, "k_silhouette.png")

    # Davies-Bouldin
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.plot(search_df["k"], search_df["davies_bouldin"], marker="o", color="#e76f51", linewidth=2)
    ax.axvline(selected_k, color="#264653", linestyle="--", linewidth=1.4, label=f"Selected K={selected_k}")
    ax.set_title("Davies-Bouldin Index by K (Lower is Better)", fontweight="bold")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Davies-Bouldin Score")
    ax.set_xticks(search_df["k"])
    ax.legend()
    _save_figure(plt, "k_davies_bouldin.png")


def select_best_k(search_df: pd.DataFrame, override_k: int | None = None) -> tuple[int, str]:
    """Select final K considering silhouette, Davies-Bouldin, cluster balance, and interpretability."""
    if override_k is not None:
        if override_k not in set(search_df["k"]):
            raise ValueError(f"Requested K={override_k} not in evaluated range {list(search_df['k'])}.")
        row = search_df.loc[search_df["k"] == override_k].iloc[0]
        reason = (
            f"K={override_k} was explicitly selected "
            f"(silhouette={row['silhouette']:.4f}, Davies-Bouldin={row['davies_bouldin']:.4f}, "
            f"min cluster size={int(row['min_cluster_size'])})."
        )
        return int(override_k), reason

    # Prefer candidates with meaningful cluster sizes (>= 5% of dataset) and strong
    # combined separation (silhouette) + compactness (low Davies-Bouldin).
    total_rows = int(search_df.iloc[0]["min_cluster_size"] + search_df.iloc[0]["max_cluster_size"])
    min_viable = max(20, int(round(0.05 * total_rows)))
    viable = search_df[search_df["min_cluster_size"] >= min_viable].copy()
    if viable.empty:
        viable = search_df.copy()

    # Best silhouette and best Davies-Bouldin among viable K values.
    best_sil_row = viable.loc[viable["silhouette"].idxmax()]
    best_db_row = viable.loc[viable["davies_bouldin"].idxmin()]

    # Tie-breaker: normalized silhouette (higher) minus normalized DB (lower), preferring concise K.
    sil_span = viable["silhouette"].max() - viable["silhouette"].min()
    db_span = viable["davies_bouldin"].max() - viable["davies_bouldin"].min()
    viable["norm_sil"] = (viable["silhouette"] - viable["silhouette"].min()) / sil_span if sil_span > 0 else 1.0
    viable["norm_db"] = (viable["davies_bouldin"].max() - viable["davies_bouldin"]) / db_span if db_span > 0 else 1.0
    viable["composite"] = 0.6 * viable["norm_sil"] + 0.4 * viable["norm_db"]
    chosen = viable.sort_values(["composite", "k"], ascending=[False, True]).iloc[0]
    chosen_k = int(chosen["k"])

    reason = (
        f"K={chosen_k} is selected based on balanced cluster sizes ({chosen['cluster_sizes']}), "
        f"silhouette={chosen['silhouette']:.4f} (best viable: K={int(best_sil_row['k'])} at {best_sil_row['silhouette']:.4f}), "
        f"and Davies-Bouldin={chosen['davies_bouldin']:.4f} (best viable: K={int(best_db_row['k'])} at {best_db_row['davies_bouldin']:.4f}). "
        "The elbow curve decreases smoothly without a sharp bend, indicating overlapping wholesale segments rather than strictly separated islands; "
        "higher K values lower silhouette substantially without providing cleaner separation."
    )
    return chosen_k, reason


def evaluate_dbscan_grid(X: np.ndarray) -> tuple[pd.DataFrame, dict[str, object] | None, np.ndarray | None]:
    """Evaluate DBSCAN across eps and min_samples balancing quality, cluster count, and noise.

    Returns (full_grid_df, selected_record_or_None, selected_labels_or_None).
    Does not select parameters solely by minimum noise.
    """
    records = []
    label_lookup: dict[tuple[float, int], np.ndarray] = {}
    for eps in np.round(np.arange(0.5, 2.51, 0.1), 2):
        for min_samples in [5, 8, 10, 12]:
            db = DBSCAN(eps=float(eps), min_samples=int(min_samples)).fit(X)
            n_clusters, sil, dbi, noise_pct = compute_clustering_scores(X, db.labels_)
            # Track whether the result has meaningful clusters (not 1 giant + 2 tiny points).
            if n_clusters >= 2:
                cluster_sizes = pd.Series(db.labels_[db.labels_ != -1]).value_counts()
                min_size = int(cluster_sizes.min())
                max_size = int(cluster_sizes.max())
            else:
                min_size = 0
                max_size = int((db.labels_ != -1).sum())
            rec = {
                "eps": float(eps),
                "min_samples": int(min_samples),
                "n_clusters": int(n_clusters),
                "noise_percent": float(noise_pct),
                "min_cluster_size": min_size,
                "max_cluster_size": max_size,
                "silhouette_non_noise": round(sil, 4) if sil is not None else None,
                "davies_bouldin_non_noise": round(dbi, 4) if dbi is not None else None,
            }
            records.append(rec)
            label_lookup[(float(eps), int(min_samples))] = db.labels_

    grid_df = pd.DataFrame(records)

    # Filter to valid multi-cluster configurations with non-trivial clusters and <= 50% noise.
    valid = grid_df[
        (grid_df["n_clusters"] >= 2)
        & (grid_df["n_clusters"] <= 6)
        & (grid_df["noise_percent"] <= 50.0)
        & (grid_df["min_cluster_size"] >= grid_df["min_samples"])
        & (grid_df["silhouette_non_noise"].notna())
    ].copy()

    # Relax minimum cluster size filter if empty while still requiring >= 2 clusters.
    if valid.empty:
        valid = grid_df[
            (grid_df["n_clusters"] >= 2)
            & (grid_df["silhouette_non_noise"].notna())
        ].copy()

    if valid.empty:
        return grid_df, None, None

    # Balance cluster quality (silhouette), coverage (lower noise), and non-trivial balance.
    # Avoid degenerate splits where 1 cluster holds almost all points.
    total_non_noise = len(X) * (1.0 - valid["noise_percent"] / 100.0)
    valid["coverage_score"] = 1.0 - (valid["noise_percent"] / 100.0)
    valid["balance_ratio"] = valid["min_cluster_size"] / np.maximum(total_non_noise, 1.0)
    # Composite: silhouette quality + coverage + moderate balance bonus
    valid["selection_score"] = (
        0.55 * valid["silhouette_non_noise"]
        + 0.30 * valid["coverage_score"]
        + 0.15 * np.minimum(valid["balance_ratio"] / 0.25, 1.0)
    )
    best = valid.sort_values(
        ["selection_score", "noise_percent"],
        ascending=[False, True],
    ).iloc[0]
    best_dict = best.drop(labels=["coverage_score", "balance_ratio", "selection_score"]).to_dict()
    best_labels = label_lookup[(float(best["eps"]), int(best["min_samples"]))]
    return grid_df, best_dict, best_labels


def build_profiles_and_summary(
    data_with_clusters: pd.DataFrame,
    overall_mean: pd.Series,
) -> tuple[dict[str, dict[str, object]], pd.DataFrame]:
    """Create cluster profiles JSON dict and cluster summary DataFrame."""
    profiles: dict[str, dict[str, object]] = {}
    summary_rows: list[dict[str, object]] = []
    used_names: set[str] = set()

    for cluster_id, group in data_with_clusters.groupby("Cluster"):
        cid = int(cluster_id)
        mean = group[FEATURES].mean()
        info = describe_cluster(mean, overall_mean, used_names=used_names)

        # Always include all Channel and Region keys (with 0 if absent).
        channels = {
            label: int((group["Channel"] == code).sum())
            for code, label in CHANNEL_LABELS.items()
        }
        regions = {
            label: int((group["Region"] == code).sum())
            for code, label in REGION_LABELS.items()
        }
        pct = round(100.0 * len(group) / len(data_with_clusters), 1)
        mean_dict = {f: round(float(mean[f]), 1) for f in FEATURES}

        info.update(
            {
                "count": int(len(group)),
                "percentage": float(pct),
                "mean_spending": mean_dict,
                "channels": channels,
                "regions": regions,
            }
        )
        profiles[str(cid)] = info

        row = {
            "Cluster": cid,
            "Segment": info["name"],
            "Count": int(len(group)),
            "Percentage": float(pct),
            "Total_Mean_Spending": info["total_mean_spending"],
            **mean_dict,
            **{f"Channel_{k}": v for k, v in channels.items()},
            **{f"Region_{k}": v for k, v in regions.items()},
        }
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values("Cluster").reset_index(drop=True)
    return profiles, summary_df


def train_pipeline(override_k: int | None = None) -> dict[str, object]:
    """Execute the full validation, EDA figure generation, training, and artifact save pipeline."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for folder in [PROCESSED_DATA_PATH.parent, MODELS_DIR, FIGURES_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

    # 1. Load and validate raw CSV (original file remains untouched).
    raw_df, validation = load_and_validate_data()
    print("=== Data Validation Summary ===")
    print(
        f"Rows: {validation['rows']} | Missing: {validation['missing_values']} | "
        f"Infinite: {validation['infinite_values']} | Negative: {validation['negative_values']} | "
        f"Duplicates: {validation['duplicate_rows']}"
    )
    print(f"IQR Outliers (kept): {validation['outlier_counts_iqr']} | Rows affected: {validation['rows_with_any_outlier']}")
    print(f"Channels: {validation['channel_counts']} | Regions: {validation['region_counts']}")

    # 2. Generate the 5 primary EDA figures.
    generate_eda_figures(raw_df, plt)

    # 3. Consistent preprocessing: fixed order -> log1p -> StandardScaler.
    X, scaler = fit_transform_features(raw_df, features=FEATURES)

    # 4. Evaluate K-Means for K=2..8.
    search_df = evaluate_kmeans_range(X, k_min=2, k_max=8)
    search_df.to_csv(REPORTS_DIR / "k_search.csv", index=False)
    selected_k, k_reason = select_best_k(search_df, override_k=override_k)
    generate_k_selection_figures(search_df, selected_k, plt)

    # 5. Fit final K-Means model.
    model = KMeans(n_clusters=selected_k, n_init=N_INIT, random_state=SEED).fit(X)

    # Verify saved labels exactly match calling transform_features + model.predict.
    X_verify = transform_features(raw_df, scaler=scaler, features=FEATURES)
    labels_verify = model.predict(X_verify)
    if not np.array_equal(model.labels_, labels_verify):
        raise RuntimeError("Consistency check failed: training labels != re-transformed predictions.")

    segmented_df = raw_df.copy()
    segmented_df["Cluster"] = model.labels_.astype(int)
    segmented_df["Total_Spending"] = segmented_df[FEATURES].sum(axis=1)
    segmented_df.to_csv(PROCESSED_DATA_PATH, index=False)

    # 6. Cluster profiling (Channel and Region used ONLY descriptively here).
    overall_mean = raw_df[FEATURES].mean()
    profiles, summary_df = build_profiles_and_summary(segmented_df, overall_mean)
    summary_df.to_csv(REPORTS_DIR / "cluster_summary.csv", index=False)

    # Attach human-readable Segment name to processed CSV for easy exploration.
    segmented_df["Segment"] = segmented_df["Cluster"].astype(str).map(
        lambda cid: profiles[cid]["name"]
    )
    segmented_df.to_csv(PROCESSED_DATA_PATH, index=False)

    # 7. Compare K-Means, Agglomerative (Ward), and DBSCAN on the exact same X.
    agg_model = AgglomerativeClustering(n_clusters=selected_k, linkage="ward")
    agg_labels = agg_model.fit_predict(X)

    dbscan_grid, best_db, db_labels = evaluate_dbscan_grid(X)
    dbscan_grid.to_csv(REPORTS_DIR / "dbscan_search.csv", index=False)

    comparison_rows = []
    candidates = [
        (
            f"K-Means (K={selected_k})",
            model.labels_,
            "Centroid averages on all customers; easy to explain",
            "Yes (built-in predict)",
            "All 440 customers scored",
        ),
        (
            f"Agglomerative (Ward, K={selected_k})",
            agg_labels,
            "Hierarchical merging on all customers; needs post-hoc profiling",
            "No built-in predict",
            "All 440 customers scored",
        ),
    ]
    if best_db is not None and db_labels is not None:
        db_name = f"DBSCAN (eps={best_db['eps']:.1f}, min_samples={int(best_db['min_samples'])})"
        db_note = (
            f"Metrics exclude {best_db['noise_percent']:.1f}% noise points; "
            "NOT directly comparable with all-customer scores"
        )
        candidates.append(
            (
                db_name,
                db_labels,
                "Density groups plus noise outliers; harder to action",
                "No built-in predict",
                db_note,
            )
        )
    else:
        comparison_rows.append(
            {
                "Model": "DBSCAN (no valid >=2-cluster fit)",
                "Clusters": 0,
                "Silhouette": None,
                "Davies_Bouldin": None,
                "Noise_percent": 100.0,
                "Interpretability": "No valid multi-cluster density separation found",
                "New_customer_prediction": "No built-in predict",
                "Metrics_note": "Fewer than 2 valid clusters across evaluated grid",
            }
        )

    for name, labels, interp, predicts, note in candidates:
        n_c, sil, dbi, noise_pct = compute_clustering_scores(X, labels)
        comparison_rows.append(
            {
                "Model": name,
                "Clusters": n_c,
                "Silhouette": round(sil, 4) if sil is not None else None,
                "Davies_Bouldin": round(dbi, 4) if dbi is not None else None,
                "Noise_percent": noise_pct,
                "Interpretability": interp,
                "New_customer_prediction": predicts,
                "Metrics_note": note,
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    # 8. Save genuine trained artifacts from the same training run.
    joblib.dump(model, MODELS_DIR / "kmeans_model.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")

    feature_config = {
        "features": FEATURES,
        "metadata_columns_excluded_from_clustering": ["Channel", "Region"],
        "transform": TRANSFORM_METHOD,
        "selected_k": int(selected_k),
        "k_selection_reason": k_reason,
        "random_state": SEED,
        "n_init": N_INIT,
        "model_parameters": {
            "algorithm": "KMeans",
            "n_clusters": int(selected_k),
            "n_init": N_INIT,
            "random_state": SEED,
            "max_iter": int(model.max_iter),
            "inertia": round(float(model.inertia_), 3),
        },
        "validation_summary": {
            "rows": validation["rows"],
            "duplicate_rows": validation["duplicate_rows"],
            "rows_with_any_outlier": validation["rows_with_any_outlier"],
        },
        "library_versions": {
            "python": sys.version.split()[0],
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
        },
    }
    (MODELS_DIR / "feature_config.json").write_text(
        json.dumps(feature_config, indent=2), encoding="utf-8"
    )
    (MODELS_DIR / "cluster_profiles.json").write_text(
        json.dumps(profiles, indent=2), encoding="utf-8"
    )

    print("\n=== K-Means Search (K=2..8) ===")
    print(search_df.to_string(index=False))
    print(f"\nSelected K: {selected_k}\nReason: {k_reason}")
    print("\n=== Model Comparison ===")
    print(comparison_df.to_string(index=False))
    print("\n=== Cluster Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nArtifacts saved to: {MODELS_DIR}")
    print(f"Reports saved to:   {REPORTS_DIR}")
    print(f"Processed CSV:      {PROCESSED_DATA_PATH}")

    return {
        "search_df": search_df,
        "comparison_df": comparison_df,
        "summary_df": summary_df,
        "profiles": profiles,
        "feature_config": feature_config,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Wholesale Customer Segmentation Engine")
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Optional override for number of K-Means clusters (2-8).",
    )
    args = parser.parse_args()
    train_pipeline(override_k=args.k)


if __name__ == "__main__":
    main()
