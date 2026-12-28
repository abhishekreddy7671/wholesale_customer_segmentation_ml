"""Streamlit Business Analytics Dashboard for Wholesale Customer Segmentation."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent_tools import (
    AGENT_TOOL_SCHEMAS,
    EXAMPLE_AGENT_PROMPTS,
    compute_what_if_flip,
    run_agent_workflow,
)
from src.explainability import (
    DISPLAY_LABELS,
    explain_prediction,
    get_display_label,
)
from src.model_benchmark import (
    compute_gmm_preview_for_customer,
    run_model_scaler_benchmark,
    summarize_best_benchmark,
)
from src.preprocessing import (
    CHANNEL_LABELS,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DATA_PATH,
    REGION_LABELS,
    REPORTS_DIR,
    check_artifact_compatibility,
    load_artifacts,
)

st.set_page_config(
    page_title="Wholesale Customer Segmentation Engine",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, modern business-analytics styling.
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
        }
        .kpi-card {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
        }
        .kpi-label {
            font-size: 0.80rem;
            color: #475569;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.2rem;
        }
        .kpi-value {
            font-size: 1.45rem;
            color: #0f172a;
            font-weight: 700;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748b;
            margin-top: 0.15rem;
        }
        .section-note {
            color: #475569;
            font-size: 0.94rem;
            margin-top: -0.35rem;
            margin-bottom: 1rem;
        }
        .segment-card {
            background-color: #f8fafc;
            border-left: 4px solid #2a9d8f;
            border-top: 1px solid #e2e8f0;
            border-right: 1px solid #e2e8f0;
            border-bottom: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.9rem;
        }
        .rec-card {
            background-color: #f8fafc;
            border-left: 4px solid #1f77b4;
            border-top: 1px solid #e2e8f0;
            border-right: 1px solid #e2e8f0;
            border-bottom: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 0.85rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        .segment-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.35rem;
        }
        .badge-firm {
            display: inline-block;
            background-color: #dcfce7;
            color: #166534;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.82rem;
        }
        .badge-moderate {
            display: inline-block;
            background-color: #fef9c3;
            color: #854d0e;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.82rem;
        }
        .badge-boundary {
            display: inline-block;
            background-color: #fee2e2;
            color: #991b1b;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.82rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


INPUT_LABELS = {
    "Fresh": "Fresh Products (m.u./year)",
    "Milk": "Milk & Dairy (m.u./year)",
    "Grocery": "Grocery Staples (m.u./year)",
    "Frozen": "Frozen Goods (m.u./year)",
    "Detergents_Paper": "Detergents & Paper (m.u./year)",
    "Delicassen": "Delicatessen (m.u./year)",
}

# Concise preset names displayed in a 2x2 grid so labels never truncate.
EXAMPLE_PROFILES = {
    "Fresh & Frozen": {
        "Fresh": 18000.0,
        "Milk": 1600.0,
        "Grocery": 2200.0,
        "Frozen": 4500.0,
        "Detergents_Paper": 250.0,
        "Delicassen": 900.0,
    },
    "Grocery & Retail": {
        "Fresh": 4500.0,
        "Milk": 11500.0,
        "Grocery": 18500.0,
        "Frozen": 1200.0,
        "Detergents_Paper": 7800.0,
        "Delicassen": 1600.0,
    },
    "High-Volume": {
        "Fresh": 32000.0,
        "Milk": 14000.0,
        "Grocery": 21000.0,
        "Frozen": 6500.0,
        "Detergents_Paper": 6200.0,
        "Delicassen": 4200.0,
    },
    "Compact": {
        "Fresh": 2800.0,
        "Milk": 1200.0,
        "Grocery": 1800.0,
        "Frozen": 700.0,
        "Detergents_Paper": 350.0,
        "Delicassen": 300.0,
    },
}

NAV_SECTIONS = [
    "Dashboard Overview",
    "Customer Segmentation",
    "ML Agent",
    "Segment Insights",
    "Model Performance",
    "Dataset Explorer",
]


@st.cache_resource
def get_model_bundle():
    return load_artifacts(MODELS_DIR)


@st.cache_data
def load_csv_cached(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data
def get_benchmark_table(df_json: str, features_tuple: tuple[str, ...]) -> pd.DataFrame:
    df = pd.read_json(io.StringIO(df_json), orient="split")
    return run_model_scaler_benchmark(df, k_values=(2, 3, 4), features=features_tuple)


@st.cache_data
def get_gmm_comparison_cached(
    values_key: tuple[tuple[str, float], ...],
    df_json: str,
    n_components: int,
    features_tuple: tuple[str, ...],
) -> dict:
    _, scaler, _, _ = get_model_bundle()
    df = pd.read_json(io.StringIO(df_json), orient="split")
    return compute_gmm_preview_for_customer(
        customer_values=dict(values_key),
        training_df=df,
        scaler=scaler,
        n_components=n_components,
        features=features_tuple,
    )


def friendly_segment_text(text: str) -> str:
    """Replace internal feature spelling 'Delicassen' with 'Delicatessen' in UI text."""
    return str(text).replace("Delicassen", "Delicatessen")


def render_kpi(column, label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    column.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{sub_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_boundary_badge(label: str) -> str:
    if label == "Firmly inside segment":
        css = "badge-firm"
    elif label == "Moderate segment fit":
        css = "badge-moderate"
    else:
        css = "badge-boundary"
    return f'<span class="{css}">{label}</span>'


def _slider_max_for(data: pd.DataFrame, feat: str) -> float:
    p95 = float(data[feat].quantile(0.95))
    return float(max(5000.0, np.ceil(p95 / 1000.0) * 1000.0))


def init_input_state(features: list[str], defaults: dict[str, float], slider_maxes: dict[str, float]) -> None:
    for feat in features:
        spend_key = f"spend_{feat}"
        slider_key = f"slider_{feat}"
        if spend_key not in st.session_state:
            st.session_state[spend_key] = float(defaults[feat])
        if slider_key not in st.session_state:
            st.session_state[slider_key] = float(min(st.session_state[spend_key], slider_maxes[feat]))
    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None


def set_input_values(
    features: list[str],
    values: dict[str, float],
    slider_maxes: dict[str, float],
    clear_prediction: bool = False,
) -> None:
    for feat in features:
        val = float(values[feat])
        st.session_state[f"spend_{feat}"] = val
        st.session_state[f"slider_{feat}"] = float(min(max(val, 0.0), slider_maxes[feat]))
    if clear_prediction:
        st.session_state["last_prediction"] = None


def _sync_from_slider(feat: str) -> None:
    st.session_state[f"spend_{feat}"] = float(st.session_state[f"slider_{feat}"])


def _sync_from_number(feat: str, slider_max: float) -> None:
    val = max(0.0, float(st.session_state[f"spend_{feat}"]))
    st.session_state[f"slider_{feat}"] = float(min(val, slider_max))


def plot_scaled_feature_comparison(explanation: dict, profiles: dict) -> plt.Figure:
    """Compare customer's log1p+scaled spend vs global mean (0.0) and assigned centroid."""
    ft = explanation["feature_table"].copy()
    cid = explanation["cluster"]
    seg_name = friendly_segment_text(profiles.get(str(cid), {}).get("name", f"Cluster {cid}"))

    labels = ft["label"].tolist()
    y = np.arange(len(labels))
    bar_h = 0.28

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.barh(y + bar_h, ft["customer_scaled"], height=bar_h, color="#0f766e", label="This Customer")
    ax.barh(y, ft["assigned_centroid_scaled"], height=bar_h, color="#2563eb", label=f"C{cid} Centroid ({seg_name[:22]})")
    ax.axvline(0.0, color="#64748b", linestyle="--", linewidth=1.3, label="Global Average (0.0)")

    ax.set_yticks(y + bar_h / 2)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized log1p Spending (z-score)")
    ax.set_title("Customer vs Global Average & Assigned Centroid (Scaled Space)", fontweight="bold", fontsize=10.5)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="best", fontsize=8.5, frameon=True)
    fig.tight_layout()
    return fig


def plot_feature_pull_chart(explanation: dict) -> plt.Figure:
    """Show exact signed squared-distance pull toward assigned cluster vs alternative cluster."""
    ft = explanation["feature_table"].sort_values("pull_score", ascending=True)
    cid = explanation["cluster"]
    other_cid = explanation["nearest_other_cluster"]
    colors = ["#16a34a" if v >= 0 else "#dc2626" for v in ft["pull_score"]]

    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    bars = ax.barh(ft["label"], ft["pull_score"], color=colors, height=0.58)
    ax.axvline(0.0, color="#334155", linewidth=1.1)

    x_min, x_max = ax.get_xlim()
    pad = max((x_max - x_min) * 0.04, 0.08)
    ax.set_xlim(x_min - pad * 2.2, x_max + pad * 2.2)

    for bar, val in zip(bars, ft["pull_score"]):
        align = "left" if val >= 0 else "right"
        offset = pad * 0.35 if val >= 0 else -pad * 0.35
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f}",
            va="center",
            ha=align,
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
        )

    ax.set_xlabel(f"← Pulls toward Cluster {other_cid}   |   Pulls toward Cluster {cid} →")
    ax.set_title("Exact Feature Contribution to Segment Assignment", fontweight="bold", fontsize=10.5)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_benchmark_metric(df_sub: pd.DataFrame, metric_col: str, title: str, ylabel: str) -> plt.Figure:
    """Grouped bar chart comparing models across StandardScaler vs RobustScaler."""
    pivot = df_sub.pivot(index="Model", columns="Scaler", values=metric_col)
    x = np.arange(len(pivot.index))
    width = 0.34

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    colors = {"StandardScaler": "#2563eb", "RobustScaler": "#0d9488"}
    for idx, col in enumerate(pivot.columns):
        vals = pivot[col].to_numpy(dtype=float)
        offset = (idx - (len(pivot.columns) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width=width, label=col, color=colors.get(col, "#64748b"))
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + (max(vals) * 0.02 if max(vals) > 0 else 0.02),
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold", fontsize=10.5)
    ax.set_ylim(0, float(np.nanmax(pivot.to_numpy())) * 1.2)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return fig


def render_distance_diagnostics(explanation: dict, profiles: dict) -> None:
    """Render centroid distance KPIs, boundary fit badge, and proximity breakdown."""
    cid = explanation["cluster"]
    other_cid = explanation["nearest_other_cluster"]
    c_name = friendly_segment_text(profiles.get(str(cid), {}).get("name", f"Cluster {cid}"))
    other_name = friendly_segment_text(profiles.get(str(other_cid), {}).get("name", f"Cluster {other_cid}"))

    d_assigned = explanation["assigned_distance"]
    d_other = explanation["other_distance"]
    margin = explanation["distance_margin"]
    affinity = explanation["affinity_pct"]

    d1, d2, d3, d4 = st.columns(4)
    render_kpi(d1, f"Dist. to Cluster {cid}", f"{d_assigned:.3f}", f"{c_name[:26]}")
    render_kpi(d2, f"Dist. to Cluster {other_cid}", f"{d_other:.3f}", f"{other_name[:26]}")
    render_kpi(d3, "Distance Margin", f"{margin:.3f}", "Higher = clearer fit")
    render_kpi(
        d4,
        "Proximity Indicator",
        f"{affinity[cid]:.1f}% vs {affinity[other_cid]:.1f}%",
        "Distance-based (not probability)",
    )

    badge_html = render_boundary_badge(explanation["boundary_label"])
    st.markdown(
        f"**Boundary Fit:** {badge_html} — {explanation['boundary_note']}",
        unsafe_allow_html=True,
    )

    # Visual bar of distance-based affinity across clusters.
    aff_df = pd.DataFrame(
        [
            {
                "Cluster": f"Cluster {k}: {friendly_segment_text(profiles.get(str(k), {}).get('name', ''))}",
                "Distance (scaled)": round(explanation["distances"][k], 4),
                "Relative Closeness (%)": explanation["affinity_pct"][k],
            }
            for k in sorted(explanation["distances"].keys())
        ]
    )
    st.progress(
        float(np.clip(affinity[cid] / 100.0, 0.0, 1.0)),
        text=f"Relative centroid closeness toward Cluster {cid}: {affinity[cid]:.1f}% (distance-derived indicator, not calibrated probability)",
    )
    with st.expander("View exact centroid distance table"):
        st.dataframe(aff_df, hide_index=True, use_container_width=True)


def render_what_if_section(what_if: dict, profiles: dict) -> None:
    """Display combined and single-category What-If flip suggestions."""
    if not what_if.get("available"):
        st.info(what_if.get("reason", "What-If analysis unavailable for this model."))
        return

    cur_cid = what_if["current_cluster"]
    tgt_cid = what_if["target_cluster"]
    tgt_name = friendly_segment_text(profiles.get(str(tgt_cid), {}).get("name", f"Cluster {tgt_cid}"))

    st.markdown(f"**Goal:** Move from **Cluster {cur_cid}** to **Cluster {tgt_cid} ({tgt_name})**")

    if what_if.get("combined_verified") and what_if.get("combined_changes"):
        st.markdown("##### Option A — Smallest Combined Adjustment Across Categories")
        st.caption(
            "Computed by projecting the customer orthogonally onto the K-Means decision boundary "
            "in scaled `log1p` space and verified with the actual model."
        )
        comb_rows = []
        for ch in what_if["combined_changes"]:
            pct_str = f"{ch['delta_pct']:+.1f}%" if ch["delta_pct"] is not None else "New spend"
            comb_rows.append(
                {
                    "Category": ch["label"],
                    "Current (m.u./yr)": int(ch["current"]),
                    "Target (m.u./yr)": int(ch["target"]),
                    "Change (m.u./yr)": f"{int(ch['delta']):+,}",
                    "Change (%)": pct_str,
                }
            )
        st.dataframe(pd.DataFrame(comb_rows), hide_index=True, use_container_width=True)

    opts = what_if.get("single_feature_options", [])
    if opts:
        st.markdown("##### Option B — Smallest Single-Category Changes")
        opt_rows = [
            {
                "Category": o["label"],
                "Action": o["direction"],
                "Current (m.u./yr)": int(o["current"]),
                "Target (m.u./yr)": int(o["target"]),
                "Change (m.u./yr)": f"{int(o['delta']):+,}",
                "Scaled Shift": o["scaled_shift"],
            }
            for o in opts
        ]
        st.dataframe(pd.DataFrame(opt_rows), hide_index=True, use_container_width=True)
    else:
        st.caption("No single category alone can flip this customer within realistic spending limits — use the combined adjustment above.")


def main() -> None:
    # Load trained artifacts safely without exposing raw tracebacks.
    try:
        model, scaler, profiles, feature_config = get_model_bundle()
    except FileNotFoundError:
        st.error(
            "Trained model artifacts are missing. "
            "Please run `python src/train.py` from the project root and refresh this page."
        )
        st.stop()
    except Exception:
        st.error(
            "Unable to load the saved model files. They may be corrupted or incompatible "
            "with your installed Python libraries. Run `python src/train.py` to regenerate them."
        )
        st.stop()

    if not PROCESSED_DATA_PATH.exists():
        st.error(
            "Segmented dataset not found. "
            "Please run `python src/train.py` from the project root and refresh this page."
        )
        st.stop()

    try:
        data = load_csv_cached(str(PROCESSED_DATA_PATH)).copy()
    except Exception:
        st.error("Unable to read the segmented dataset CSV. Run `python src/train.py` to regenerate it.")
        st.stop()

    features: list[str] = list(feature_config.get("features", []))
    if not features or any(f not in data.columns for f in features):
        st.error(
            "Feature configuration does not match the segmented dataset. "
            "Please run `python src/train.py` to rebuild consistent artifacts."
        )
        st.stop()

    selected_k = int(feature_config.get("selected_k", len(profiles)))
    is_compatible, compat_warning = check_artifact_compatibility(feature_config)

    # Ensure readable helper columns exist.
    if "Total_Spending" not in data.columns:
        data["Total_Spending"] = data[features].sum(axis=1)
    if "Segment" not in data.columns:
        data["Segment"] = data["Cluster"].astype(str).map(
            lambda cid: profiles.get(cid, {}).get("name", f"Cluster {cid}")
        )
    data["Segment_Display"] = data["Segment"].map(friendly_segment_text)
    data["Channel_Name"] = data["Channel"].map(CHANNEL_LABELS).fillna(data["Channel"].astype(str))
    data["Region_Name"] = data["Region"].map(REGION_LABELS).fillna(data["Region"].astype(str))

    # Sidebar navigation
    with st.sidebar:
        st.title("Segmentation Engine")
        st.caption("Wholesale B2B Analytics Dashboard")
        if "nav_section" not in st.session_state:
            st.session_state["nav_section"] = NAV_SECTIONS[0]
        section = st.radio(
            "Navigate",
            NAV_SECTIONS,
            key="nav_section",
        )
        st.divider()
        st.markdown(f"**Model:** K-Means (`K = {selected_k}`)")
        st.markdown("**Preprocessing:** `log1p` → `StandardScaler`")
        st.markdown("**Features:** 6 spending categories")
        st.caption("Channel and Region are used for descriptive profiling only — not as clustering inputs.")

    # Header
    st.title("Wholesale Customer Segmentation Engine")
    if not is_compatible and compat_warning:
        st.warning(compat_warning)

    # ------------------------------------------------------------------
    # A. Dashboard Overview
    # ------------------------------------------------------------------
    if section == "Dashboard Overview":
        st.subheader("Dashboard Overview")
        st.markdown(
            '<p class="section-note">'
            "High-level summary of wholesale customer annual spending across six product categories "
            "and their unsupervised spending-based segments."
            "</p>",
            unsafe_allow_html=True,
        )

        total_customers = len(data)
        num_segments = len(profiles)
        total_spend_all = float(data["Total_Spending"].sum())
        avg_spend = float(data["Total_Spending"].mean())

        c1, c2, c3, c4 = st.columns(4)
        render_kpi(c1, "Total Customers", f"{total_customers:,}")
        render_kpi(c2, "Number of Segments", f"{num_segments}")
        render_kpi(c3, "Avg Customer Spend", f"{avg_spend:,.0f} m.u.")
        render_kpi(c4, "Total Dataset Spend", f"{total_spend_all:,.0f} m.u.")

        left, right = st.columns(2)
        with left:
            st.markdown("#### Segment Distribution")
            seg_rows = [
                {
                    "Segment": f"C{cid}: {friendly_segment_text(info['name'])}",
                    "Customers": int(info["count"]),
                    "Share (%)": float(info["percentage"]),
                }
                for cid, info in sorted(profiles.items(), key=lambda item: int(item[0]))
            ]
            seg_df = pd.DataFrame(seg_rows)
            st.bar_chart(seg_df.set_index("Segment")["Customers"], color="#1f77b4", y_label="Customers")
            st.dataframe(seg_df, hide_index=True, use_container_width=True)

        with right:
            st.markdown("#### Average Spending by Product Category")
            avg_cat = (
                data[features]
                .mean()
                .rename(index=DISPLAY_LABELS)
                .sort_values(ascending=False)
                .rename("Average Spend (m.u.)")
            )
            st.bar_chart(avg_cat, color="#2a9d8f", y_label="Average Annual Spending (m.u.)")
            cat_table = pd.DataFrame(
                {
                    "Category": [get_display_label(f) for f in features],
                    "Mean (m.u./yr)": [round(float(data[f].mean()), 0) for f in features],
                    "Median (m.u./yr)": [round(float(data[f].median()), 0) for f in features],
                }
            )
            st.dataframe(cat_table, hide_index=True, use_container_width=True)

        st.info(
            "All monetary values are in monetary units per year (m.u./year) as reported in the UCI Wholesale Customers dataset. "
            "Segment names describe observed spending patterns rather than assumed business types."
        )

    # ------------------------------------------------------------------
    # B. Customer Segmentation (Upgraded UI + Explainability)
    # ------------------------------------------------------------------
    elif section == "Customer Segmentation":
        st.subheader("Customer Segmentation")
        st.markdown(
            '<p class="section-note">'
            "Enter annual spending (m.u./year) using either the sliders or numeric boxes. "
            "Predictions reuse the exact saved feature order, `log1p` transform, `StandardScaler`, and K-Means model."
            "</p>",
            unsafe_allow_html=True,
        )

        medians = {f: float(round(data[f].median(), 0)) for f in features}
        slider_maxes = {f: _slider_max_for(data, f) for f in features}
        init_input_state(features, medians, slider_maxes)

        # 2x2 grid of concise, non-truncating preset buttons.
        st.markdown("**Load a preset customer profile:**")
        preset_items = list(EXAMPLE_PROFILES.items())
        for row_start in range(0, len(preset_items), 2):
            row_cols = st.columns(2)
            for col, (label, preset_vals) in zip(row_cols, preset_items[row_start : row_start + 2]):
                col.button(
                    label,
                    use_container_width=True,
                    on_click=set_input_values,
                    args=(features, preset_vals, slider_maxes, False),
                )

        st.markdown("---")
        input_area, breakdown_area = st.columns([1.45, 1.0])

        current_values: dict[str, float] = {}
        with input_area:
            st.markdown("#### Annual Spending Inputs (`m.u./year`)")
            st.caption("Sliders cover up to the 95th percentile for quick exploration; type any value ≥ 0 into the number boxes.")
            grid_cols = st.columns(2)
            for i, feat in enumerate(features):
                with grid_cols[i % 2]:
                    current_values[feat] = float(
                        st.number_input(
                            INPUT_LABELS.get(feat, get_display_label(feat)),
                            min_value=0.0,
                            step=100.0,
                            format="%.0f",
                            key=f"spend_{feat}",
                            on_change=_sync_from_number,
                            args=(feat, slider_maxes[feat]),
                        )
                    )
                    st.slider(
                        f"{get_display_label(feat)} slider",
                        min_value=0.0,
                        max_value=slider_maxes[feat],
                        step=100.0,
                        key=f"slider_{feat}",
                        on_change=_sync_from_slider,
                        args=(feat,),
                        label_visibility="collapsed",
                    )

        # Live percentage breakdown updates dynamically before prediction.
        with breakdown_area:
            st.markdown("#### Live Spend Breakdown")
            total_live = float(sum(current_values.values()))
            render_kpi(
                st.container(),
                "Total Annual Spend",
                f"{total_live:,.0f} m.u./year",
                "Updates live as you adjust inputs",
            )
            breakdown_rows = [
                {
                    "Category": get_display_label(f),
                    "Spend (m.u./yr)": int(round(current_values[f])),
                    "Share (%)": round((current_values[f] / total_live * 100.0), 1) if total_live > 0 else 0.0,
                }
                for f in features
            ]
            bd_df = pd.DataFrame(breakdown_rows).sort_values("Share (%)", ascending=False)
            st.bar_chart(
                bd_df.set_index("Category")["Share (%)"],
                color="#0d9488",
                y_label="% of Total Spend",
                height=220,
            )
            st.dataframe(bd_df, hide_index=True, use_container_width=True)

        btn_col1, btn_col2, _ = st.columns([1.3, 1.0, 3.7])
        predict_clicked = btn_col1.button("Predict Segment", type="primary", use_container_width=True)
        btn_col2.button(
            "Reset Inputs",
            use_container_width=True,
            on_click=set_input_values,
            args=(features, medians, slider_maxes, True),
        )

        if predict_clicked:
            if sum(current_values.values()) <= 0:
                st.warning("Enter spending above 0 in at least one product category to assign a meaningful segment.")
                st.session_state["last_prediction"] = None
            else:
                try:
                    explanation = explain_prediction(
                        current_values,
                        model=model,
                        scaler=scaler,
                        features=features,
                        profiles=profiles,
                    )
                    st.session_state["last_prediction"] = {
                        "cluster": explanation["cluster"],
                        "values": dict(current_values),
                        "explanation": explanation,
                    }
                except ValueError as err:
                    st.error(f"Invalid input: {err}")
                    st.session_state["last_prediction"] = None
                except Exception:
                    st.error("Prediction could not be completed. Please verify your inputs and try again.")
                    st.session_state["last_prediction"] = None

        last_pred = st.session_state.get("last_prediction")
        if last_pred is not None:
            cid = int(last_pred["cluster"])
            used_vals = last_pred["values"]
            explanation = last_pred.get("explanation") or explain_prediction(
                used_vals, model=model, scaler=scaler, features=features, profiles=profiles
            )
            info = profiles.get(str(cid))
            if info is None:
                st.error("Predicted cluster profile is missing. Please retrain using `python src/train.py`.")
            else:
                seg_name = friendly_segment_text(info["name"])
                total_cust_spend = sum(used_vals.values())
                st.success(f"Predicted Segment — Cluster {cid}: {seg_name}")

                out_of_range = [
                    get_display_label(f)
                    for f in features
                    if used_vals[f] < float(data[f].min()) or used_vals[f] > float(data[f].max())
                ]
                if out_of_range:
                    st.warning(
                        f"Note: Value(s) for {', '.join(out_of_range)} fall outside the training range. "
                        "K-Means assigns every input to the nearest centroid, so interpret this segment with extra caution."
                    )

                st.markdown("#### Centroid Distances & Boundary Diagnostics")
                render_distance_diagnostics(explanation, profiles)

                # Optional read-only GMM soft-probability comparison.
                with st.expander("Compare with Gaussian Mixture Model (GMM) soft probabilities"):
                    st.caption(
                        "Read-only preview fit on the training set using the same `log1p -> StandardScaler` transform. "
                        "The deployed prediction above remains K-Means."
                    )
                    values_key = tuple((f, float(used_vals[f])) for f in features)
                    gmm_prev = get_gmm_comparison_cached(
                        values_key,
                        data.to_json(orient="split"),
                        selected_k,
                        tuple(features),
                    )
                    g_cols = st.columns(selected_k)
                    for i, gcol in enumerate(g_cols):
                        render_kpi(
                            gcol,
                            f"GMM Component {i}",
                            f"{gmm_prev['probabilities'].get(i, 0.0):.1f}%",
                            "Soft posterior probability",
                        )

                # Feature-contribution charts in scaled log1p space.
                st.markdown("#### Feature Contribution & Scaled Comparison")
                fc_left, fc_right = st.columns(2)
                with fc_left:
                    fig_comp = plot_scaled_feature_comparison(explanation, profiles)
                    st.pyplot(fig_comp)
                    plt.close(fig_comp)
                with fc_right:
                    fig_pull = plot_feature_pull_chart(explanation)
                    st.pyplot(fig_pull)
                    plt.close(fig_pull)

                # Raw spending comparison table.
                comp_left, comp_right = st.columns([1.25, 1.0])
                with comp_left:
                    st.markdown("#### Customer vs Segment Average (m.u./year)")
                    comp_df = pd.DataFrame(
                        {
                            "This Customer": [used_vals[f] for f in features],
                            "Segment Average": [float(info["mean_spending"][f]) for f in features],
                        },
                        index=[get_display_label(f) for f in features],
                    )
                    st.bar_chart(comp_df, stack=False, y_label="Annual Spending (m.u./year)")
                with comp_right:
                    st.markdown("#### Category Comparison Table")
                    table_df = comp_df.copy()
                    table_df["Share (%)"] = [
                        round(used_vals[f] / total_cust_spend * 100.0, 1) if total_cust_spend > 0 else 0.0
                        for f in features
                    ]
                    table_df["vs Segment Avg"] = [
                        f"{(used_vals[f] / float(info['mean_spending'][f])):.2f}x"
                        if float(info["mean_spending"][f]) > 0 else "—"
                        for f in features
                    ]
                    table_df["This Customer"] = table_df["This Customer"].round(0).astype(int)
                    table_df["Segment Average"] = table_df["Segment Average"].round(0).astype(int)
                    st.dataframe(table_df, use_container_width=True)

                with st.expander("What-If: Smallest spending changes to move to the other segment"):
                    what_if = compute_what_if_flip(
                        used_vals,
                        model=model,
                        scaler=scaler,
                        features=features,
                        training_df=data,
                    )
                    render_what_if_section(what_if, profiles)

                st.markdown("#### Segment Profile & Recommended Action")
                st.markdown(f"**Characteristics:** {friendly_segment_text(info['characteristics'])}")
                st.markdown(f"**Recommended Sales Strategy:** {friendly_segment_text(info['strategy'])}")
                offers_md = "\n".join(f"- {friendly_segment_text(offer)}" for offer in info.get("offers", []))
                st.markdown(f"**Suggested Product Offers:**\n{offers_md}")
                st.caption(
                    "Note: K-Means does not produce calibrated class probabilities; proximity percentages reflect relative Euclidean distance."
                )

    # ------------------------------------------------------------------
    # C. Interactive ML Agent Mode
    # ------------------------------------------------------------------
    elif section == "ML Agent":
        st.subheader("Interactive ML Agent Mode")
        st.markdown(
            '<p class="section-note">'
            "Describe a wholesale customer in plain English. The agent invokes structured JSON tools "
            "to parse the 6 spending estimates, run the exact saved `log1p → StandardScaler → K-Means` pipeline, "
            "explain key drivers, propose tailored B2B actions, and compute the smallest What-If changes to switch segments."
            "</p>",
            unsafe_allow_html=True,
        )
        st.info(
            "Runs 100% locally with zero API keys required using deterministic JSON tool calling "
            "(matching standard LLM function-calling schemas)."
        )

        if "agent_prompt" not in st.session_state:
            st.session_state["agent_prompt"] = EXAMPLE_AGENT_PROMPTS[0]

        st.markdown("**Try an example customer description:**")
        ex_cols = st.columns(2)
        for idx, ex in enumerate(EXAMPLE_AGENT_PROMPTS):
            with ex_cols[idx % 2]:
                if st.button(f"Example {idx + 1}: {ex[:52]}...", key=f"agent_ex_{idx}", use_container_width=True):
                    st.session_state["agent_prompt"] = ex

        prompt_text = st.text_area(
            "Describe the customer",
            key="agent_prompt",
            height=95,
            placeholder="e.g., A mid-sized cafe buying lots of milk and fresh produce, very little detergent",
        )

        run_col, schema_col = st.columns([1.4, 4.0])
        run_clicked = run_col.button("Run ML Agent", type="primary", use_container_width=True)
        if run_clicked:
            try:
                st.session_state["agent_result"] = run_agent_workflow(
                    description=prompt_text,
                    model=model,
                    scaler=scaler,
                    profiles=profiles,
                    training_df=data,
                    features=features,
                )
            except ValueError as err:
                st.error(str(err))
                st.session_state["agent_result"] = None

        with st.expander("View Registered Tool-Calling JSON Schemas"):
            st.code(json.dumps(AGENT_TOOL_SCHEMAS, indent=2), language="json")

        agent_res = st.session_state.get("agent_result")
        if agent_res:
            parsed = agent_res["parsed"]
            expl = agent_res["explanation"]
            what_if = agent_res["what_if"]
            recs = agent_res["recommendations"]
            cid = expl["cluster"]
            seg_name = friendly_segment_text(profiles.get(str(cid), {}).get("name", f"Cluster {cid}"))

            st.markdown("---")
            st.success(f"Agent Assignment — Cluster {cid}: {seg_name}")

            # 1. Parsed estimates summary
            a1, a2, a3 = st.columns(3)
            render_kpi(a1, "Detected Business Type", parsed["detected_archetype"])
            render_kpi(a2, "Detected Scale", parsed["detected_size"])
            total_est = sum(parsed["estimates"].values())
            render_kpi(a3, "Estimated Annual Spend", f"{total_est:,.0f} m.u./yr")

            p_left, p_right = st.columns([1.1, 1.2])
            with p_left:
                st.markdown("#### Parsed Spending Estimates")
                est_rows = [
                    {
                        "Category": get_display_label(f),
                        "Estimate (m.u./yr)": int(parsed["estimates"][f]),
                        "Share (%)": round(parsed["estimates"][f] / total_est * 100.0, 1) if total_est > 0 else 0.0,
                    }
                    for f in features
                ]
                est_df = pd.DataFrame(est_rows)
                st.dataframe(est_df, hide_index=True, use_container_width=True)
                if parsed["matched_signals"]:
                    with st.expander("Signals extracted from text"):
                        for sig in parsed["matched_signals"]:
                            st.write(f"- {sig}")

                def _load_into_manual():
                    s_maxes = {f: _slider_max_for(data, f) for f in features}
                    set_input_values(features, parsed["estimates"], s_maxes, clear_prediction=False)
                    st.session_state["last_prediction"] = {
                        "cluster": expl["cluster"],
                        "values": dict(parsed["estimates"]),
                        "explanation": expl,
                    }
                    st.session_state["nav_section"] = "Customer Segmentation"

                st.button("Open Estimates in Customer Segmentation", on_click=_load_into_manual, use_container_width=True)

            with p_right:
                st.markdown("#### Key Spending Drivers")
                if expl["drivers_toward"]:
                    st.markdown(f"**Top drivers pushing into Cluster {cid}:**")
                    for drv in expl["drivers_toward"][:3]:
                        st.write(
                            f"- **{drv['label']}**: {drv['raw_spend']:,.0f} m.u./yr "
                            f"(z-score `{drv['customer_scaled']:+.2f}`, pull `+{drv['pull_score']:.2f}`)"
                        )
                if expl["drivers_against"]:
                    st.markdown(f"**Counter-signals leaning toward Cluster {expl['nearest_other_cluster']}:**")
                    for drv in expl["drivers_against"][:2]:
                        st.write(
                            f"- **{drv['label']}**: {drv['raw_spend']:,.0f} m.u./yr "
                            f"(z-score `{drv['customer_scaled']:+.2f}`, pull `{drv['pull_score']:.2f}`)"
                        )

            st.markdown("#### Distance & Boundary Score")
            render_distance_diagnostics(expl, profiles)

            st.markdown("#### Feature Contribution Chart")
            c_left, c_right = st.columns(2)
            with c_left:
                fig_a1 = plot_scaled_feature_comparison(expl, profiles)
                st.pyplot(fig_a1)
                plt.close(fig_a1)
            with c_right:
                fig_a2 = plot_feature_pull_chart(expl)
                st.pyplot(fig_a2)
                plt.close(fig_a2)

            st.markdown("#### Tailored B2B Recommendations")
            rec_cols = st.columns(len(recs))
            for rcol, rec in zip(rec_cols, recs):
                rcol.markdown(
                    f'<div class="rec-card">'
                    f'<div class="kpi-label">{rec["type"]}</div>'
                    f'<div style="font-weight:700; color:#0f172a; margin-bottom:0.25rem;">{rec["title"]}</div>'
                    f'<div style="font-size:0.88rem; color:#334155;">{rec["detail"]}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

            st.markdown("#### What-If Counterfactual Helper")
            render_what_if_section(what_if, profiles)

            with st.expander("Inspect Structured JSON Tool-Calling Trace"):
                st.code(json.dumps(agent_res["tool_trace"], indent=2), language="json")

    # ------------------------------------------------------------------
    # D. Segment Insights
    # ------------------------------------------------------------------
    elif section == "Segment Insights":
        st.subheader("Segment Insights")
        st.markdown(
            '<p class="section-note">'
            "Compare customer counts, average category spending, and descriptive Channel/Region breakdowns across segments."
            "</p>",
            unsafe_allow_html=True,
        )

        summary_rows = []
        for cid, info in sorted(profiles.items(), key=lambda item: int(item[0])):
            summary_rows.append(
                {
                    "Cluster": int(cid),
                    "Segment": friendly_segment_text(info["name"]),
                    "Customers": int(info["count"]),
                    "Share (%)": float(info["percentage"]),
                    **{get_display_label(f): round(float(info["mean_spending"][f]), 0) for f in features},
                }
            )
        st.markdown("#### Segment Summary & Average Spending by Category")
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)

        mean_compare = pd.DataFrame(
            {
                f"C{cid}: {friendly_segment_text(info['name'])}": [float(info["mean_spending"][f]) for f in features]
                for cid, info in sorted(profiles.items(), key=lambda item: int(item[0]))
            },
            index=[get_display_label(f) for f in features],
        )
        st.bar_chart(mean_compare, stack=False, y_label="Average Annual Spending (m.u./year)")

        col_ch, col_reg = st.columns(2)
        with col_ch:
            st.markdown("#### Channel Distribution by Segment")
            ch_df = pd.DataFrame(
                {
                    f"C{cid}": info["channels"]
                    for cid, info in sorted(profiles.items(), key=lambda item: int(item[0]))
                }
            ).T
            st.bar_chart(ch_df, stack=True, y_label="Customers")
            st.dataframe(ch_df, use_container_width=True)
        with col_reg:
            st.markdown("#### Region Distribution by Segment")
            reg_df = pd.DataFrame(
                {
                    f"C{cid}": info["regions"]
                    for cid, info in sorted(profiles.items(), key=lambda item: int(item[0]))
                }
            ).T
            st.bar_chart(reg_df, stack=True, y_label="Customers")
            st.dataframe(reg_df, use_container_width=True)

        st.markdown("#### Detailed Segment Recommendations")
        for cid, info in sorted(profiles.items(), key=lambda item: int(item[0])):
            offers_str = " · ".join(friendly_segment_text(o) for o in info.get("offers", []))
            st.markdown(
                f'<div class="segment-card">'
                f'<div class="segment-title">Cluster {cid}: {friendly_segment_text(info["name"])} '
                f'— {info["count"]} customers ({info["percentage"]}%)</div>'
                f'<div><strong>Profile:</strong> {friendly_segment_text(info["characteristics"])}</div>'
                f'<div style="margin-top:0.35rem;"><strong>Strategy:</strong> {friendly_segment_text(info["strategy"])}</div>'
                f'<div style="margin-top:0.35rem;"><strong>Suggested offers:</strong> {offers_str}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    # ------------------------------------------------------------------
    # E. Model Performance (Upgraded with GMM & RobustScaler Benchmark)
    # ------------------------------------------------------------------
    elif section == "Model Performance":
        st.subheader("Model Performance & Selection")
        st.markdown(
            '<p class="section-note">'
            "Quantitative evaluation across K-Means, Gaussian Mixture Models (GMM), Agglomerative Clustering (Ward), "
            "and DBSCAN, plus a live StandardScaler vs RobustScaler benchmark."
            "</p>",
            unsafe_allow_html=True,
        )

        k_col, alg_col, seed_col = st.columns(3)
        render_kpi(k_col, "Selected K", f"K = {selected_k}")
        render_kpi(alg_col, "Deployed Model", "K-Means (StandardScaler)")
        render_kpi(
            seed_col,
            "Random Seed / n_init",
            f"{feature_config.get('random_state', 42)} / {feature_config.get('n_init', 20)}",
        )

        k_reason = feature_config.get("k_selection_reason", "")
        if k_reason:
            st.markdown(f"**Why K = {selected_k} was selected:** {k_reason}")

        # Interactive Model & Scaler Benchmark Module
        st.markdown("---")
        st.markdown("#### Interactive Benchmark: K-Means vs GMM vs Agglomerative (`StandardScaler` vs `RobustScaler`)")
        st.caption(
            "Read-only benchmark evaluated on the same `log1p`-transformed dataset. "
            "Never modifies or refits the deployed inference artifacts."
        )

        bench_df = get_benchmark_table(
            data[features].to_json(orient="split"),
            tuple(features),
        )
        bench_k = int(
            st.selectbox(
                "View benchmark for K =",
                options=[2, 3, 4],
                index=0,
                key="bench_k_select",
            )
        )
        bench_sub = bench_df[bench_df["K"] == bench_k].copy()
        summary = summarize_best_benchmark(bench_df, target_k=bench_k)

        bk1, bk2, bk3 = st.columns(3)
        render_kpi(
            bk1,
            f"Best Silhouette (K={bench_k})",
            f"{summary['best_silhouette']['score']:.4f}",
            f"{summary['best_silhouette']['model']} + {summary['best_silhouette']['scaler']}",
        )
        render_kpi(
            bk2,
            f"Best Davies-Bouldin (K={bench_k})",
            f"{summary['best_davies_bouldin']['score']:.4f}",
            f"{summary['best_davies_bouldin']['model']} + {summary['best_davies_bouldin']['scaler']}",
        )
        render_kpi(
            bk3,
            "Deployed Production Choice",
            f"K-Means (K={selected_k})",
            "StandardScaler · Full coverage · .predict()",
        )

        bc1, bc2 = st.columns(2)
        with bc1:
            fig_sil = plot_benchmark_metric(
                bench_sub, "Silhouette", f"Silhouette Score (K={bench_k}, Higher Better)", "Silhouette"
            )
            st.pyplot(fig_sil)
            plt.close(fig_sil)
        with bc2:
            fig_db = plot_benchmark_metric(
                bench_sub, "Davies_Bouldin", f"Davies-Bouldin Index (K={bench_k}, Lower Better)", "Davies-Bouldin"
            )
            st.pyplot(fig_db)
            plt.close(fig_db)

        st.dataframe(bench_sub.sort_values(["Silhouette"], ascending=False), hide_index=True, use_container_width=True)
        with st.expander("View full benchmark table (K = 2, 3, 4)"):
            st.dataframe(bench_df, hide_index=True, use_container_width=True)

        st.markdown("---")
        # K-search plots from training run
        st.markdown("#### K-Means Evaluation Curves (K = 2 to 8)")
        p1, p2 = st.columns(2)
        inertia_fig = FIGURES_DIR / "k_inertia.png"
        sil_fig = FIGURES_DIR / "k_silhouette.png"
        db_fig = FIGURES_DIR / "k_davies_bouldin.png"
        if inertia_fig.exists():
            p1.image(str(inertia_fig), use_container_width=True)
        else:
            p1.warning("Elbow chart not found. Run `python src/train.py`.")
        if sil_fig.exists():
            p2.image(str(sil_fig), use_container_width=True)
        else:
            p2.warning("Silhouette chart not found. Run `python src/train.py`.")

        if db_fig.exists():
            st.image(str(db_fig), width=620)

        k_search_path = REPORTS_DIR / "k_search.csv"
        if k_search_path.exists():
            st.markdown("#### K-Means Search Metrics Table")
            st.dataframe(load_csv_cached(str(k_search_path)), hide_index=True, use_container_width=True)

        # Saved Model comparison table (includes DBSCAN)
        st.markdown("#### Saved Training Comparison (Including DBSCAN)")
        comp_path = REPORTS_DIR / "model_comparison.csv"
        if comp_path.exists():
            comp_df = load_csv_cached(str(comp_path))
            st.dataframe(comp_df, hide_index=True, use_container_width=True)
            st.caption(
                "Important: DBSCAN metrics are calculated on non-noise points only, so they are NOT directly "
                "comparable with K-Means, GMM, and Agglomerative metrics calculated across all 440 customers."
            )
        else:
            st.warning("Model comparison report not found. Run `python src/train.py`.")

        st.markdown("#### Why K-Means Is Selected for Deployment")
        st.markdown(
            "- Scores **all 440 customers** without leaving a large fraction unlabeled as noise.\n"
            "- Provides centroid-based profiles that are straightforward for business stakeholders to interpret.\n"
            "- Includes a built-in `.predict()` method so new wholesale customers can be assigned consistently "
            "using the saved `scaler.pkl` and `kmeans_model.pkl`.\n"
            "- Supports exact distance-to-centroid diagnostics and counterfactual What-If explanations."
        )

        st.markdown("#### Limitations")
        st.markdown(
            "- **Single historical snapshot:** The dataset covers 440 customers from one distributor without dates, "
            "order frequency, or profit margins.\n"
            "- **Overlapping segments:** A modest silhouette score means wholesale buying habits blend smoothly rather "
            "than forming sharply isolated groups — the highest silhouette score alone does not guarantee perfect business separation.\n"
            "- **Forced assignment:** K-Means assigns every input to a cluster, even extreme or unusual spending profiles.\n"
            "- **No calibrated probabilities:** Cluster membership distance is not a true confidence percentage (use the GMM expander for soft probabilities).\n"
            "- **Artifact version sensitivity:** Saved joblib/pickle files depend on the installed `scikit-learn` version."
        )

    # ------------------------------------------------------------------
    # F. Dataset Explorer
    # ------------------------------------------------------------------
    elif section == "Dataset Explorer":
        st.subheader("Dataset Explorer")
        st.markdown(
            '<p class="section-note">'
            "Inspect, filter, and download the segmented customer dataset."
            "</p>",
            unsafe_allow_html=True,
        )

        f1, f2 = st.columns(2)
        cluster_options = sorted(int(c) for c in data["Cluster"].unique())
        selected_clusters = f1.multiselect(
            "Filter by Cluster",
            options=cluster_options,
            default=cluster_options,
            format_func=lambda cid: f"Cluster {cid}: {friendly_segment_text(profiles.get(str(cid), {}).get('name', ''))}",
        )
        channel_options = sorted(data["Channel_Name"].unique().tolist())
        selected_channels = f2.multiselect(
            "Filter by Channel",
            options=channel_options,
            default=channel_options,
        )

        filtered = data[
            data["Cluster"].isin(selected_clusters)
            & data["Channel_Name"].isin(selected_channels)
        ].copy()

        st.markdown(f"Showing **{len(filtered):,}** of **{len(data):,}** customers.")
        display_df = filtered.copy()
        display_df["Segment"] = display_df["Segment_Display"]
        display_cols = ["Cluster", "Segment", "Channel_Name", "Region_Name", "Total_Spending"] + features
        display_cols = [c for c in display_cols if c in display_df.columns]
        st.dataframe(
            display_df[display_cols].rename(columns=DISPLAY_LABELS),
            hide_index=True,
            use_container_width=True,
        )

        export_cols = [c for c in filtered.columns if c != "Segment_Display"]
        dl_col1, dl_col2, _ = st.columns([1.4, 1.4, 3.0])
        dl_col1.download_button(
            label="Download Filtered CSV",
            data=filtered[export_cols].to_csv(index=False).encode("utf-8"),
            file_name="segmented_customers_filtered.csv",
            mime="text/csv",
            use_container_width=True,
        )
        dl_col2.download_button(
            label="Download Full Segmented CSV",
            data=data[export_cols].to_csv(index=False).encode("utf-8"),
            file_name="segmented_customers.csv",
            mime="text/csv",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
