# Wholesale Customer Segmentation Engine

An end-to-end, reproducible B2B customer segmentation project built with Python, scikit-learn, and Streamlit. It segments 440 wholesale customers based on their annual spending patterns, compares three clustering algorithms honestly, and provides an interactive business analytics dashboard to classify new customers.

---

## Problem Statement

A wholesale distributor serves hundreds of business accounts with very different purchasing mixes across six product categories. Treating every account with the same sales pitch and discount structure wastes effort and misses cross-sell opportunities. Because there are no predefined customer segment labels in the dataset, this is an **unsupervised machine learning** problem.

## Business Objective

1. Group wholesale customers into **interpretable, spending-based segments** using annual spending across six categories.
2. Compare **K-Means**, **Agglomerative Clustering (Ward linkage)**, and **DBSCAN** transparently on the same transformed dataset.
3. Deploy the selected model in a clean **Streamlit dashboard** that assigns new customers consistently and suggests practical sales strategies and product offers to test.

> **Note:** All segment names describe observed **spending patterns** (e.g., *"Detergents, Grocery and Milk Buyers"*), not assumed business identities (like hotels or supermarkets). Suggested offers are hypotheses to test with the sales team, not proven revenue results.

---

## Dataset Source & Attribution

- **Source:** Cardoso, M. (2013). *Wholesale customers* [Dataset]. UCI Machine Learning Repository.
- **DOI:** https://doi.org/10.24432/C5030X
- **License:** CC BY 4.0
- **Size:** 440 records, 8 columns, 0 missing values, 0 duplicate rows, 0 negative/infinite values.

| Column | Role | Description |
|---|---|---|
| `Fresh` | Clustering feature | Annual spending on fresh products (`m.u.`) |
| `Milk` | Clustering feature | Annual spending on milk & dairy (`m.u.`) |
| `Grocery` | Clustering feature | Annual spending on grocery staples (`m.u.`) |
| `Frozen` | Clustering feature | Annual spending on frozen goods (`m.u.`) |
| `Detergents_Paper` | Clustering feature | Annual spending on detergents and paper (`m.u.`) |
| `Delicassen` | Clustering feature | Annual spending on delicatessen (`m.u.`) |
| `Channel` | Profiling only | `1` = Horeca (hotel/restaurant/cafe), `2` = Retail |
| `Region` | Profiling only | `1` = Lisbon, `2` = Oporto, `3` = Other |

> `Channel` and `Region` are categorical codes — **not** continuous features. They are excluded from clustering and used strictly for descriptive segment profiling.

---

## Technology Stack

- **Data & Math:** `pandas`, `numpy`, `scipy`
- **Machine Learning:** `scikit-learn` (`KMeans`, `AgglomerativeClustering`, `DBSCAN`, `StandardScaler`), `joblib`
- **Visualization:** `matplotlib`, `seaborn`
- **Dashboard:** `streamlit`
- **Notebook & Testing:** `notebook` (Jupyter), `pytest`

---

## Complete Feature List

### Data and Training Features
- Validates exact required columns, data types, row count, missing values, infinite values, negative spending, Channel codes, Region codes, duplicate rows, and IQR outliers.
- Keeps all valid customers, including high-spending IQR outliers, and uses `log1p` to reduce their extreme influence.
- Uses a fixed feature order: `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen`.
- Excludes `Channel` and `Region` from model training and uses them only for descriptive segment analysis.
- Fits `StandardScaler` after `log1p` so every category contributes consistently to Euclidean distance.
- Evaluates K-Means for `K=2` through `K=8`, with inertia, silhouette, Davies-Bouldin, and cluster-size measurements.
- Compares K-Means, Agglomerative Clustering (Ward), and DBSCAN using the same transformed data.
- Generates data-driven cluster names and unique descriptions without assuming unverified business identities.
- Generates segmented CSVs, model artifacts, JSON profiles, metrics tables, and reusable EDA/model-selection figures.

### Streamlit Dashboard Features
- **Dashboard Overview:** customer KPIs, segment distribution, and average spending by product category.
- **Customer Segmentation:** six synchronized number-box/slider inputs, preset profiles, reset controls, live spend share, and segment prediction.
- **Explainability:** centroid distances, boundary-fit classification, relative proximity indicators, exact feature-level squared-distance contributions, and customer-versus-segment charts.
- **What-If Analysis:** combined minimum-change counterfactual and ranked single-category changes that are verified against the deployed model.
- **GMM Comparison:** optional read-only Gaussian Mixture Model soft-probability preview for the current customer.
- **ML Agent:** local plain-English customer-description parser, structured JSON tool trace, spending estimates, segment assignment, feature drivers, What-If options, and tailored B2B recommendations.
- **Segment Insights:** segment averages, Channel and Region distributions, and data-generated sales strategies/offers.
- **Model Performance:** live K-Means/GMM/Agglomerative benchmark across `K=2,3,4` and `StandardScaler`/`RobustScaler`, K-selection curves, saved metrics, and deployment rationale.
- **Dataset Explorer:** Cluster and Channel filters, segmented table, filtered CSV download, and full processed CSV download.
- **Safety messaging:** invalid-input checks, artifact compatibility warnings, training-range warnings, and explicit notes that affinity percentages are not calibrated probabilities.

### Local ML Agent Features
- Parses business archetypes such as cafe/bakery, restaurant/hospitality, supermarket/retail, deli/specialty food, and cleaning/supplies.
- Reads relative phrases such as “lots of,” “very little,” “heavy,” and “almost no,” plus explicit values such as `18k` or `15,000`.
- Uses dataset quantiles and detected business size to produce grounded spending estimates.
- Exposes standard JSON function-calling schemas for estimation, segment prediction, and What-If analysis.
- Runs entirely locally and requires no API key or external model service.

---

## Project Architecture

```text
data/raw/wholesale_customers.csv
               │
               ▼
  Data Validation (src/preprocessing.py)
  - exact columns, whitespace, 440 rows
  - numeric, finite, non-negative spending
  - valid Channel/Region codes, duplicate & outlier report
               │
               ▼
  Fixed-Order Feature Matrix (6 spending features)
  [Fresh, Milk, Grocery, Frozen, Detergents_Paper, Delicassen]
               │
               ▼
  log1p Transformation  ──►  StandardScaler
               │
               ├──► Model Evaluation (K-Means K=2..8, Ward, DBSCAN)
               │
               ▼
  Final K-Means Model (K=2, n_init=20, random_state=42)
               │
               ├──► models/ (kmeans_model.pkl, scaler.pkl,
               │             cluster_profiles.json, feature_config.json)
               ├──► data/processed/segmented_customers.csv
               └──► reports/ (figures/, k_search.csv, dbscan_search.csv,
                              model_comparison.csv, cluster_summary.csv)
                                       │
                                       ▼
                        Streamlit App (app.py)
             reuses src/preprocessing.py for exact consistency
```

---

## Folder Structure

```text
Wholesale_Customer_Segmentation/
│
├── app.py                          # Interactive Streamlit dashboard
├── requirements.txt                # Tested compatible dependencies
├── README.md                       # Project documentation
├── how to run.md                   # Setup, launch, test and troubleshooting guide
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── wholesale_customers.csv # Untouched original dataset
│   └── processed/
│       └── segmented_customers.csv # Customers with cluster & segment labels
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # Shared validation, scaling, artifact loading & prediction
│   ├── train.py                    # End-to-end training, profiling & report generation
│   ├── explainability.py           # Centroid distances, boundary fit & feature drivers
│   ├── model_benchmark.py          # Read-only GMM/K-Means/Agglomerative/scaler benchmarks
│   └── agent_tools.py              # NL parsing, JSON tool schemas, What-If & recommendations
│
├── notebooks/
│   └── 01_eda.ipynb                # Executed, beginner-friendly EDA & modeling notebook
│
├── models/
│   ├── kmeans_model.pkl            # Trained K-Means model (joblib)
│   ├── scaler.pkl                  # Fitted StandardScaler on log1p data (joblib)
│   ├── cluster_profiles.json       # Data-driven names, stats, strategies & offers
│   └── feature_config.json         # Feature order, transform, K, seed & library versions
│
├── reports/
│   ├── figures/                    # 5 EDA charts + 3 K-selection charts
│   ├── k_search.csv                # K-Means metrics for K=2..8
│   ├── dbscan_search.csv           # DBSCAN parameter grid evaluation
│   ├── model_comparison.csv        # K-Means vs Agglomerative vs DBSCAN
│   ├── cluster_summary.csv         # Segment averages, channels & regions
│   └── interview_guide.md          # Resume bullets, 2-min pitch & 15 Q&As
│
└── tests/
    ├── test_prediction.py          # Data validation, artifacts & prediction consistency
    └── test_upgrades.py           # Explainability, ML Agent, benchmark & Streamlit UI tests
```

---

## Setup, Training & Launch Instructions

Requires Python 3.12+ (tested on Python 3.14.7).

### 1. Install dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run training pipeline (regenerates artifacts, CSVs & charts)
```bash
python src/train.py
```

### 3. Run automated tests
```bash
pytest -v
```

### 4. Launch the Streamlit dashboard
```bash
streamlit run app.py
```

### 5. Open the EDA notebook *(optional)*
```bash
jupyter notebook notebooks/01_eda.ipynb
```

---

## Testing Coverage

Run the complete suite with:

```bash
python -m pytest tests -v
```

The tests verify:
- Dataset row count, exact feature order, column names, missing values, finite values, negative values, and valid Channel/Region codes.
- Shared preprocessing consistency between fresh fitting and the saved scaler.
- Saved model, scaler, profile, and feature-configuration loading.
- Single-customer predictions with shuffled key order and consistency with batch model predictions.
- Saved CSV cluster labels versus live model predictions.
- Negative, NaN, infinite, missing, boolean, and non-numeric customer input handling.
- Centroid-distance explainability and exact feature-contribution identity.
- GMM soft-probability preview and StandardScaler/RobustScaler model benchmark behavior.
- Natural-language parsing, explicit monetary values, archetypes, and end-to-end ML Agent tool traces.
- Verified combined and single-feature What-If segment flips.
- Streamlit page rendering and upgraded UI flows.

---

## Component API Summary

| Module / Function | Responsibility |
|---|---|
| `src.preprocessing.load_and_validate_data()` | Loads and validates the raw dataset. |
| `src.preprocessing.fit_transform_features()` | Fits `log1p` + `StandardScaler` for training. |
| `src.preprocessing.transform_features()` | Applies the saved scaler consistently for predictions. |
| `src.preprocessing.validate_customer_input()` | Validates one customer across all six spending fields. |
| `src.preprocessing.load_artifacts()` | Loads model, scaler, profiles, and feature configuration. |
| `src.train.train_pipeline()` | Evaluates, trains, profiles, and exports all artifacts/reports. |
| `src.explainability.predict_customer()` | Predicts a cluster and calculates centroid distances and boundary fit. |
| `src.explainability.explain_prediction()` | Calculates exact per-feature distance-pull contributions. |
| `src.model_benchmark.run_model_scaler_benchmark()` | Benchmarks K-Means, GMM, and Ward across scalers and K values. |
| `src.agent_tools.parse_customer_description()` | Converts plain-English text into spending estimates. |
| `src.agent_tools.compute_what_if_flip()` | Finds combined and single-feature counterfactual segment changes. |
| `src.agent_tools.run_agent_workflow()` | Executes the complete local structured-tool workflow. |

---

## Key EDA Findings

- **Data quality:** 440 customers, 0 missing values, 0 infinite/negative values, 0 duplicate rows.
- **Channel mix (profiling only):** 298 **Horeca** (67.7%) and 142 **Retail** (32.3%).
- **Region mix (profiling only):** 316 **Other** (71.8%), 77 **Lisbon** (17.5%), and 47 **Oporto** (10.7%).
- **Average annual spending:** `Fresh` (12,000 m.u.), `Grocery` (7,951 m.u.), `Milk` (5,796 m.u.), `Frozen` (3,072 m.u.), `Detergents_Paper` (2,881 m.u.), `Delicassen` (1,525 m.u.).
- **Right skew & outliers:** IQR flags **108 of 440 customers (24.5%)** in at least one category (`Fresh`: 20, `Milk`: 28, `Grocery`: 24, `Frozen`: 43, `Detergents_Paper`: 30, `Delicassen`: 27). They are kept as genuine large accounts, and `np.log1p` compresses extreme values before scaling.
- **Strongest correlations:** `Grocery` & `Detergents_Paper` (`r = 0.92`), `Grocery` & `Milk` (`r = 0.73`), and `Milk` & `Detergents_Paper` (`r = 0.66`). `Fresh` vs `Grocery` shows near-zero linear correlation (`r ≈ -0.01`).

---

## Actual Evaluation Metrics

### K-Means Search (`K = 2` to `8`, `random_state=42`, `n_init=20`)

| K | Inertia | Silhouette *(higher better)* | Davies-Bouldin *(lower better)* | Min Cluster Size | Max Cluster Size |
|---:|---:|---:|---:|---:|---:|
| **2** | **1844.064** | **0.2903** | **1.3515** | **188** | **252** |
| 3 | 1553.413 | 0.2583 | 1.3482 | 83 | 212 |
| 4 | 1386.863 | 0.1885 | 1.5408 | 61 | 132 |
| 5 | 1266.149 | 0.1916 | 1.4843 | 54 | 100 |
| 6 | 1174.536 | 0.1953 | 1.4135 | 15 | 110 |
| 7 | 1086.359 | 0.1958 | 1.3919 | 20 | 118 |
| 8 | 1024.047 | 0.1915 | 1.3855 | 12 | 107 |

**Why `K = 2` was selected:**
- Highest silhouette score (`0.2903`) and balanced segment sizes (`252` vs `188`).
- Davies-Bouldin (`1.3515`) is virtually tied with the best viable value (`K = 3` at `1.3482`).
- The elbow curve decreases smoothly without a sharp kink, meaning wholesale spending blends smoothly rather than separating into isolated islands. `K = 4`–`8` drop silhouette markedly (`0.189`–`0.196`) and introduce small segments (down to 12–20 accounts).

*(We do not claim the highest silhouette score automatically proves the best business segmentation — `K = 3` is a reasonable alternative if the sales team wants finer tiers.)*

### Model Comparison

| Model | Clusters | Silhouette | Davies-Bouldin | Noise % | New-Customer Prediction |
|---|---:|---:|---:|---:|---|
| **K-Means (`K=2`)** | 2 | **0.2903** | 1.3515 | **0.0%** | **Yes (built-in `predict`)** |
| Agglomerative (Ward, `K=2`) | 2 | 0.2585 | 1.6004 | 0.0% | No built-in `predict` |
| DBSCAN (`eps=0.9, min_samples=5`) | 3 | 0.2741* | 0.8102* | 36.4% | No built-in `predict` |

\* **Important comparability note:** DBSCAN metrics exclude **36.4%** of customers labeled as noise (`-1`), so its silhouette and Davies-Bouldin scores are **NOT directly comparable** with K-Means and Agglomerative scores computed across all 440 customers. Full grid results are saved in `reports/dbscan_search.csv`.

**Why K-Means is deployed:** It labels all 440 customers with zero noise drops, achieves higher silhouette and lower Davies-Bouldin than Agglomerative (Ward) on the full dataset, provides straightforward centroid profiles, and includes a built-in `.predict()` method so the dashboard scores new customers cleanly with the saved scaler.

---

## Cluster Profiles & Business Recommendations

| Cluster | Segment Name | Customers | Avg Total Spend (`m.u.`) | Top Relative Categories (vs Dataset Avg) | Channel Split *(descriptive)* |
|---:|---|---:|---:|---|---|
| **0** | **Frozen and Fresh Buyers** | 252 (57.3%) | 24,529 (`0.74x`) | `Frozen` (`1.21x`), `Fresh` (`1.16x`) | 244 Horeca, 8 Retail |
| **1** | **Detergents, Grocery and Milk Buyers** | 188 (42.7%) | 44,884 (`1.35x`) | `Detergents_Paper` (`2.11x`), `Grocery` (`1.85x`), `Milk` (`1.79x`), `Delicassen` (`1.43x`) | 54 Horeca, 134 Retail |

- **Cluster 0 — Frozen and Fresh Buyers:**
  - *Means:* Fresh `13,973`, Frozen `3,706`, Grocery `2,919`, Milk `2,402`, Delicassen `1,038`, Detergents_Paper `492`.
  - *Strategy:* Highlight cold-storage consistency, case-pack savings, and paired fresh-and-frozen orders. Test low-risk cross-sell offers in Detergents (`0.17x` avg) to expand basket breadth.
  - *Suggested offers:* Fresh and frozen combo pack, bulk frozen case-tier pricing, trial starter pack for Detergents.
- **Cluster 1 — Detergents, Grocery and Milk Buyers:**
  - *Means:* Grocery `14,697`, Milk `10,346`, Fresh `9,356`, Detergents_Paper `6,085`, Frozen `2,223`, Delicassen `2,177`.
  - *Strategy:* Emphasize recurring consumables subscriptions and bundle non-food supplies with high-frequency orders. Test low-risk cross-sell offers in Frozen (`0.72x` avg).
  - *Suggested offers:* Grocery and detergent bundle, bulk paper & cleaning subscription, trial starter pack for Frozen.

---

## Limitations

- **Single historical snapshot:** Covers 440 customers from one distributor with no dates, order frequency, retention history, or profit margins.
- **Overlapping segments:** A silhouette of `0.2903` reflects real overlap in wholesale buying behavior — borderline accounts sit between clusters.
- **Forced assignment:** K-Means assigns every input to the nearest centroid, even extreme outliers outside the training range (the dashboard warns users when this happens).
- **No calibrated probabilities:** Distance to a centroid is not a true confidence percentage.
- **Serialization compatibility:** Saved `joblib` pickle files depend on the `scikit-learn` version (`1.9.1` recorded in `models/feature_config.json`). Retrain if upgrading `scikit-learn`.

---

## Future Improvements

1. Add **recency, frequency, and margin data** (RFM-style features) if transaction logs become available.
2. Evaluate **cluster stability** via bootstrap resampling across multiple random seeds.
3. Experiment with **Gaussian Mixture Models (GMM)** for soft probabilistic memberships.
4. Run controlled **A/B tests** with the sales team to measure actual conversion and retention lift from proposed bundles.

---

## Portfolio & Interview Prep

See [reports/interview_guide.md](reports/interview_guide.md) for:
- 3 accurate resume bullet points
- A 2-minute project walkthrough script
- 15 beginner-friendly interview questions and answers
#   w h o l e s a l e _ c u s t o m e r _ s e g m e n t a t i o n _ m l  
 