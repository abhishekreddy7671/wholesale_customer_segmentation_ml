# Portfolio & Interview Guide — Wholesale Customer Segmentation Engine

---

## Three Accurate Resume Bullet Points

1. Built an end-to-end unsupervised customer segmentation pipeline on 440 wholesale accounts (UCI dataset) using `log1p` transformation, `StandardScaler`, and K-Means (`K=2`, `n_init=20`, `random_state=42`, silhouette `0.2903`), with explicit data validation and data-driven cluster profiling.
2. Benchmarked K-Means, Agglomerative Clustering (Ward linkage), and DBSCAN across parameter grids using silhouette, Davies-Bouldin, and noise percentage, transparently documenting why DBSCAN's non-noise metrics (`36.4%` noise excluded) are not directly comparable with all-customer scores.
3. Deployed an interactive Streamlit analytics dashboard with shared preprocessing (`src/preprocessing.py`), segment prediction, example presets, reset controls, dataset explorer/CSV export, and an automated `pytest` suite covering validation, preprocessing consistency, and UI flows.

---

## Two-Minute Project Explanation

> "I built a Wholesale Customer Segmentation Engine using the UCI Wholesale Customers dataset, which tracks annual spending from 440 accounts across six product categories: Fresh, Milk, Grocery, Frozen, Detergents_Paper, and Delicassen. Because there are no target labels, I framed this as an unsupervised clustering problem.
>
> First, I built a reusable validation and preprocessing module in `src/preprocessing.py` that checks schema, exact column names, numeric types, missing/infinite/negative values, and valid `Channel`/`Region` codes. I deliberately excluded `Channel` and `Region` from clustering because they are categorical codes — I only used them afterward to describe the segments.
>
> During EDA, I saw strong right skew and 108 rows flagged as IQR outliers. Rather than deleting real high-value wholesale buyers, I applied `log1p` transformation to reduce skewness and then `StandardScaler` so all six categories had equal weight in Euclidean distance.
>
> I evaluated K-Means from `K=2` to `8` using inertia, silhouette score, Davies-Bouldin index, and cluster balance. `K=2` achieved the highest silhouette score (`0.2903`) with balanced sizes (`252` and `188` accounts). That modest score tells us the groups overlap rather than form strictly separated islands, and I explained that honestly instead of overselling it.
>
> I compared K-Means against Agglomerative Clustering (Ward) and a DBSCAN grid search. K-Means scored higher than Ward on the full dataset (`0.2903` vs `0.2585`), labeled all 440 customers with zero noise, and includes a built-in `.predict()` method for scoring new customers.
>
> One segment (57.3%) spends more heavily relative to the average on Frozen (`1.21x`) and Fresh (`1.16x`); the other (42.7%) spends much more on Detergents_Paper (`2.11x`), Grocery (`1.85x`), and Milk (`1.79x`). Rather than assuming business identities like 'hotels' or 'supermarkets', the profiler names segments strictly from spending patterns. Finally, I wrapped the trained artifacts in a clean Streamlit dashboard backed by automated `pytest` tests ensuring training and prediction stay consistent."

---

## Fifteen Interview Questions & Simple Answers

1. **Why is this an unsupervised learning problem?**
   Because there is no ground-truth "segment" column to predict — we discover natural spending groups directly from the six numeric features.

2. **Why did you exclude `Channel` and `Region` from clustering?**
   They are categorical codes (like `1, 2, 3`), not continuous spending amounts. Putting them into Euclidean distance treats arbitrary IDs as meaningful quantities and just reproduces the existing channel label instead of discovering spending behavior. I use them only afterward for descriptive profiling.

3. **Why did you apply `np.log1p` before scaling?**
   Wholesale spending is heavily right-skewed — a few giant buyers spend over `90,000 m.u.` while medians are much smaller. `log1p(x)` (`log(1+x)`) compresses extreme values so they do not dominate cluster centers, and it safely handles `0`.

4. **Why is `StandardScaler` necessary for K-Means?**
   K-Means uses Euclidean distance. Without scaling, `Fresh` (mean ~`12,000`) would dominate distance calculations over `Delicassen` (mean ~`1,525`). `StandardScaler` sets every feature to mean `0` and std `1`.

5. **Why didn't you delete the 108 IQR outliers?**
   In B2B wholesale data, high spending outliers are plausibly genuine, high-value customers — deleting them would hide important accounts and bias our model. Instead, I kept them and used `log1p` to dampen their extreme pull.

6. **How does K-Means work step by step?**
   It chooses `K` starting centroids, assigns every customer to its nearest centroid, recomputes each centroid as the mean of its assigned points, and repeats until assignments stop changing (or max iterations is reached).

7. **Why did you set `n_init=20` and `random_state=42`?**
   K-Means results depend on random starting centroids. `n_init=20` runs 20 independent starts and keeps the lowest-inertia solution; `random_state=42` makes results reproducible across runs.

8. **What is inertia and what does the Elbow Method look for?**
   Inertia is the total squared distance from each point to its assigned centroid. It always decreases as `K` increases. The Elbow Method looks for a "bend" where extra clusters stop reducing inertia significantly. In this dataset, the curve declines smoothly with no sharp kink.

9. **Why did you pick `K=2`, and is a silhouette score of `0.2903` good?**
   `K=2` had the highest silhouette (`0.2903`), strong Davies-Bouldin (`1.3515`, almost tied with `K=3` at `1.3482`), and balanced clusters (`252` vs `188`). A silhouette of `0.29` is modest — it honestly reflects overlapping wholesale purchasing behavior rather than sharply separated clusters.

10. **What does the Davies-Bouldin score measure?**
    It measures the ratio of within-cluster spread to between-cluster separation. **Lower is better** (closer to `0` means tighter, better-separated clusters).

11. **Why didn't you deploy DBSCAN even though its Davies-Bouldin score (`0.8102`) looks lower?**
    That score excludes `36.4%` of customers marked as noise (`-1`). Metrics calculated on a subset of dense points are **not directly comparable** to K-Means and Agglomerative scores computed across all 440 customers. Also, DBSCAN has no built-in `.predict()` method for assigning new customers.

12. **How do you prevent training-serving skew between training and the Streamlit app?**
    Both `src/train.py` and `app.py` import the exact same feature list, validation, and `transform_features()` function from `src/preprocessing.py`. The app loads the saved `scaler.pkl`, `kmeans_model.pkl`, and `feature_config.json` — it never fits a new scaler on a single customer and never retrains on startup.

13. **Why don't you call Segment 0 "Hotels & Restaurants" and Segment 1 "Supermarkets"?**
    Even though Segment 0 is mostly Horeca (`244/252`), Segment 1 still contains `54` Horeca customers alongside `134` Retail accounts. The spending data alone cannot confirm exact business type, so descriptive spending names like *"Frozen and Fresh Buyers"* are more accurate.

14. **Why doesn't your app display a "95% confidence score" for predictions?**
    Standard K-Means only assigns a customer to the nearest centroid using Euclidean distance — it does not output calibrated class probabilities. Showing fake confidence percentages would mislead business users.

15. **How would you measure real business value after deploying this project?**
    Partner with the sales team to run controlled A/B tests — send targeted bundle offers (e.g., Grocery + Detergent bundles for Segment 1, Fresh + Frozen packs for Segment 0) and track actual conversion rate, average order value, margin, and retention compared to a control group.
