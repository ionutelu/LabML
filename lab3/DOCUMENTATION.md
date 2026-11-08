# Lab 3 — Documentation

What we did for Lab 3, the decisions we made and why. Update this file whenever something changes.

- Requirements: [L3_english.md](L3_english.md)
- File overview and run order: [README.md](README.md)

---

## 1. Task

Reduce the cleaned Ames Housing dataset with **PCA**, cluster the houses with **k-means**, explain what the components and
the clusters mean, assign invented houses to clusters, and (bonus) compare the clusters with the six price classes of Lab 2.

## 2. Overall workflow

```
01_data_prep  →  02_pca (Task 1, 3)  →  03_kmeans (Task 2, final model)  →  04_cluster_profiles (Task 4, 5)  →  05_bonus_3d
```

Every transformation that learns something from the data (min/max or mean/std, principal axes, centroids) lives in **one
sklearn `Pipeline`**: `[log1p] → scaler → PCA → k-means` (`common.build_pipeline`). This is what makes Task 5 correct: a new
house goes through exactly the fitted transformations.

---

## 3. Data preparation (`01_data_prep.ipynb`)

| Step | Decision | Why |
|---|---|---|
| Starting point | Lab 2 **approach A** (`A_baseline.csv`) | Already has the "appropriate encoding": ordinal ratings → integers, nominal → one-hot (rare categories → `Other`), structural NaNs filled. Approach C's engineered features are sums/products of existing columns — redundant for PCA. |
| Outliers | 5 houses with `Gr Liv Area > 4000` removed → **2925 houses** | Min-max maps the maximum to 1 and would squeeze all other houses; k-means is sensitive to far-away points. No train/test split in unsupervised learning, so removed from the whole dataset. |
| Target | `PriceClass` and `SalePrice` kept **separately** | Must not shape the clusters; used only to describe them (Task 4, Bonus b). |
| Sale columns | `Mo Sold`, `Yr Sold`, `Sale Type_*`, `Sale Condition_*` dropped → **187 features** | They describe the transaction, not the house. `Mo Sold` would be pure high-variance noise after min-max. Invented houses have no sale date. |
| Missing values | `Lot Frontage` (490) → median of the neighbourhood; 7 single NaNs → most frequent value | PCA cannot handle NaN; street frontage depends strongly on the neighbourhood. No test set, so no leakage issue. |
| Log transform | `log1p` on `Lot Area`, `Lot Frontage`, `1st Flr SF`, `Gr Liv Area` | Rule: continuous, skew > 0.75 and < 5% zeros. Not on ratings/counts/dummies/years; not on zero-inflated areas (porches, 2nd floor, veneer), where the log would only create a "has/has not" gap. |

**Key fact used everywhere:** after min-max scaling, the **139 one-hot columns hold 84% of the total variance** (a 0/1
column has variance up to 0.25; a skewed area column scaled to [0, 1] has almost all houses near 0).

---

## 4. Task 1 — PCA (`02_pca.ipynb`)

Min-max scaling (main analysis):

| Variance kept | Components | Share of the 187 features |
|---|---|---|
| 98% | **107** | 57% |
| 95% | 77 | 41% |
| 90% | 55 | 29% |
| 80% | 33 | 18% |

- PC1 explains ≈ 14%, PC2 ≈ 9.5%, then the curve flattens: no dominant factor. The last percent is expensive
  (80% → 98% costs 74 extra components).
- The dropped directions are mainly linear dependencies (one-hot groups sum to 1; `Gr Liv Area` = sum of floor areas).

Other scalings (Task 2 variants):

| Scaling | PC1 | 98% | 95% | 90% | 80% |
|---|---|---|---|---|---|
| min-max | 0.139 | 107 | 77 | 55 | 33 |
| min-max + log | 0.139 | 107 | 78 | 55 | 33 |
| z-score | 0.083 | 134 | 116 | 99 | 74 |
| z-score + log | 0.083 | 134 | 116 | 98 | 74 |

Standardisation gives every column variance 1 → each rare dummy needs its own direction → many more components. The log
hardly matters (continuous columns carry little min-max variance).

## 5. Task 3 — Loadings (`02_pca.ipynb`)

`loadings = pca.components_.T * np.sqrt(pca.explained_variance_)` (covariance of feature and component; = correlation for
standardised data). Heatmap, bar charts, biplot, and composition by feature group.

| | Min-max | Z-score |
|---|---|---|
| PC1 | **old ↔ modern construction**: poured concrete, vinyl siding, attached garage, RL zoning vs. cinder block / brick, detached garage, RM zoning (+ weaker: year built, quality). Spearman with price class 0.77 | **quality & modernity**: `Overall Qual`, `Year Built`, `Garage Cars`, `Exter/Bsmt/Kitchen Qual` (≈ 0.7–0.8). Spearman 0.86 |
| PC2 | **1 storey ↔ 2 storeys** (`1Story`, `MS SubClass 20` vs. `2Story`, `2nd Flr SF`); no price relation | the same storey axis |
| PC3 | style/material mix (1-storey vinyl vs. 2-storey brick veneer / hardboard) | lot size, single-family vs. townhouse |
| Feature types | 75–95% of the squared loadings are **one-hot** columns | ≈ 60% of PC1 from ordinal/count/continuous features |

The two main directions (era, storeys) are the same for both scalings; the scaling decides through which features they are
expressed (categories vs. ratings and sizes).

---

## 6. Task 2 — k-means (`03_kmeans.ipynb`)

**Grid:** 4 scalings (min-max, min-max + log, z-score, z-score + log) × 4 thresholds = 16 configurations; k = 2…10;
`n_init=10`, `random_state=42`. Elbow found automatically (point farthest from the line joining the first and last point of the
inertia curve, `common.elbow_k`). Scan cached in `results/kmeans_scan.csv`.

"Normalisation" was interpreted as **z-score standardisation** (main comparison); row-wise `Normalizer` (after min-max) was
tried as a side note.

| Scaling | Elbow k | Silhouette at elbow (98/95/90/80%) | Stable across thresholds? |
|---|---|---|---|
| min-max | 4 (all) | 0.102 / 0.106 / 0.115 / 0.134 | yes, ARI ≥ 0.99 |
| min-max + log | 4 (all) | same | yes, ARI ≥ 0.99; identical to min-max (ARI 1.0) |
| z-score | 5 (all) | 0.033 / 0.036 / 0.064 / 0.056 | partly: ARI down to 0.67 for k = 4/5 |
| z-score + log | 5 (6 at 90%) | 0.032 / 0.035 / 0.049 / 0.055 | depends on k |
| Normalizer (side note) | 5 | 0.092 at k = 4 | ≈ min-max (ARI 0.95) |

Plots: 4×4 elbow grid (with silhouette), silhouette ("knife") plots for k = 2–6 for every configuration, 4×4 PC1/PC2 cluster
plots with centroids (clusters renumbered by mean price class so that colours are comparable).

**Findings and explanations**

- **No sharp elbow, low silhouettes** (≤ 0.14), flat silhouette curve (its maximum jumps between k = 3 and 10) → the houses
  form a **continuum**; k-means cuts it into segments.
- **Thresholds barely matter:** PC1/PC2 are the same for all thresholds; the dropped components carry "noise" variance spread
  within every cluster, adding ≈ the same amount to the distance to every centroid. Fewer components → higher silhouette
  (less noise distance), not a better clustering per se.
- **Min-max vs. z-score** give different partitions (ARI ≈ 0.6):
  - min-max: clusters = groups with the **same construction type** (one-hot columns dominate) — compact, stable;
  - z-score: rare dummies get huge weight (many directions, silhouette ≈ 0.05, unstable), but quality/size count more →
    slightly closer to price (NMI 0.25 vs. 0.22) and a separate **townhouse** cluster.
- **Log:** no effect with min-max (continuous columns hold only ≈ 5% of the variance); small effect with z-score
  (`Lot Area` stops producing extreme values and appears in PC3), clusters still very similar (ARI ≈ 0.99 at k = 4).

**Final model** (`results/final_setup.json`): **min-max, no log, 95% (77 PCs), k = 4** — required scaling, clearest and most
stable clusters, elbow k for all min-max configurations; k = 4 splits the modern houses into 1- and 2-storey.

---

## 7. Task 4 — Cluster profiles (`04_cluster_profiles.ipynb`)

Clusters renumbered by mean construction year (0 = oldest). Described with the original units, box plots, a heatmap of the
most distinguishing features, category shares and the sale price (not used by the model).

| Cluster | Houses | Profile | Median price |
|---|---|---|---|
| 0 — old houses | 785 (27%) | median 1931, 1½/2 storeys, brick-tile/cinder-block foundation, wood/metal siding, detached garage, small lots, 51% RM zoning; OldTown, BrkSide, IDOTRR | ≈ \$123k |
| 1 — post-war ranches | 964 (33%) | median 1965, 1 storey, cinder block (91%), hardboard/plywood siding, attached garage; North Ames (40%), Sawyer, Edwards | ≈ \$144k |
| 2 — modern 2-storey | 597 (20%) | median 2000, 2 storeys (95%), poured concrete, vinyl, attached/built-in garage, largest living area; Gilbert, CollgCr, Somerst | ≈ \$216k |
| 3 — modern 1-storey | 579 (20%) | median 2005, 1 storey (96%), poured concrete (98%), largest basements, 26% townhouses; CollgCr, NridgHt, Somerst | ≈ \$221k |

Clusters = **construction era × storeys** (PC1 × PC2). Price follows the era, but the two modern clusters have the same price
level; within clusters prices vary a lot because size and quality have little weight in the min-max space.

## 8. Task 5 — Invented houses (`04_cluster_profiles.ipynb`)

Built from a "typical house" template (medians + most frequent category per one-hot group), predicted with the fitted pipeline.
Margin = distance to 2nd-nearest − nearest centroid (training houses: median 0.69).

| House | Cluster | Verdict |
|---|---|---|
| A new 2-storey family house, NridgHt | 2 | right, clear (margin 0.98) |
| B new luxury bungalow, StoneBr | 3 | right; luxury itself is "invisible" to the model |
| C 1920s 1½-storey, OldTown | 0 | right, very clear (1.29) |
| D 1960s ranch, NAmes | 1 | right, very clear (1.27) |
| E 1925 house renovated 2008 | 2, **tie** with 0 (margin 0.000) | borderline — mix of two groups; hard assignment is arbitrary |
| F new townhouse, Somerset | 3 | plausible (cluster 3 has most modern townhouses); no own townhouse cluster |

**Why PCA before inference:** the centroids are 77-dimensional points in the PCA space of min-max-scaled data; a raw house has
187 features in other units (sklearn raises `X has 187 features, but KMeans is expecting 77`). It must be the **fitted**
scaler and PCA (`transform`, never `fit`): re-fitting on new houses gives different min/max, different axes and a different
number of components (demonstrated in the notebook).

---

## 9. Bonus (`05_bonus_3d.ipynb`)

**a. Interactive 3D (PC1–PC3)** for the 4 scalings (95%, elbow k), centroids as diamonds, hover shows year/quality/area/price.

- The modern side is made of **dense, elongated islands** (found with HDBSCAN): standardised developer houses (100% vinyl,
  same style, built 2002–2006 in Gilbert/CollgCr/Somerst/NridgHt). The old side is one diffuse cloud.
- k-means ignores this: cluster 3 merges a ≈ \$213k island and a ≈ \$321k island; the 0/1 boundary cuts through the cloud.
- Method comparison on the same space: Ward (ARI 0.61 vs. k-means, silhouette 0.085), Gaussian mixture (0.53, 0.078),
  **HDBSCAN** (5 dense groups, silhouette 0.22, **75% noise**).
- Conclusion: the data are mostly a continuum. k-means is fine as a **segmentation** tool (interpretable segments) but does not
  discover natural groups; density-based methods (HDBSCAN) find the few real groups, Gaussian mixtures give soft assignments.

**b. Same plots coloured by price class** (class 6 blue, 5 green, 4 yellow, 3 orange, 2 red, 1 grey).

- Price classes form a **gradient along PC1**, not clusters (Spearman with PC1: 0.77 min-max / 0.86 z-score; PC2, PC3 ≈ 0).
- Agreement clusters ↔ price classes is low: ARI 0.14 (min-max) / 0.17 (z-score), NMI 0.22 / 0.25. Every cluster spans 4–5 classes.
- Explanation: Lab 2 showed that price is driven by **quality × size**. PCA keeps the directions of largest variance, which after
  min-max are construction type and storeys (one-hot columns) → clusters describe *what kind* of house, not *how much* house.
  Era correlates with quality, so some price information comes through indirectly. Unsupervised structure ≠ supervised target.

---

## 10. Requirements checklist

| Requirement | Where | Status |
|---|---|---|
| Cleaned dataset, appropriate encoding, min-max scaling | `01`, `common.build_pipeline` | ✅ |
| PCA to 98%, explained variance per component, number of features | `02` | ✅ |
| Components for 95%, 90%, 80%; cumulative variance plot | `02` | ✅ |
| k-means for each of the 4 reduced datasets | `03` | ✅ |
| Elbow method + plot | `03` | ✅ |
| Silhouette plots for several k | `03` | ✅ (k = 2–6, all 16 configurations) |
| PC1/PC2 scatter coloured by cluster, centroids with different symbol | `03`, `04` | ✅ |
| Differences between thresholds explained | `03` | ✅ |
| Min-max vs. normalisation, with/without log, explanation | `02`, `03` | ✅ (z-score as normalisation + `Normalizer` side note) |
| Loadings `components_.T * sqrt(explained_variance_)` + plots | `02` | ✅ |
| Cluster characteristics in own words | `04` | ✅ |
| Invented houses, cluster assignment, intuition, why PCA first | `04` | ✅ |
| Bonus a: interactive 3D plots + centroids, k-means suitability | `05` | ✅ |
| Bonus b: 3D plots by price class, comparison with clusters | `05` | ✅ |

## 11. Decision log

| Decision | Alternatives considered | Reason |
|---|---|---|
| Lab 2 approach A as input | approach C | C's extra features are combinations of existing columns (redundant for PCA) |
| Remove 5 outliers | keep them | distort min-max range and k-means centroids |
| Drop sale-related columns | keep | not properties of the house; `Mo Sold` adds noise |
| Impute `Lot Frontage` by neighbourhood median | global median, drop column | frontage depends on the neighbourhood |
| Log only on 4 non-zero-inflated skewed features | log all skewed areas | log1p of zero-inflated columns creates an artificial gap |
| "Normalisation" = z-score (+ `Normalizer` side note) | only one of them | the term is ambiguous; z-score is the meaningful per-feature alternative to min-max |
| Automatic elbow (max distance to chord) | visual only | reproducible, same rule for 16 curves |
| Final: min-max, 95%, k = 4 | k = 3 (similar silhouette), z-score | required scaling, stable, interpretable; k = 4 separates 1/2-storey modern houses |
| Renumber clusters (by price in `03`/`05`, by year in `04`) | raw k-means numbers | comparable colours and stable names |
