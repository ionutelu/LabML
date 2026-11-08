"""Shared helpers for Lab 3 (PCA + k-means): paths, data loading, preprocessing pipelines and plots."""

import json
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, Normalizer, StandardScaler

LAB_DIR = Path(__file__).resolve().parent
LAB2_BASELINE_PATH = LAB_DIR.parent / "lab2" / "processed_data" / "A_baseline.csv"
RAW_DATA_PATH = LAB_DIR.parent / "data" / "AmesHousing.csv"
PROCESSED_DIR = LAB_DIR / "processed_data"
RESULTS_DIR = LAB_DIR / "results"

RANDOM_STATE = 42
TARGET = "PriceClass"

# The four variance levels required by the assignment (Task 1 and 2)
VARIANCE_THRESHOLDS = [0.98, 0.95, 0.90, 0.80]

# Scaling variants compared in Task 2: (scaler, log-transform skewed features?)
SCALINGS = {
    "minmax": ("minmax", False),
    "minmax_log": ("minmax", True),
    "standard": ("standard", False),
    "standard_log": ("standard", True),
}

# Price classes from Lab 2 (used only to describe clusters, never to build them)
CLASS_LABELS = {1: "< 100k", 2: "100k - 130k", 3: "130k - 180k", 4: "180k - 250k", 5: "250k - 400k", 6: ">= 400k"}
# Bonus b: most expensive class blue, second most expensive green, ...
CLASS_COLORS = {6: "#1f4fd1", 5: "#2ca02c", 4: "#e6b800", 3: "#ff7f0e", 2: "#d62728", 1: "#7f7f7f"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def save_dataset(X: pd.DataFrame, price_class: pd.Series, sale_price: pd.Series, feature_groups: dict) -> None:
    """Save the prepared feature matrix, the price information and the feature groups (written by 01_data_prep)."""
    PROCESSED_DIR.mkdir(exist_ok=True)
    X.to_csv(PROCESSED_DIR / "features.csv", index=False)
    pd.DataFrame({TARGET: price_class, "SalePrice": sale_price}).to_csv(PROCESSED_DIR / "price_class.csv", index=False)
    (PROCESSED_DIR / "feature_groups.json").write_text(json.dumps(feature_groups, indent=2))


def load_dataset() -> tuple[pd.DataFrame, pd.Series, dict]:
    """Return X (all numeric, no NaN), the Lab 2 price class (1-6) and the feature groups."""
    X = pd.read_csv(PROCESSED_DIR / "features.csv")
    y = pd.read_csv(PROCESSED_DIR / "price_class.csv")[TARGET]
    groups = json.loads((PROCESSED_DIR / "feature_groups.json").read_text())
    return X, y, groups


def load_sale_price() -> pd.Series:
    """Sale price in dollars of every house (same order as load_dataset), for describing clusters only."""
    return pd.read_csv(PROCESSED_DIR / "price_class.csv")["SalePrice"]


# ---------------------------------------------------------------------------
# Pipelines: [log] -> scaler -> PCA -> [k-means]
# ---------------------------------------------------------------------------

def _log_columns(X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    X = X.copy()
    X[columns] = np.log1p(X[columns])
    return X


def make_scaler(name: str):
    if name == "minmax":
        return MinMaxScaler()
    if name == "standard":
        return StandardScaler()
    if name == "normalizer":  # row-wise unit length, applied after min-max (see 03_kmeans)
        return Pipeline([("minmax", MinMaxScaler()), ("l2", Normalizer())])
    raise ValueError(f"unknown scaler: {name}")


def build_pipeline(scaler: str, log_features: list[str] | None = None, variance: float | int | None = None,
                   n_clusters: int | None = None) -> Pipeline:
    """Preprocessing (+ optional k-means) as one sklearn Pipeline.

    Everything that learns from the data (min/max, mean/std, principal axes, centroids) is fitted once, so a new house
    can later be pushed through exactly the same transformations (Task 5).
    log_features: columns transformed with log1p before scaling (None = no log transform).
    variance: PCA n_components (a float in (0, 1) keeps that share of variance; None keeps all components).
    """
    steps = []
    if log_features:
        steps.append(("log", FunctionTransformer(partial(_log_columns, columns=log_features))))
    steps.append(("scaler", make_scaler(scaler)))
    steps.append(("pca", PCA(n_components=variance, random_state=RANDOM_STATE)))
    if n_clusters is not None:
        steps.append(("kmeans", KMeans(n_clusters=n_clusters, n_init=10, random_state=RANDOM_STATE)))
    return Pipeline(steps)


def components_for(pca: PCA, variance: float) -> int:
    """Number of principal components needed to keep at least `variance` of the total variance."""
    return int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), variance) + 1)


def loadings_frame(pca: PCA, feature_names, n_components: int | None = None) -> pd.DataFrame:
    """Loadings (features x PCs) = eigenvectors scaled by sqrt(eigenvalue), as given in the assignment.

    A loading is the covariance between the (scaled) feature and the component; with standardised data it is the
    correlation between them.
    """
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    n = n_components or loadings.shape[1]
    return pd.DataFrame(loadings[:, :n], index=feature_names, columns=[f"PC{i + 1}" for i in range(n)])


# ---------------------------------------------------------------------------
# k-means helpers
# ---------------------------------------------------------------------------

def kmeans_scan(Z: np.ndarray, ks=range(2, 11)) -> pd.DataFrame:
    """Fit k-means for every k: inertia (elbow method) and mean silhouette score."""
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Z, km.labels_)})
    return pd.DataFrame(rows)


def elbow_k(inertia: np.ndarray, ks: np.ndarray) -> int:
    """Elbow = point of the inertia curve farthest from the line joining its first and last point (both axes rescaled to [0, 1])."""
    x = (ks - ks.min()) / (ks.max() - ks.min())
    y = (inertia - inertia.min()) / (inertia.max() - inertia.min())
    # distance to the line from (0, 1) to (1, 0)
    dist = np.abs(x + y - 1) / np.sqrt(2)
    return int(ks[np.argmax(dist)])


def cluster_colors(k: int):
    return [cm.tab10(i % 10) for i in range(k)]


def plot_silhouette(ax, Z: np.ndarray, labels: np.ndarray, title: str = "") -> float:
    """Classic silhouette ("knife") plot: one horizontal bar per sample, grouped and sorted by cluster."""
    values = silhouette_samples(Z, labels)
    mean = values.mean()
    k = len(np.unique(labels))
    colors = cluster_colors(k)
    y_lower = 10
    for c in range(k):
        v = np.sort(values[labels == c])
        ax.fill_betweenx(np.arange(y_lower, y_lower + len(v)), 0, v, color=colors[c], alpha=0.8)
        ax.text(-0.05, y_lower + len(v) / 2, str(c), va="center", fontsize=8)
        y_lower += len(v) + 10
    ax.axvline(mean, color="red", linestyle="--", lw=1)
    ax.set_title(f"{title}k={k}, mean={mean:.3f}", fontsize=9)
    ax.set_xlim(-0.2, 0.8)
    ax.set_yticks([])
    ax.set_xlabel("silhouette coefficient")
    return mean


def plot_clusters_2d(ax, Z: np.ndarray, labels: np.ndarray, centers: np.ndarray, title: str = "") -> None:
    """Scatter of PC1 vs PC2 coloured by cluster; centroids drawn as black-edged X markers."""
    from matplotlib.lines import Line2D

    k = len(centers)
    colors = cluster_colors(k)
    handles = []
    for c in range(k):
        m = labels == c
        ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.5, color=colors[c])
        handles.append(Line2D([], [], marker="o", ls="", color=colors[c], label=f"cluster {c} ({m.sum()})"))
    ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=220, c=colors, edgecolors="black", linewidths=1.5, zorder=5)
    handles.append(Line2D([], [], marker="X", ls="", color="grey", mec="black", ms=9, label="centroids"))
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title, fontsize=10)
    ax.legend(handles=handles, fontsize=7, loc="best")


def relabel_by(labels: np.ndarray, centers: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Renumber clusters so that cluster 0 has the lowest mean `score` (e.g. sale price class), for stable naming."""
    order = np.argsort([score[labels == c].mean() for c in range(len(centers))])
    mapping = np.empty_like(order)
    mapping[order] = np.arange(len(order))
    return mapping[labels], centers[order]
