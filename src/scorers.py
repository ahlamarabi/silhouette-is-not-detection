"""Anomaly scorers and label-free parameter selection.

Scores are "higher = more anomalous". Nothing in this module reads ground truth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from src import config as C


class NoCorePointsError(RuntimeError):
    """DBSCAN found no core point: the configuration is recorded as a failure."""


def _batched(fn, Z: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    return np.concatenate([fn(Z[i:i + chunk]) for i in range(0, len(Z), chunk)]) \
        if len(Z) else np.empty(0)


class KMeansScorer:
    """Anomaly score = Euclidean distance to the nearest centroid."""

    def __init__(self, k: int, seed: int, n_init: int = C.KMEANS_N_INIT):
        self.k, self.seed, self.n_init = k, seed, n_init

    def fit(self, Z: np.ndarray) -> "KMeansScorer":
        self.model_ = KMeans(n_clusters=self.k, n_init=self.n_init, random_state=self.seed).fit(Z)
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        return _batched(lambda b: self.model_.transform(b).min(axis=1), Z)

    def predict(self, Z: np.ndarray) -> np.ndarray:
        return _batched(self.model_.predict, Z)


class DBSCANScorer:
    """Anomaly score s(x) = distance to the nearest core point of a DBSCAN fit.

    s(x) <= eps  <=>  DBSCAN's border rule would attach x to a cluster (sklearn uses
    radius neighbourhoods with distance <= eps); s(x) > eps  <=>  x would be noise.
    Core points have score 0 on the fitted data, so fitted rows must never be used to
    calibrate thresholds or compute metrics.
    """

    def __init__(self, eps: float, min_samples: int = C.DBSCAN_MIN_SAMPLES):
        self.eps, self.min_samples = float(eps), int(min_samples)

    def fit(self, Z: np.ndarray) -> "DBSCANScorer":
        db = DBSCAN(eps=self.eps, min_samples=self.min_samples, n_jobs=1).fit(Z)
        core_idx = db.core_sample_indices_
        if len(core_idx) == 0:
            raise NoCorePointsError(f"no core points for eps={self.eps}, min_samples={self.min_samples}")
        self.fit_assignments_ = db.labels_
        self.core_ = Z[core_idx]
        self.core_cluster_ = db.labels_[core_idx]
        self.nn_ = NearestNeighbors(n_neighbors=1).fit(self.core_)
        return self

    def _nearest(self, Z):
        d, i = self.nn_.kneighbors(Z)
        return d[:, 0], i[:, 0]

    def score(self, Z: np.ndarray) -> np.ndarray:
        return _batched(lambda b: self._nearest(b)[0], Z)

    def predict(self, Z: np.ndarray) -> np.ndarray:
        def f(b):
            d, i = self._nearest(b)
            return np.where(d <= self.eps, self.core_cluster_[i], -1)
        return _batched(f, Z)

    @property
    def native_threshold(self) -> float:
        return self.eps

    def summary(self) -> dict:
        a = self.fit_assignments_
        return {"eps": self.eps, "min_samples": self.min_samples, "n_core": int(len(self.core_)),
                "n_clusters": int(a.max() + 1) if a.max() >= 0 else 0,
                "noise_share_fit": float(np.mean(a == -1))}


class NearestNeighbourScorer:
    """Control: distance to the nearest fitted point (no density filtering)."""

    def fit(self, Z: np.ndarray) -> "NearestNeighbourScorer":
        self.nn_ = NearestNeighbors(n_neighbors=1).fit(Z)
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        return _batched(lambda b: self.nn_.kneighbors(b)[0][:, 0], Z)


def calibrate_threshold(cal_scores: np.ndarray, alpha: float) -> float:
    """tau = (1 - alpha) quantile of CAL scores; flagged if score > tau. Label-free."""
    return float(np.quantile(np.asarray(cal_scores, dtype=np.float64), 1.0 - alpha))


def flag(scores: np.ndarray, tau: float) -> np.ndarray:
    return np.asarray(scores) > tau


def k_distance(Z: np.ndarray, min_samples: int) -> np.ndarray:
    """Distance to the min_samples-th neighbour, the query point itself included.

    This matches sklearn's DBSCAN core condition: a point is core iff k_distance <= eps.
    """
    d, _ = NearestNeighbors(n_neighbors=min_samples).fit(Z).kneighbors(Z)
    return d[:, -1]


def knee_eps(kdist: np.ndarray) -> tuple[float, float]:
    """Knee of the sorted k-distance curve (maximum distance below the chord).

    Returns (eps, quantile of the knee). Label-free and fixed before any evaluation.
    """
    y = np.sort(np.asarray(kdist, dtype=np.float64))
    n = len(y)
    if n < 3 or y[-1] == y[0]:
        return float(np.quantile(y, 0.95)), 0.95
    x = np.linspace(0.0, 1.0, n)
    yn = (y - y[0]) / (y[-1] - y[0])
    i = int(np.argmax(x - yn))
    return float(y[i]), i / (n - 1)


def select_k_by_silhouette(Z: np.ndarray, ks=C.KMEANS_K_GRID, seed: int = 0,
                           sample: int = C.SILHOUETTE_SAMPLE,
                           n_init: int = C.KMEANS_N_INIT) -> pd.DataFrame:
    """Sil-SEL: fit K-Means on the training rows, silhouette on a seeded training subsample."""
    rng = np.random.default_rng(seed)
    s_idx = rng.choice(len(Z), size=min(sample, len(Z)), replace=False)
    rows = []
    for k in ks:
        if k >= len(Z):
            continue
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(Z)
        lab = km.labels_[s_idx]
        sil = silhouette_score(Z[s_idx], lab) if len(np.unique(lab)) > 1 else np.nan
        rows.append({"k": k, "inertia": float(km.inertia_), "sil_sel": float(sil)})
    return pd.DataFrame(rows)
