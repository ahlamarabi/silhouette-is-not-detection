"""E8 - alert triage: group the alerts of one SOC day into reviewable groups.

Every function here is label-free. Groupings use either the flow-feature space of the
detector (K-Means, DBSCAN) or SIEM-style aggregation keys on identifiers (rule baseline).
Identifiers are legitimate here: they aggregate alerts, they never decide what is an alert.

Exact duplicate vectors are clustered once with a weight equal to their count
(`sample_weight`), which gives the same objective as clustering every row while keeping
memory bounded (PortScan alone is ~159k identical rows in the NAT condition).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from src import config as C
from src.scorers import k_distance, knee_eps

NOISE = -1


def unique_weighted(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (unique rows U, inverse so that U[inverse] == Z, weights = counts)."""
    U, inverse, counts = np.unique(Z, axis=0, return_inverse=True, return_counts=True)
    return U, inverse.reshape(-1), counts.astype(np.float64)


# ----------------------------------------------------------------------------- K-Means
def group_kmeans(Z: np.ndarray, k: int, seed: int, n_init: int = C.KMEANS_N_INIT,
                 init="k-means++") -> np.ndarray:
    U, inv, w = unique_weighted(Z)
    if k >= len(U):                        # fewer distinct vectors than K: one group each
        return inv.astype(np.int64)
    km = KMeans(n_clusters=k, n_init=n_init if isinstance(init, str) else 1, init=init,
                random_state=seed).fit(U, sample_weight=w)
    return km.labels_[inv].astype(np.int64)


# ----------------------------------------------------------------------------- DBSCAN
def dbscan_eps(Z: np.ndarray, min_samples: int, sample: int, seed: int) -> float:
    """Knee of the k-distance curve on a seeded row subsample (natural frequencies)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), size=min(sample, len(Z)), replace=False)
    return knee_eps(k_distance(Z[idx], min_samples))[0]


# Memory guard: sklearn's DBSCAN materialises every eps-neighbourhood at once. With a wide
# knee eps on a dense alert stream this can exceed 8 GB of RAM. Above this many neighbour
# entries (about 1.2 GB as int64), the fit subsample is shrunk; runs below it are unchanged.
MAX_NEIGHBOUR_ENTRIES = 150_000_000


def neighbour_entries(X: np.ndarray, eps: float, chunk: int = 2000) -> int:
    """Total size of all eps-neighbourhoods of X (counted in chunks, bounded memory)."""
    nn = NearestNeighbors(radius=eps).fit(X)
    total = 0
    for i in range(0, len(X), chunk):
        total += sum(len(n) for n in nn.radius_neighbors(X[i:i + chunk], return_distance=False))
    return total


def dbscan_fit_rows(U: np.ndarray, eps: float, max_unique: int, seed: int,
                    max_entries: int = MAX_NEIGHBOUR_ENTRIES) -> np.ndarray:
    """Indices of U that DBSCAN is fitted on: all, or a seeded subsample of `max_unique`,
    shrunk further (nested, same seed) while the neighbourhoods would exceed `max_entries`."""
    # Same draw as before the guard existed, so unguarded runs are bit-identical; a shrunk
    # fit set is a prefix of that (shuffled) draw.
    if len(U) > max_unique:
        order = np.random.default_rng(seed).choice(len(U), size=max_unique, replace=False)
    else:
        order = np.random.default_rng(seed).permutation(len(U))
    n = min(len(U), max_unique)
    while True:
        fit = np.sort(order[:n]) if n < len(U) else np.arange(len(U))
        entries = neighbour_entries(U[fit], eps) if n > 10_000 else 0
        if entries <= max_entries:
            return fit
        n_new = max(1_000, int(n * np.sqrt(max_entries / entries) * 0.9))
        print(f"    [memory guard] DBSCAN fit {n:,} -> {n_new:,} unique vectors "
              f"({entries:,} neighbour entries at eps={eps:.3g})", flush=True)
        n = n_new


def group_dbscan(Z: np.ndarray, eps: float, min_samples: int, max_unique: int,
                 seed: int) -> np.ndarray:
    """DBSCAN on weighted unique vectors; rows not within eps of a core point are noise.

    If there are more than `max_unique` distinct vectors, DBSCAN is fitted on a seeded
    subsample of them and the others are attached to the nearest core point when it is
    within eps. Each noise ROW becomes its own group (it must be reviewed individually).
    """
    U, inv, w = unique_weighted(Z)
    fit = dbscan_fit_rows(U, eps, max_unique, seed)
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=1).fit(U[fit], sample_weight=w[fit])
    lab_u = np.full(len(U), NOISE, dtype=np.int64)
    lab_u[fit] = db.labels_
    core = db.core_sample_indices_
    if len(core):
        rest = np.flatnonzero(lab_u == NOISE)
        if len(rest):
            d, i = NearestNeighbors(n_neighbors=1).fit(U[fit][core]).kneighbors(U[rest])
            lab_u[rest] = np.where(d[:, 0] <= eps, db.labels_[core][i[:, 0]], NOISE)
    return singleton_noise(lab_u[inv])


def singleton_noise(assign: np.ndarray) -> np.ndarray:
    """Give every noise row its own group id (after the largest cluster id)."""
    out = np.asarray(assign, dtype=np.int64).copy()
    noise = out == NOISE
    start = out.max() + 1 if (~noise).any() else 0
    out[noise] = start + np.arange(noise.sum())
    return out


# ----------------------------------------------------------------------------- SIEM rule
def group_siem_rule(keys: pd.DataFrame, timestamps: pd.Series, window_minutes: int) -> np.ndarray:
    """Aggregation rule: same values of `keys` within the same tumbling time window."""
    win = pd.to_datetime(timestamps).dt.floor(f"{window_minutes}min").to_numpy()
    frame = keys.reset_index(drop=True).assign(__window=win)
    return frame.groupby(list(frame.columns), sort=False, dropna=False).ngroup().to_numpy(np.int64)


# ----------------------------------------------------------------------------- controls
def random_groups(assign: np.ndarray, seed: int) -> np.ndarray:
    """Random grouping with exactly the same group sizes as `assign`."""
    return np.random.default_rng(seed).permutation(np.asarray(assign))


def representatives(groups: np.ndarray, m: int, seed: int,
                    scores: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask of the alerts the analyst inspects: m per group.

    Random (seeded) by default; with `scores`, the m highest-scoring alerts of each group.
    """
    n = len(groups)
    key = np.random.default_rng(seed).random(n) if scores is None else -np.asarray(scores, float)
    order = np.lexsort((key, groups))              # by group, then by key ascending
    g_sorted = groups[order]
    starts = np.r_[0, np.flatnonzero(np.diff(g_sorted)) + 1]
    rank = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n]))
    mask = np.zeros(n, dtype=bool)
    mask[order[rank < m]] = True
    return mask


def silhouette(Z: np.ndarray, groups: np.ndarray, sample: int, seed: int) -> float:
    """Silhouette of a grouping on a seeded row subsample (label-free)."""
    idx = np.random.default_rng(seed).choice(len(Z), size=min(sample, len(Z)), replace=False)
    g = groups[idx]
    n_lab = len(np.unique(g))
    if n_lab < 2 or n_lab >= len(idx):
        return np.nan
    return float(silhouette_score(Z[idx], g))
