"""Tests 13-15: anomaly scores, DBSCAN border-rule equivalence, calibration, determinism."""
import numpy as np
import pytest
from sklearn.cluster import DBSCAN

from src.scorers import (DBSCANScorer, KMeansScorer, NearestNeighbourScorer, NoCorePointsError,
                         calibrate_threshold, flag, k_distance, knee_eps, select_k_by_silhouette)


@pytest.fixture
def blobs():
    rng = np.random.default_rng(0)
    return np.vstack([rng.normal(0, 0.3, (150, 2)), rng.normal(5, 0.3, (150, 2)),
                      rng.uniform(-3, 8, (20, 2))]).astype(np.float32)


def test_dbscan_score_zero_on_core_points(blobs):
    db = DBSCANScorer(eps=0.5, min_samples=5).fit(blobs)
    assert np.allclose(db.score(db.core_), 0.0)


def test_dbscan_score_matches_sklearn_border_rule(blobs):
    eps, ms = 0.5, 5
    ref = DBSCAN(eps=eps, min_samples=ms).fit(blobs)
    db = DBSCANScorer(eps, ms).fit(blobs)
    s = db.score(blobs)
    np.testing.assert_array_equal(s <= eps, ref.labels_ != -1)
    pred = db.predict(blobs)
    assert ((pred == -1) == (ref.labels_ == -1)).all()


def test_dbscan_k_distance_matches_core_condition(blobs):
    eps, ms = 0.5, 5
    ref = DBSCAN(eps=eps, min_samples=ms).fit(blobs)
    core = np.zeros(len(blobs), bool)
    core[ref.core_sample_indices_] = True
    np.testing.assert_array_equal(k_distance(blobs, ms) <= eps, core)


def test_dbscan_without_core_points_fails_loudly(blobs):
    with pytest.raises(NoCorePointsError):
        DBSCANScorer(eps=1e-6, min_samples=5).fit(blobs)


def test_scores_increase_away_from_data(blobs):
    far = np.array([[50.0, 50.0]], dtype=np.float32)
    near = np.array([[0.0, 0.0]], dtype=np.float32)
    for sc in (KMeansScorer(2, seed=0).fit(blobs), DBSCANScorer(0.5, 5).fit(blobs),
               NearestNeighbourScorer().fit(blobs)):
        assert sc.score(far)[0] > sc.score(near)[0]


def test_calibrated_flag_rate_equals_alpha_within_one_row():
    cal = np.random.default_rng(1).normal(size=10_000)
    for alpha in (0.01, 0.05):
        tau = calibrate_threshold(cal, alpha)
        assert abs(int(flag(cal, tau).sum()) - alpha * len(cal)) <= 1


def test_kmeans_scores_deterministic_for_seed(blobs):
    a = KMeansScorer(3, seed=7).fit(blobs).score(blobs)
    b = KMeansScorer(3, seed=7).fit(blobs).score(blobs)
    np.testing.assert_array_equal(a, b)


def test_knee_eps_within_kdistance_range(blobs):
    kd = k_distance(blobs, 5)
    eps, q = knee_eps(kd)
    assert kd.min() <= eps <= kd.max() and 0.0 <= q <= 1.0


def test_select_k_by_silhouette_prefers_true_k(blobs):
    t = select_k_by_silhouette(blobs[:300], ks=(2, 3, 4, 6), seed=0, sample=300, n_init=3)
    assert int(t.loc[t["sil_sel"].idxmax(), "k"]) == 2
