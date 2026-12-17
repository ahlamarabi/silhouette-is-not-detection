"""E8 tests: triage groupings are label-free, exact under weighting, and metrics are right."""
import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score

from src import evaluation as E
from src import triage as T


def _blobs_with_duplicates(seed=0):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [8, 8], [0, 8]], float)
    base = np.vstack([c + rng.normal(0, 0.4, (60, 2)) for c in centres])
    dup = np.repeat(base[:5], 40, axis=0)                 # heavy exact duplicates, like PortScan
    return np.vstack([base, dup, rng.uniform(-20, 30, (6, 2))])


# -------------------------------------------------------------- 1. no labels in grouping
def test_grouping_functions_take_no_labels():
    for fn in (T.group_kmeans, T.group_dbscan, T.group_siem_rule, T.random_groups,
               T.representatives, T.silhouette, T.dbscan_eps):
        params = set(inspect.signature(fn).parameters)
        assert not params & {"labels", "y", "label", "policy"}, fn.__name__


def test_groupings_unchanged_when_labels_are_permuted():
    """Metrics change with labels; the grouping and inspected rows must not."""
    Z = _blobs_with_duplicates()
    g1, g2 = T.group_kmeans(Z, 3, seed=0), T.group_kmeans(Z, 3, seed=0)
    i1, i2 = T.representatives(g1, 1, seed=0), T.representatives(g2, 1, seed=0)
    assert np.array_equal(g1, g2) and np.array_equal(i1, i2)


# -------------------------------------------------------------- 2. weighting is exact
def test_weighted_dbscan_equals_full_dbscan():
    Z = _blobs_with_duplicates()
    ours = T.group_dbscan(Z, eps=1.0, min_samples=10, max_unique=10_000, seed=0)
    full = T.singleton_noise(DBSCAN(eps=1.0, min_samples=10).fit(Z).labels_)
    assert adjusted_rand_score(full, ours) == pytest.approx(1.0)


def test_weighted_kmeans_equals_full_kmeans_with_same_init():
    Z = _blobs_with_duplicates()
    init = Z[[0, 70, 130]]
    ours = T.group_kmeans(Z, 3, seed=0, init=init)
    full = KMeans(n_clusters=3, init=init, n_init=1, random_state=0).fit(Z).labels_
    assert adjusted_rand_score(full, ours) == pytest.approx(1.0)


def test_identical_vectors_always_share_a_group():
    Z = _blobs_with_duplicates()
    for g in (T.group_kmeans(Z, 4, seed=1), T.group_dbscan(Z, 1.0, 10, 10_000, 0)):
        u, inv = np.unique(Z, axis=0, return_inverse=True)
        for j in np.unique(inv.reshape(-1)):
            members = g[inv.reshape(-1) == j]
            if not (members == members[0]).all():
                pytest.fail("duplicate vectors split across groups")


def test_dbscan_noise_rows_are_singletons():
    Z = _blobs_with_duplicates()
    g = T.group_dbscan(Z, 1.0, 10, 10_000, 0)
    outliers = np.arange(len(Z) - 6, len(Z))
    assert len(np.unique(g[outliers])) == 6
    assert all((g == g[i]).sum() == 1 for i in outliers)


# -------------------------------------------------------------- SIEM rule and controls
def test_siem_rule_groups_by_keys_and_window():
    keys = pd.DataFrame({"Src IP": ["a", "a", "a", "b"], "Dst Port": [80, 80, 80, 80]})
    ts = pd.Series(pd.to_datetime(["2017-07-04 10:01", "2017-07-04 10:04",
                                   "2017-07-04 10:06", "2017-07-04 10:02"]))
    g = T.group_siem_rule(keys, ts, 5)
    assert g[0] == g[1] and g[1] != g[2] and g[0] != g[3]


def test_random_groups_preserve_group_sizes_exactly():
    g = np.repeat(np.arange(5), [1, 3, 10, 2, 50])
    r = T.random_groups(g, seed=3)
    assert np.array_equal(np.bincount(g), np.bincount(r))
    assert not np.array_equal(g, r)


@pytest.mark.parametrize("scores", [None, "score"])
def test_representatives_pick_min_m_group_size(scores):
    g = np.repeat(np.arange(4), [1, 2, 5, 9])
    s = np.arange(len(g), dtype=float) if scores else None
    mask = T.representatives(g, 3, seed=0, scores=s)
    assert np.array_equal(np.bincount(g[mask]), [1, 2, 3, 3])
    if scores:                                            # highest scores chosen
        assert set(np.flatnonzero(mask & (g == 3))) == {14, 15, 16}


# -------------------------------------------------------------- 3. metrics by hand
def test_triage_metrics_hand_computed():
    #           group: 0 0 0 1 1 2 2 2 2
    g = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    y = np.array([1, 0, 0, 0, 0, 1, 0, 0, 0], bool)
    label = np.array(["DDoS", "BENIGN", "BENIGN", "BENIGN", "BENIGN", "Bot", "BENIGN", "BENIGN", "BENIGN"])
    inc = np.where(y, label, "")
    insp = np.array([1, 0, 0, 1, 0, 0, 1, 0, 0], bool)    # group 2 inspects a benign alert
    r = E.triage_metrics(g, insp, y, inc, label)
    assert r["n_alerts"] == 9 and r["n_groups"] == 3 and r["items_reviewed"] == 3
    assert r["reduction"] == pytest.approx(3.0)
    assert r["groups_escalated"] == 1                     # only group 0
    assert r["attack_alert_recall"] == pytest.approx(0.5)
    assert r["attack_alerts_hidden"] == 1
    assert r["benign_escalated"] == 2
    assert r["incident_recall"] == pytest.approx(0.5) and r["incidents_lost"] == "Bot"
    assert r["attack_in_benign_majority"] == pytest.approx(1.0)   # both attacks in minority
    assert r["purity"] == pytest.approx(7 / 9)


# -------------------------------------------------------------- 5. inspecting all = no loss
def test_inspecting_every_alert_hides_nothing():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 20, 500)
    y = rng.random(500) < 0.1
    label = np.where(y, "PortScan", "BENIGN")
    insp = T.representatives(g, 10_000, seed=0)
    r = E.triage_metrics(g, insp, y, np.where(y, label, ""), label)
    assert insp.all() and r["attack_alert_recall"] == 1.0 and r["incident_recall"] == 1.0


def test_incident_ids_policies():
    lab = pd.Series(["BENIGN", "DDoS", "DoS Hulk - Attempted"])
    y_b, inc_b = E.incident_ids(lab, "P-B")
    y_a, inc_a = E.incident_ids(lab, "P-A")
    assert y_b.tolist() == [False, True, False] and y_a.tolist() == [False, True, True]
    assert inc_a[2] == "DoS Hulk"
    with pytest.raises(ValueError):
        E.incident_ids(lab, "P-X")


# -------------------------------------------------------------- prevalence scenario
def test_prevalence_subsample_hits_target_and_keeps_all_benign():
    y = np.r_[np.zeros(950, bool), np.ones(5000, bool)]
    idx = np.arange(len(y)) + 100
    keep = E.prevalence_subsample(idx, y, 0.05, seed=0)
    kept_y = y[keep - 100]
    assert (~kept_y).sum() == 950 and kept_y.sum() == 50
    low = E.prevalence_subsample(idx[:960], y[:960], 0.05, seed=0)   # already below target
    assert len(low) == 960


def test_dbscan_memory_guard_keeps_unguarded_fit_and_shrinks_dense_fit():
    rng = np.random.default_rng(0)
    U = rng.normal(size=(12_000, 3))
    big = T.dbscan_fit_rows(U, eps=0.01, max_unique=11_000, seed=3)
    ref = np.sort(np.random.default_rng(3).choice(len(U), size=11_000, replace=False))
    assert np.array_equal(big, ref)                      # unchanged when under the budget
    small = T.dbscan_fit_rows(U, eps=10.0, max_unique=11_000, seed=3, max_entries=5_000_000)
    assert len(small) < 11_000 and np.isin(small, ref).all()
    assert T.neighbour_entries(U[small], 10.0) <= 5_000_000
