"""Tests 16-18: metric correctness, permutation sanity, label policies leave scores untouched."""
import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config as C
from src import evaluation as E
from src.partition import time_blocks
from tests.conftest import make_meta

LABELS = pd.Series([C.BENIGN, "Bot", "Bot - Attempted", C.BENIGN, "DDoS"])


def test_label_policies():
    y, keep = E.binary_target(LABELS, "P-B")
    assert y.tolist() == [False, True, False, False, True] and keep.all()
    y, keep = E.binary_target(LABELS, "P-A")
    assert y.tolist() == [False, True, True, False, True] and keep.all()
    y, keep = E.binary_target(LABELS, "P-X")
    assert keep.tolist() == [True, True, False, True, True]
    with pytest.raises(ValueError):
        E.binary_target(LABELS, "nope")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_weighted_auc_ap_match_sklearn_with_ties(seed):
    rng = np.random.default_rng(seed)
    s = np.round(rng.normal(size=2000), 1)            # many ties
    y = rng.random(2000) < 0.2
    r = E.auc_ci(s, y, np.zeros(len(s)), n_boot=0, seed=0)
    assert r["roc_auc"] == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert r["pr_auc"] == pytest.approx(average_precision_score(y, s), abs=1e-12)


def test_permuted_labels_give_chance_level():
    rng = np.random.default_rng(0)
    y = rng.random(20_000) < 0.1
    s = y * 2.0 + rng.normal(size=len(y))              # informative scores
    blocks = np.arange(len(y)) // 200
    assert E.auc_ci(s, y, blocks, 0, 0)["roc_auc"] > 0.9
    r = E.auc_ci(s, rng.permutation(y), blocks, 200, 0)
    assert abs(r["roc_auc"] - 0.5) < 0.03
    assert r["roc_auc_lo"] < 0.5 < r["roc_auc_hi"]
    f = s > np.quantile(s, 0.95)
    yp = rng.permutation(y)
    lift = E.lift_ci(f, yp, ~yp, blocks, 200, 0)
    assert lift[1] < 1.0 < lift[2]


def test_rate_and_lift_hand_computed():
    flags = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0], bool)
    is_c = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
    ben = ~is_c
    assert E.rate_ci(flags[ben], np.zeros(6), 10, 0)[0] == pytest.approx(1 / 6)
    assert E.lift_ci(flags, is_c, ben, np.arange(10), 10, 0)[0] == pytest.approx((2 / 4) / (1 / 6))


def test_threshold_and_ranking_tables_toy_and_scores_untouched():
    meta = make_meta({"Monday": 4, "Tuesday": 8})
    labels = pd.Series([C.BENIGN] * 4 + [C.BENIGN] * 5 + ["Bot", "Bot - Attempted", "Bot"])
    idx = np.arange(4, 12)
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 5.0, 0.8, 6.0])
    flags = scores > 0.85
    blocks = time_blocks(meta, idx)
    period = E.attack_period_mask(meta, labels)
    digest = hashlib.sha256(scores.tobytes()).hexdigest()
    res = {}
    for policy in E.POLICIES:
        d, c = E.threshold_tables(flags, labels, meta, idx, blocks, period, policy, n_boot=20)
        dr, cr = E.ranking_tables(scores, labels, meta, idx, blocks, policy, auc_boot=0)
        res[policy] = (d, c, dr)
    assert hashlib.sha256(scores.tobytes()).hexdigest() == digest     # same predictions everywhere
    d_b = res["P-B"][0].iloc[0]
    assert (d_b["n_benign"], d_b["n_attack"]) == (6, 2)
    assert d_b["fpr"] == pytest.approx(1 / 6) and d_b["recall"] == 1.0
    d_a = res["P-A"][0].iloc[0]
    assert (d_a["n_benign"], d_a["n_attack"], d_a["fpr"]) == (5, 3, pytest.approx(1 / 5))
    assert d_a["recall"] == pytest.approx(2 / 3)
    d_x = res["P-X"][0].iloc[0]
    assert (d_x["n_benign"], d_x["n_attack"]) == (5, 2)
    c_b = res["P-B"][1].set_index("label")
    assert c_b.loc["Bot - Attempted", "counted_as"] == "benign"
    assert res["P-X"][1].set_index("label").loc["Bot - Attempted", "counted_as"] == "excluded"
    assert res["P-A"][2].iloc[0]["roc_auc"] == pytest.approx(
        roc_auc_score(labels.iloc[idx] != C.BENIGN, scores))


def test_attack_period_mask_uses_per_class_windows():
    meta = make_meta({"Tuesday": 100}, seconds=60)
    lab = [C.BENIGN] * 100
    lab[10], lab[12], lab[80] = "FTP-Patator", "FTP-Patator", "SSH-Patator"
    m = E.attack_period_mask(meta, pd.Series(lab), margin_minutes=2)
    assert m[8:15].all() and not m[40] and m[78:83].all()
