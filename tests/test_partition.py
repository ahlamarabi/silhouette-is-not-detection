"""Tests 7-12: partitions, TEST-A/B blocks and duplicate handling."""
import numpy as np
import pandas as pd
import pytest

from src.partition import (deduplicate, rows_in_reference, setting_a_partitions, split_test_ab,
                           subsample, time_blocks)
from tests.conftest import make_meta


@pytest.fixture
def meta():
    return make_meta({"Monday": 1000, "Tuesday": 600, "Wednesday": 400})


def test_partitions_chronological_disjoint_and_complete(meta):
    p = setting_a_partitions(meta)
    ts = meta["Timestamp"].to_numpy()
    assert ts[p["FIT"]].max() <= ts[p["CAL"]].min()
    assert ts[p["CAL"]].max() <= ts[p["MON_HOLD"]].min()
    allidx = np.concatenate(list(p.values()))
    assert len(allidx) == len(meta) == len(np.unique(allidx))        # each row exactly once
    assert (meta["Day"].to_numpy()[p["TEST"]] != "Monday").all()
    assert (len(p["FIT"]), len(p["CAL"]), len(p["MON_HOLD"])) == (600, 200, 200)


def test_partitions_reject_unsorted_meta(meta):
    with pytest.raises(ValueError):
        setting_a_partitions(meta.iloc[::-1].reset_index(drop=True))


def test_test_ab_blocks_disjoint_cover_and_alternate(meta):
    test = setting_a_partitions(meta)["TEST"]
    a, b = split_test_ab(meta, test, minutes=5)
    assert len(np.intersect1d(a, b)) == 0
    assert np.array_equal(np.sort(np.concatenate([a, b])), test)
    blocks = time_blocks(meta, test, minutes=5) % 1_000_000
    assert set(blocks[np.isin(test, a)] % 2) == {0}
    assert len(a) > 0 and len(b) > 0


def test_deduplicate_exact_first_occurrence_and_multiplicity():
    f = pd.DataFrame({"x": [1.0, 1.0, 2.0, 1.0, 1.0 + 1e-12], "y": [0.0, 0.0, 5.0, 0.0, 0.0]})
    kept, mult = deduplicate(f, np.arange(5))
    assert kept.tolist() == [0, 2, 4]                                   # near-equal row kept
    assert mult.tolist() == [3, 1, 1]


def test_deduplicate_with_label_key_keeps_conflicting_vectors():
    f = pd.DataFrame({"x": [1.0, 1.0, 1.0]})
    labels = np.array(["BENIGN", "PortScan", "BENIGN"])
    kept, _ = deduplicate(f, np.arange(3), extra_key=labels)
    assert kept.tolist() == [0, 1]


def test_deduplicate_is_within_partition_only():
    f = pd.DataFrame({"x": [1.0, 2.0, 1.0, 1.0]})
    kept, _ = deduplicate(f, np.array([2, 3]))                          # row 0 is outside
    assert kept.tolist() == [2]


def test_remove_event_duplicates_needs_same_flow_id_and_time():
    from src.partition import remove_event_duplicates
    f = pd.DataFrame({"x": [1.0, 1.0, 1.0]})
    meta = pd.DataFrame({"Flow ID": ["a", "a", "b"],
                         "Timestamp": pd.to_datetime(["2017-07-03 14:00:00"] * 3)})
    assert remove_event_duplicates(f, meta, np.arange(3)).tolist() == [0, 2]


def test_rows_in_reference_exact_and_reproducible():
    f = pd.DataFrame({"x": [1.0, 2.0, 3.0, 2.0, 3.0 + 1e-9, 9.0], "y": [0, 0, 0, 0, 0, 1.0]})
    ref, q = np.array([0, 1, 2]), np.array([3, 4, 5])
    m1 = rows_in_reference(f, ref, q)
    assert m1.tolist() == [True, False, False]
    assert np.array_equal(m1, rows_in_reference(f, ref, q))


def test_subsample_seeded_sorted_subset():
    idx = np.arange(100, 200)
    a, b = subsample(idx, 10, seed=3), subsample(idx, 10, seed=3)
    assert np.array_equal(a, b) and np.all(np.diff(a) > 0) and np.isin(a, idx).all()
