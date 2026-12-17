"""Tests 1-4: the pinned V1 files and the loader (run only when the data is present)."""
import numpy as np

from src import config as C
from tests.conftest import requires_data


@requires_data
def test_checksums_match_manifest():
    from src.data import verify_checksums
    verify_checksums()          # raises on any mismatch


@requires_data
def test_known_counts():
    from src.data import load_raw_counts
    raw = load_raw_counts()
    assert raw["rows"].sum() == C.EXPECTED_TOTAL_ROWS
    mon = raw[raw["Day"] == "Monday"]
    assert mon["rows"].sum() == C.EXPECTED_MONDAY_ROWS
    assert set(mon["Label"]) == {C.BENIGN}
    assert raw.loc[raw["Label"].str.endswith(C.ATTEMPTED_SUFFIX), "rows"].sum() == C.EXPECTED_ATTEMPTED_ROWS


@requires_data
def test_loader_sorted_strictly_parsed_and_clean(v1):
    ts = v1.meta["Timestamp"]
    assert ts.notna().all()
    assert ts.is_monotonic_increasing
    assert np.isfinite(v1.features.to_numpy()).all()
    removed = int(v1.dropped_invalid["rows"].sum()) if len(v1.dropped_invalid) else 0
    assert len(v1.labels) + removed == C.EXPECTED_TOTAL_ROWS
    assert len(v1.features) == len(v1.meta) == len(v1.labels)


@requires_data
def test_model_inputs_exclude_identifiers_time_and_labels(v1):
    assert not set(v1.features.columns) & set(C.FORBIDDEN_INPUTS)
    assert C.PROTOCOL_COLUMN in v1.features.columns
