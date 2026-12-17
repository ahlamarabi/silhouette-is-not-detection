"""Test 20: every run records what produced it."""
import json

from src.provenance import REQUIRED_KEYS, run_metadata, write_json


def test_run_metadata_has_required_keys_and_serialises(tmp_path):
    meta = run_metadata({"experiment": "TEST", "seed": 0})
    assert all(k in meta for k in REQUIRED_KEYS)
    assert meta["dataset"]["zip_sha256"]
    assert {"numpy", "pandas", "scikit-learn"} <= set(meta["libraries"])
    write_json(tmp_path / "p.json", meta)
    assert json.loads((tmp_path / "p.json").read_text())["run"]["experiment"] == "TEST"
