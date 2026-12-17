"""E0 - data-quality characterisation of V1 (descriptive only).

    python -m scripts.run_e0
Writes CSV tables and provenance to results/e0/.
"""
from __future__ import annotations

import time

import pandas as pd

from src import config as C
from src.data import load_raw_counts, load_v1
from src.partition import setting_a_partitions
from src.provenance import run_metadata, write_json
from src.quality import (conflicting_labels, constant_columns, duplicate_summary,
                         partition_overlap, reconcile_with_paper)


def main(argv=None) -> None:
    t0 = time.perf_counter()
    out = C.RESULTS_DIR / "e0"
    out.mkdir(parents=True, exist_ok=True)

    raw = load_raw_counts()
    raw.to_csv(out / "label_counts_raw.csv", index=False)
    reconcile_with_paper(raw).to_csv(out / "reconciliation_with_paper.csv", index=False)

    data = load_v1()
    data.dropped_invalid.to_csv(out / "dropped_nan_inf_rows.csv", index=False)
    parts = setting_a_partitions(data.meta)

    constant_columns(data).to_csv(out / "constant_columns.csv", index=False)
    dup = duplicate_summary(data)
    dup.to_csv(out / "duplicates_within_day.csv", index=False)
    conflicting_labels(data).to_csv(out / "conflicting_label_groups.csv", index=False)
    partition_overlap(data, parts).to_csv(out / "cross_partition_overlap.csv", index=False)

    sizes = {k: int(len(v)) for k, v in parts.items()}
    summary = {
        "rows_raw": int(raw["rows"].sum()),
        "rows_after_nan_inf_removal": int(len(data.labels)),
        "nan_inf_rows_dropped": int(data.dropped_invalid["rows"].sum()) if len(data.dropped_invalid) else 0,
        "n_feature_columns": int(data.features.shape[1]),
        "setting_a_partition_sizes": sizes,
        "d1_duplicate_share_all": float(dup["d1_duplicates"].sum() / dup["rows"].sum()),
        "d2_duplicate_share_all": float(dup["d2_duplicates"].sum() / dup["rows"].sum()),
        "runtime_s": round(time.perf_counter() - t0, 1),
    }
    write_json(out / "summary.json", summary)
    write_json(out / "provenance.json", run_metadata({"experiment": "E0"}))
    print(pd.Series(summary).to_string())
    print(f"[ok] E0 tables written to {out}")


if __name__ == "__main__":
    main()
