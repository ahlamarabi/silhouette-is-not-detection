"""Loading the pinned V1 dataset into three separate objects.

`features` (model inputs), `meta` (identifiers, time, day) and `labels` are returned
separately so that model-fitting code can be given features only. Labels are consumed
exclusively by `src.evaluation`.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C


@dataclass
class FlowData:
    features: pd.DataFrame   # float64 flow statistics + Protocol, NaN/inf-free
    meta: pd.DataFrame       # Flow ID, IPs, ports, Timestamp (datetime), Day, row_in_file
    labels: pd.Series        # raw V1 label strings (evaluation only)
    dropped_invalid: pd.DataFrame  # counts of NaN/inf rows removed, by Day and Label


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_checksums(data_dir: Path = C.DATA_DIR) -> None:
    for name, expected in C.CSV_SHA256.items():
        path = data_dir / name
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run `python -m scripts.get_data` first")
        got = sha256_file(path)
        if got != expected:
            raise ValueError(f"Checksum mismatch for {name}: {got} != {expected}")


META_COLUMNS = list(C.ID_COLUMNS) + ["Day", "row_in_file"]


def _read_day(path: Path, day: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Read one day and split it immediately to keep peak memory low (8 GB machines)."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    df["Day"] = day
    df["row_in_file"] = np.arange(len(df), dtype=np.int64)
    # Strict parsing: any malformed timestamp raises instead of silently becoming NaT.
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format=C.TIMESTAMP_FORMAT)
    feature_cols = [c for c in df.columns if c not in META_COLUMNS + [C.LABEL_COLUMN]]
    features = df[feature_cols].apply(pd.to_numeric, errors="coerce").astype("float64")
    return features, df[META_COLUMNS].copy(), df[C.LABEL_COLUMN].astype(str)


def load_v1(days=C.DAYS, data_dir: Path = C.DATA_DIR, verify: bool = True) -> FlowData:
    """Load V1, parse timestamps strictly, sort chronologically and drop NaN/inf rows."""
    data_dir = Path(data_dir)
    if verify:
        verify_checksums(data_dir)
    parts = [_read_day(data_dir / f"{day}-WorkingHours.csv", day) for day in days]
    features = pd.concat([p[0] for p in parts], ignore_index=True)
    meta = pd.concat([p[1] for p in parts], ignore_index=True)
    labels = pd.concat([p[2] for p in parts], ignore_index=True)
    del parts

    valid = np.isfinite(features.to_numpy()).all(axis=1)
    dropped = (pd.DataFrame({"Day": meta.loc[~valid, "Day"], "Label": labels[~valid]})
               .groupby(["Day", "Label"]).size().rename("rows").reset_index())

    # Chronological order (V1 files are not stored in time order).
    order = meta.loc[valid].sort_values(["Timestamp", "Day", "row_in_file"], kind="stable").index
    features = features.loc[order].reset_index(drop=True)
    meta = meta.loc[order].reset_index(drop=True)
    labels = labels.loc[order].reset_index(drop=True)
    return FlowData(features=features, meta=meta, labels=labels, dropped_invalid=dropped)


def load_raw_counts(data_dir: Path = C.DATA_DIR) -> pd.DataFrame:
    """Row counts per day and label straight from the CSVs (no cleaning)."""
    out = []
    for day in C.DAYS:
        lab = pd.read_csv(Path(data_dir) / f"{day}-WorkingHours.csv", usecols=[C.LABEL_COLUMN])
        vc = lab[C.LABEL_COLUMN].value_counts()
        out.append(pd.DataFrame({"Day": day, "Label": vc.index, "rows": vc.values}))
    return pd.concat(out, ignore_index=True)
