"""Setting A partitions, TEST-A/B time blocks and duplicate handling (NAT / DED).

This module never reads labels. When a test partition must be deduplicated on
(feature vector, label), the caller passes the label array as `extra_key`.
All indices are positional indices into the chronologically sorted FlowData frames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C

_DAY_CODE = {d: i for i, d in enumerate(C.DAYS)}
_BLOCK_BASE = 1_000_000


def row_hash(frame: pd.DataFrame) -> np.ndarray:
    """64-bit hash per row (pre-filter only; matches are always confirmed exactly)."""
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


def setting_a_partitions(meta: pd.DataFrame, train_day: str = "Monday",
                         fit_fraction: float = C.FIT_FRACTION,
                         cal_fraction: float = C.CAL_FRACTION) -> dict[str, np.ndarray]:
    """Chronological FIT / CAL / MON_HOLD blocks of the training day; TEST = all other days."""
    day = meta["Day"].to_numpy()
    train = np.flatnonzero(day == train_day)
    ts = meta["Timestamp"].to_numpy()[train]
    if len(ts) > 1 and not np.all(ts[1:] >= ts[:-1]):
        raise ValueError("meta must be sorted by Timestamp (use src.data.load_v1)")
    n = len(train)
    n_fit = int(round(n * fit_fraction))
    n_cal = int(round(n * cal_fraction))
    return {
        "FIT": train[:n_fit],
        "CAL": train[n_fit:n_fit + n_cal],
        "MON_HOLD": train[n_fit + n_cal:],
        "TEST": np.flatnonzero(day != train_day),
    }


def time_blocks(meta: pd.DataFrame, idx: np.ndarray,
                minutes: int = C.TEST_BLOCK_MINUTES) -> np.ndarray:
    """Block id per row: day code * 1e6 + index of the `minutes`-long block since day start."""
    m = meta.iloc[idx]
    start = m.groupby("Day")["Timestamp"].transform("min")
    k = ((m["Timestamp"] - start) // pd.Timedelta(minutes=minutes)).astype(np.int64).to_numpy()
    code = m["Day"].map(_DAY_CODE).to_numpy().astype(np.int64)
    return code * _BLOCK_BASE + k


def split_test_ab(meta: pd.DataFrame, idx: np.ndarray,
                  minutes: int = C.TEST_BLOCK_MINUTES) -> tuple[np.ndarray, np.ndarray]:
    """Alternating time blocks: even blocks -> TEST-A (oracle choice), odd -> TEST-B (scoring)."""
    k = time_blocks(meta, idx, minutes) % _BLOCK_BASE
    return idx[k % 2 == 0], idx[k % 2 == 1]


def deduplicate(features: pd.DataFrame, idx: np.ndarray,
                extra_key: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """D1 deduplication inside one partition.

    Keeps the first (earliest) occurrence of each exact feature vector, optionally
    combined with `extra_key` (full-length array, e.g. labels for test partitions).
    Returns (kept positional indices, multiplicity of each kept row).
    Equality is exact (pandas `duplicated`), not hash-based.
    """
    sub = features.iloc[idx].reset_index(drop=True)
    if extra_key is not None:
        sub = sub.assign(__extra_key=np.asarray(extra_key)[idx])
    dup = sub.duplicated(keep="first").to_numpy()
    h = row_hash(sub)
    counts = pd.Series(h).value_counts()
    multiplicity = pd.Series(h[~dup]).map(counts).to_numpy()
    return idx[~dup], multiplicity


def remove_event_duplicates(features: pd.DataFrame, meta: pd.DataFrame,
                            idx: np.ndarray) -> np.ndarray:
    """Drop D2 duplicates (identical features + Flow ID + Timestamp), keeping the first.

    Pre-registered rule: applied to BOTH conditions when D2 exceeds 0.1 % of rows
    (E0 measured 0.1497 % on V1).
    """
    key = (meta["Flow ID"].astype(str) + "|" + meta["Timestamp"].astype(str)).to_numpy()
    return deduplicate(features, idx, extra_key=key)[0]


def rows_in_reference(features: pd.DataFrame, ref_idx: np.ndarray,
                      query_idx: np.ndarray) -> np.ndarray:
    """Boolean mask over `query_idx`: does the exact feature vector occur among `ref_idx`?

    Hash pre-filter, then exact confirmation with a join on every feature column, so a
    hash collision can never create a false match.
    """
    cols = list(features.columns)
    h_ref = row_hash(features.iloc[ref_idx])
    h_q = row_hash(features.iloc[query_idx])
    cand = np.isin(h_q, h_ref)
    if not cand.any():
        return cand
    ref = features.iloc[ref_idx[np.isin(h_ref, h_q[cand])]].drop_duplicates()
    q = features.iloc[query_idx[cand]].copy()
    q["__pos"] = query_idx[cand]
    merged = q.merge(ref, on=cols, how="inner")
    return np.isin(query_idx, merged["__pos"].to_numpy())


def subsample(idx: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Seeded uniform subsample without replacement, returned in time order."""
    if n >= len(idx):
        return idx
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, size=n, replace=False))
