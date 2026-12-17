"""E0: data-quality characterisation of V1. Descriptive only.

D1 (feature duplicate): identical values on every model-input column (flow statistics +
Protocol). D1 does NOT imply the same network event.
D2 (event duplicate, diagnostic): D1 plus identical Flow ID and Timestamp.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C
from src.data import FlowData
from src.partition import row_hash, rows_in_reference

# Engelen, Rimmer & Joosen (2021), Table I, "Final" column (effective attack flows),
# read from the paper itself. Keys are V1 label strings.
PAPER_TABLE_I_FINAL = {
    "FTP-Patator": 3973, "SSH-Patator": 2980, "DoS GoldenEye": 7567, "DoS Hulk": 158469,
    "DoS Slowhttptest": 1742, "DoS slowloris": 4001, "Heartbleed": 11,
    "Web Attack - Brute Force": 151, "Web Attack - XSS": 27, "Web Attack - Sql Injection": 12,
    "Infiltration": 32, "Bot": 738, "PortScan": 159023, "DDoS": 95123,
}
# The authors' companion site states the paper's Attempted total is wrong; correct value 9,103.
SITE_ATTEMPTED_TOTAL = 9103


def reconcile_with_paper(raw_counts: pd.DataFrame) -> pd.DataFrame:
    tot = raw_counts.groupby("Label")["rows"].sum()
    rows = [{"label": k, "v1_file_rows": int(tot.get(k, 0)), "paper_table_I_final": v,
             "difference": int(tot.get(k, 0)) - v} for k, v in PAPER_TABLE_I_FINAL.items()]
    att = int(tot[tot.index.str.endswith(C.ATTEMPTED_SUFFIX)].sum())
    rows.append({"label": "ALL Attempted", "v1_file_rows": att,
                 "paper_table_I_final": SITE_ATTEMPTED_TOTAL, "difference": att - SITE_ATTEMPTED_TOTAL})
    return pd.DataFrame(rows)


def constant_columns(data: FlowData) -> pd.DataFrame:
    rows = []
    for d in C.DAYS:
        sub = data.features[data.meta["Day"].to_numpy() == d]
        rows.append({"day": d, "constant_columns": [c for c in sub.columns if sub[c].nunique() <= 1]})
    sub = data.features
    rows.append({"day": "ALL", "constant_columns": [c for c in sub.columns if sub[c].nunique() <= 1]})
    return pd.DataFrame(rows)


def duplicate_summary(data: FlowData) -> pd.DataFrame:
    """Within-day D1 and D2 duplicate counts per label (first occurrence is not a duplicate)."""
    out = []
    for d in C.DAYS:
        on = data.meta["Day"].to_numpy() == d
        f = data.features[on].reset_index(drop=True)
        d1 = f.duplicated(keep="first").to_numpy()
        key2 = f.assign(__fid=data.meta.loc[on, "Flow ID"].to_numpy(),
                        __ts=data.meta.loc[on, "Timestamp"].to_numpy())
        d2 = key2.duplicated(keep="first").to_numpy()
        lab = data.labels[on].to_numpy()
        t = (pd.DataFrame({"label": lab, "d1": d1, "d2": d2}).groupby("label")
             .agg(rows=("d1", "size"), d1_duplicates=("d1", "sum"), d2_duplicates=("d2", "sum"))
             .reset_index())
        t.insert(0, "day", d)
        out.append(t)
    t = pd.concat(out, ignore_index=True)
    t["d1_share"] = t["d1_duplicates"] / t["rows"]
    t["d2_share"] = t["d2_duplicates"] / t["rows"]
    return t


def conflicting_labels(data: FlowData) -> pd.DataFrame:
    """Within-day D1 groups carrying more than one label (hash grouping, exact confirmation)."""
    out = []
    for d in C.DAYS:
        on = data.meta["Day"].to_numpy() == d
        f = data.features[on].reset_index(drop=True)
        g = pd.DataFrame({"h": row_hash(f), "label": data.labels[on].to_numpy()})
        n_lab = g.groupby("h")["label"].nunique()
        for h in n_lab[n_lab > 1].index:
            members = np.flatnonzero(g["h"].to_numpy() == h)
            if len(f.iloc[members].drop_duplicates()) != 1:   # hash collision: not a real group
                continue
            labs = g["label"].iloc[members]
            out.append({"day": d, "labels": " | ".join(sorted(labs.unique())), "rows": len(members)})
    if not out:
        return pd.DataFrame(columns=["day", "labels", "groups", "rows"])
    t = pd.DataFrame(out)
    return t.groupby(["day", "labels"]).agg(groups=("rows", "size"), rows=("rows", "sum")).reset_index()


def partition_overlap(data: FlowData, parts: dict[str, np.ndarray]) -> pd.DataFrame:
    """Share of query rows whose exact feature vector occurs in the reference partition.

    Reported, never removed: a benign test flow identical to a Monday flow is normal.
    Attack rows identical to FIT vectors bound the recall any feature-based detector can reach.
    """
    day = data.meta["Day"].to_numpy()
    queries = {"CAL": parts["CAL"], "MON_HOLD": parts["MON_HOLD"]}
    for d in C.DAYS:
        if d != "Monday":
            queries[d] = parts["TEST"][day[parts["TEST"]] == d]
    rows = []
    for ref_name in ("FIT", "CAL"):
        for q_name, q_idx in queries.items():
            if q_name == ref_name or (ref_name == "CAL" and q_name in ("CAL", "MON_HOLD")):
                continue
            hit = rows_in_reference(data.features, parts[ref_name], q_idx)
            lab = data.labels.iloc[q_idx].to_numpy()
            t = (pd.DataFrame({"label": lab, "hit": hit}).groupby("label")
                 .agg(rows=("hit", "size"), in_reference=("hit", "sum")).reset_index())
            t.insert(0, "query", q_name)
            t.insert(0, "reference", ref_name)
            rows.append(t)
    t = pd.concat(rows, ignore_index=True)
    t["share_in_reference"] = t["in_reference"] / t["rows"]
    return t
