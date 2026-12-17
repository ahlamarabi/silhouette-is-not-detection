"""E8 - SIEM alert triage: does grouping alerts reduce analyst work without hiding attacks?

    python -m scripts.run_e8                       # NAT and DED, DBSCAN + 1-NN alerts, seed 0
    python -m scripts.run_e8 --pilot 0.1           # 10 % pilot

Alert stream: Setting A detector (PCA 90 %, fitted on benign Monday exactly as in E1),
threshold at alpha = 1 % on CAL, applied to Tuesday-Friday. Each day is triaged separately.

Groupings (label-free): G0 none, G1a SIEM rule (Src IP, Dst IP, Dst Port, Protocol, 5 min),
G1b SIEM rule without IPs (Dst Port, Protocol, 5 min), G2 K-Means for each K, G3 DBSCAN for min_samples in {5, 10, 25} (eps at the knee),
GR random groups with the sizes of each G2 grouping.
Analyst model: m alerts inspected per group (random, or highest score); a group is escalated
iff an inspected alert is an attack. Labels are used only in src/evaluation.py, afterwards.
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd

from scripts.run_e1 import _peak_mb, build_partitions
from src import config as C
from src import evaluation as E
from src import triage as T
from src.data import load_v1
from src.partition import subsample
from src.preprocess import P0Preprocessor
from src.provenance import run_metadata, write_json
from src.scorers import (DBSCANScorer, NearestNeighbourScorer, calibrate_threshold, k_distance,
                         knee_eps)

E8_K_GRID = (2, 5, 10, 20, 50, 100, 200)
E8_M = (1, 3)
E8_POLICIES = ("P-B", "P-A")
SIEM_KEYS = {"G1a": ["Src IP", "Dst IP", "Dst Port", C.PROTOCOL_COLUMN],
             "G1b": ["Dst Port", C.PROTOCOL_COLUMN]}


def detector_alerts(data, parts, args) -> tuple[dict, dict, P0Preprocessor]:
    """Fit the E1 detectors (PCA arm 0.90) and return alert rows and scores per detector."""
    F = data.features
    pre = P0Preprocessor(pca=C.PCA_VARIANCE).fit(F.iloc[parts["FIT"]])
    fit_idx = subsample(parts["FIT"], args.dbscan_sample, args.seed)
    Zs = pre.transform(F, fit_idx)
    Zcal, Ztest = pre.transform(F, parts["CAL"]), pre.transform(F, parts["TEST"])
    eps, _ = knee_eps(k_distance(Zs, args.min_samples))
    dets = {"dbscan": DBSCANScorer(eps, args.min_samples), "nn_control": NearestNeighbourScorer()}
    alerts, info = {}, {}
    for name in args.detectors:
        model = dets[name].fit(Zs)
        tau = calibrate_threshold(model.score(Zcal), args.alpha)
        s = model.score(Ztest)
        hit = s > tau
        alerts[name] = (parts["TEST"][hit], s[hit])
        info[name] = {"tau": tau, "eps_detector": eps if name == "dbscan" else None,
                      "n_alerts": int(hit.sum())}
    return alerts, info, pre


def groupings(Z, keys_frame, ts, args, with_silhouette: bool) -> list[tuple]:
    """(method, param, groups, silhouette, eps) per grouping; eps only for G3."""
    out = [("G0", "", np.arange(len(Z)), np.nan, np.nan)]
    sil = (lambda g: T.silhouette(Z, g, args.sil_sample, args.seed)) if with_silhouette else (lambda g: np.nan)
    for name, cols in SIEM_KEYS.items():
        g = T.group_siem_rule(keys_frame[cols], ts, C.TEST_BLOCK_MINUTES)
        out.append((name, "5min", g, sil(g), np.nan))
    for k in args.k_grid:
        g = T.group_kmeans(Z, k, args.seed)
        out.append(("G2", f"k={k}", g, sil(g), np.nan))
        r = T.random_groups(g, args.seed)
        out.append(("GR", f"k={k}", r, sil(r), np.nan))
    for ms in args.g3_min_samples:
        eps = T.dbscan_eps(Z, ms, args.dbscan_sample, args.seed)
        g = T.group_dbscan(Z, eps, ms, args.dbscan_sample, args.seed)
        out.append(("G3", f"min_samples={ms}", g, sil(g), eps))
    return out


def triage_day(name, day, rows, scores, data, pre, args, stream, rep_modes) -> list[dict]:
    F = data.features
    Z = pre.transform(F, rows)
    keys = pd.concat([data.meta.iloc[rows][["Src IP", "Dst IP", "Dst Port"]].reset_index(drop=True),
                      F.iloc[rows][[C.PROTOCOL_COLUMN]].reset_index(drop=True)], axis=1)
    ts = data.meta.iloc[rows]["Timestamp"].reset_index(drop=True)
    t, c = time.perf_counter(), time.process_time()
    grp = groupings(Z, keys, ts, args, with_silhouette=(stream == "full"))
    cpu_group = time.process_time() - c
    labels = data.labels.iloc[rows].reset_index(drop=True)       # evaluation only, below
    out = []
    for method, param, g, sil, eps in grp:
        for m in E8_M:
            for rep in rep_modes:
                insp = T.representatives(g, m, args.seed, scores=scores if rep == "top_score" else None)
                for policy in E8_POLICIES:
                    y, inc = E.incident_ids(labels, policy)
                    res = E.triage_metrics(g, insp, y, inc, labels.to_numpy())
                    out.append({"detector": name, "day": day, "stream": stream, "method": method,
                                "param": param, "m": m, "representative": rep, "policy": policy,
                                "silhouette": sil, "eps": eps, **res})
    print(f"    {name} {day} {stream}: {len(rows):,} alerts, {len(grp)} groupings, "
          f"grouping cpu {cpu_group:.0f} s, wall {time.perf_counter() - t:.0f} s")
    return out


def run_condition(data, condition: str, args) -> None:
    tag = f"seed{args.seed}" + (f"_pilot{args.pilot:g}" if args.pilot < 1 else "")
    out_dir = C.RESULTS_DIR / "e8" / condition / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = build_partitions(data, condition, args.pilot, args.seed)
    print(f"\n=== E8 {condition} {tag}")
    alerts, info, pre = detector_alerts(data, parts, args)
    day_all = data.meta["Day"].to_numpy()
    rows_out, stream_info = [], []
    for name, (idx, s) in alerts.items():
        for day in [d for d in C.DAYS if d != "Monday"]:
            sel = day_all[idx] == day
            rows, sc = idx[sel], s[sel]
            if len(rows) < 2:
                continue
            y_pb, _ = E.incident_ids(data.labels.iloc[rows], "P-B")
            stream_info.append({"detector": name, "day": day, "stream": "full", "n_alerts": len(rows),
                                "n_attack_pb": int(y_pb.sum())})
            rows_out += triage_day(name, day, rows, sc, data, pre, args, "full", ("random", "top_score"))
            if name == args.prevalence_detector and args.prevalence_draws:
                for r in range(args.prevalence_draws):
                    keep = E.prevalence_subsample(np.arange(len(rows)), y_pb, args.prevalence, args.seed + r)
                    y_k = y_pb[keep]
                    stream = f"prev{args.prevalence:g}_d{r}"
                    stream_info.append({"detector": name, "day": day, "stream": stream,
                                        "n_alerts": len(keep), "n_attack_pb": int(y_k.sum())})
                    rows_out += triage_day(name, day, rows[keep], sc[keep], data, pre, args, stream,
                                           ("random",))
    pd.DataFrame(rows_out).to_csv(out_dir / "triage.csv", index=False)
    pd.DataFrame(stream_info).to_csv(out_dir / "alert_streams.csv", index=False)
    write_json(out_dir / "provenance.json", run_metadata({
        "experiment": "E8", "setting": "A", "condition": condition, "seed": args.seed,
        "pilot_fraction": args.pilot, "alpha": args.alpha, "pca": C.PCA_VARIANCE,
        "detectors": info, "k_grid": list(args.k_grid), "m": list(E8_M), "policies": list(E8_POLICIES),
        "siem_keys": SIEM_KEYS, "siem_window_minutes": C.TEST_BLOCK_MINUTES,
        "dbscan_sample": args.dbscan_sample, "min_samples": args.min_samples,
        "g3_min_samples": args.g3_min_samples, "silhouette_sample": args.sil_sample, "prevalence": args.prevalence,
        "prevalence_draws": args.prevalence_draws, "prevalence_detector": args.prevalence_detector}))
    print(f"[ok] E8 {condition} results in {out_dir} (peak {_peak_mb()} MB)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions", nargs="+", default=["NAT", "DED"], choices=["NAT", "DED"])
    ap.add_argument("--detectors", nargs="+", default=["dbscan", "nn_control"],
                    choices=["dbscan", "nn_control"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pilot", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--k-grid", nargs="+", type=int, default=list(E8_K_GRID))
    ap.add_argument("--dbscan-sample", type=int, default=C.DBSCAN_FIT_SAMPLE)
    ap.add_argument("--min-samples", type=int, default=C.DBSCAN_MIN_SAMPLES)
    ap.add_argument("--g3-min-samples", nargs="+", type=int, default=[5, 10, 25])
    ap.add_argument("--sil-sample", type=int, default=10_000)
    ap.add_argument("--prevalence", type=float, default=0.05)
    ap.add_argument("--prevalence-draws", type=int, default=5)
    ap.add_argument("--prevalence-detector", default="dbscan")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    data = load_v1()
    for condition in args.conditions:
        run_condition(data, condition, args)
    print(f"total {time.perf_counter() - t0:.0f} s, peak {_peak_mb()} MB")


if __name__ == "__main__":
    main()
