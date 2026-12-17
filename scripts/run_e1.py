"""E1 - clean baseline, Setting A (novelty detection with a benign Monday reference).

    python -m scripts.run_e1                         # NAT and DED, seed 0, full data
    python -m scripts.run_e1 --pilot 0.1             # 10 % pilot (timing / memory)
    python -m scripts.run_e1 --pca-arms 0.90 26 none # PCA sensitivity for DBSCAN

Partitions (fixed): FIT (fit models, Sil-SEL, k-distance) / CAL (thresholds only) /
MON_HOLD (Sil-EVAL, no-drift FPR reference) / TEST = Tue-Fri (detection metrics only).
Label policies P-B / P-A / P-X are evaluated on the same scores (E6a comes for free).
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import silhouette_score

from src import config as C
from src import evaluation as E
from src.data import load_v1
from src.partition import (deduplicate, remove_event_duplicates, setting_a_partitions, subsample,
                           time_blocks)
from src.preprocess import P0Preprocessor
from src.provenance import run_metadata, write_json
from src.scorers import (DBSCANScorer, KMeansScorer, NearestNeighbourScorer, NoCorePointsError,
                         calibrate_threshold, flag, k_distance, knee_eps, select_k_by_silhouette)


def _peak_mb() -> float:
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 1e6, 1)


def _sil_eval(Z: np.ndarray, assign: np.ndarray, seed: int) -> float:
    keep = assign >= 0
    if len(np.unique(assign[keep])) < 2:
        return np.nan
    idx = np.flatnonzero(keep)
    idx = np.random.default_rng(seed).choice(idx, size=min(C.SILHOUETTE_SAMPLE, len(idx)), replace=False)
    return float(silhouette_score(Z[idx], assign[idx]))


def build_partitions(data, condition: str, pilot: float, seed: int) -> dict[str, np.ndarray]:
    parts = setting_a_partitions(data.meta)
    # D2 rule (E0: 0.1497 % > 0.1 % threshold): remove event duplicates in BOTH conditions.
    clean = remove_event_duplicates(data.features, data.meta, np.arange(len(data.labels)))
    parts = {k: np.intersect1d(v, clean, assume_unique=True) for k, v in parts.items()}
    if pilot < 1.0:
        parts = {k: subsample(v, int(len(v) * pilot), seed) for k, v in parts.items()}
    if condition == "DED":
        for k in ("FIT", "CAL", "MON_HOLD"):
            parts[k] = deduplicate(data.features, parts[k])[0]
        day = data.meta["Day"].to_numpy()
        labels = data.labels.to_numpy()   # test partitions: unique (feature vector, label)
        kept = [deduplicate(data.features, parts["TEST"][day[parts["TEST"]] == d], extra_key=labels)[0]
                for d in C.DAYS if d != "Monday"]
        parts["TEST"] = np.sort(np.concatenate(kept))
    return parts


def evaluate_model(name, arm, s_cal, s_hold, s_test, rules, data, parts, blocks_test, blocks_hold,
                   in_attack, args) -> dict[str, list[pd.DataFrame]]:
    out = {"hold": [], "day_thr": [], "cls": [], "day_rank": []}
    rank_cls = {}
    for policy in E.POLICIES:
        d_rank, c_rank = E.ranking_tables(s_test, data.labels, data.meta, parts["TEST"], blocks_test,
                                          policy, auc_boot=args.auc_boot, seed=args.seed)
        out["day_rank"].append(d_rank.assign(model=name, pca_arm=arm))
        rank_cls[policy] = c_rank
    for rule, tau in rules:
        hold = E.rate_ci(flag(s_hold, tau), blocks_hold, args.boot, args.seed)
        out["hold"].append(pd.DataFrame([{"model": name, "pca_arm": arm, "rule": rule, "tau": tau,
                                          "cal_flag_rate": float(np.mean(flag(s_cal, tau))),
                                          "mon_hold_fpr": hold[0], "mon_hold_fpr_lo": hold[1],
                                          "mon_hold_fpr_hi": hold[2]}]))
        f_test = flag(s_test, tau)
        for policy in E.POLICIES:
            d_thr, c_thr = E.threshold_tables(f_test, data.labels, data.meta, parts["TEST"], blocks_test,
                                              in_attack, policy, n_boot=args.boot, seed=args.seed)
            out["day_thr"].append(d_thr.assign(model=name, pca_arm=arm, rule=rule, tau=tau))
            out["cls"].append(E.detection_evidence(c_thr, rank_cls[policy])
                              .assign(model=name, pca_arm=arm, rule=rule, tau=tau))
    return out


def run_condition(data, condition: str, args) -> None:
    tag = f"seed{args.seed}" + (f"_pilot{args.pilot:g}" if args.pilot < 1 else "") + (f"_{args.tag}" if args.tag else "")
    out_dir = C.RESULTS_DIR / "e1" / condition / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = build_partitions(data, condition, args.pilot, args.seed)
    F = data.features
    blocks_test = time_blocks(data.meta, parts["TEST"])
    blocks_hold = time_blocks(data.meta, parts["MON_HOLD"])
    in_attack = E.attack_period_mask(data.meta, data.labels)
    sizes = {k: int(len(v)) for k, v in parts.items()}
    print(f"\n=== E1 {condition} {tag} partitions {sizes}")

    summary, describe, tables = [], {}, {"hold": [], "day_thr": [], "cls": [], "day_rank": []}
    residual = []

    def collect(res):
        for k in tables:
            tables[k].extend(res[k])

    # ------------------------------------------------------------- K-Means (no PCA)
    if "kmeans" in args.models:
        t, c = time.perf_counter(), time.process_time()
        pre = P0Preprocessor(pca=None).fit(F.iloc[parts["FIT"]])
        describe["kmeans"] = pre.describe()
        Zfit = pre.transform(F, parts["FIT"])
        ksel = select_k_by_silhouette(Zfit, ks=args.k_grid, seed=args.seed)
        ksel.to_csv(out_dir / "kmeans_k_selection.csv", index=False)
        k = int(ksel.loc[ksel["sil_sel"].idxmax(), "k"])
        km = KMeansScorer(k, args.seed).fit(Zfit)
        Zhold = pre.transform(F, parts["MON_HOLD"])
        s_cal = km.score(pre.transform(F, parts["CAL"]))
        s_hold = km.score(Zhold)
        s_test = km.score(pre.transform(F, parts["TEST"]))
        rules = [(f"alpha={a:g}", calibrate_threshold(s_cal, a)) for a in args.alphas]
        collect(evaluate_model("kmeans", "none", s_cal, s_hold, s_test, rules, data, parts,
                               blocks_test, blocks_hold, in_attack, args))
        summary.append({"model": "kmeans", "pca_arm": "none", "k": k,
                        "sil_sel": float(ksel["sil_sel"].max()),
                        "sil_eval_mon_hold": _sil_eval(Zhold, km.predict(Zhold), args.seed),
                        "n_model_dims": int(Zfit.shape[1]), "runtime_s": round(time.perf_counter() - t, 1), "cpu_s": round(time.process_time() - c, 1),
                        "peak_mb": _peak_mb()})
        del Zfit, Zhold
        print(f"  kmeans k={k} done in {summary[-1]['runtime_s']} s")

    # ------------------------------------------------- DBSCAN + 1-NN control per PCA arm
    for arm in args.pca_arms:
        pca = None if arm == "none" else (float(arm) if "." in arm else int(arm))
        t, c = time.perf_counter(), time.process_time()
        pre = P0Preprocessor(pca=pca).fit(F.iloc[parts["FIT"]])
        describe[f"dbscan_pca_{arm}"] = pre.describe()
        fit_idx = subsample(parts["FIT"], args.dbscan_sample, args.seed)
        Zs = pre.transform(F, fit_idx)
        eps, q = knee_eps(k_distance(Zs, args.min_samples))
        Zcal = pre.transform(F, parts["CAL"])
        Zhold = pre.transform(F, parts["MON_HOLD"])
        Ztest = pre.transform(F, parts["TEST"])
        if "dbscan" in args.models:
            try:
                db = DBSCANScorer(eps, args.min_samples).fit(Zs)
                s_cal, s_hold, s_test = db.score(Zcal), db.score(Zhold), db.score(Ztest)
                rules = [(f"alpha={a:g}", calibrate_threshold(s_cal, a)) for a in args.alphas]
                rules.append(("native_eps", db.native_threshold))
                collect(evaluate_model("dbscan", arm, s_cal, s_hold, s_test, rules, data, parts,
                                       blocks_test, blocks_hold, in_attack, args))
                summary.append({"model": "dbscan", "pca_arm": arm, **db.summary(), "eps_quantile": q,
                                "zero_score_share_test": float(np.mean(s_test == 0)),
                                "sil_eval_mon_hold": _sil_eval(Zhold, db.predict(Zhold), args.seed),
                                "n_model_dims": int(Zs.shape[1]),
                                "runtime_s": round(time.perf_counter() - t, 1), "cpu_s": round(time.process_time() - c, 1), "peak_mb": _peak_mb()})
            except NoCorePointsError as exc:
                summary.append({"model": "dbscan", "pca_arm": arm, "eps": eps, "failed": str(exc)})
            print(f"  dbscan pca={arm} done ({summary[-1].get('runtime_s', 'failed')} s)")
        if "nn" in args.models:
            t, c = time.perf_counter(), time.process_time()
            nn = NearestNeighbourScorer().fit(Zs)
            s_cal, s_hold, s_test = nn.score(Zcal), nn.score(Zhold), nn.score(Ztest)
            rules = [(f"alpha={a:g}", calibrate_threshold(s_cal, a)) for a in args.alphas]
            collect(evaluate_model("nn_control", arm, s_cal, s_hold, s_test, rules, data, parts,
                                   blocks_test, blocks_hold, in_attack, args))
            summary.append({"model": "nn_control", "pca_arm": arm, "n_model_dims": int(Zs.shape[1]),
                            "runtime_s": round(time.perf_counter() - t, 1), "cpu_s": round(time.process_time() - c, 1), "peak_mb": _peak_mb()})
        if pca is not None:
            res = pre.residual_fraction(F, parts["TEST"])
            residual.append(E.residual_by_class(res, data.labels, data.meta, parts["TEST"])
                            .assign(pca_arm=arm, n_components=pre.n_components))
        del Zs, Zcal, Zhold, Ztest

    pd.DataFrame(summary).to_csv(out_dir / "model_summary.csv", index=False)
    for k, name in [("hold", "mon_hold_fpr"), ("day_thr", "by_day_threshold"),
                    ("cls", "by_class"), ("day_rank", "by_day_ranking")]:
        if tables[k]:
            pd.concat(tables[k], ignore_index=True).to_csv(out_dir / f"{name}.csv", index=False)
    if residual:
        pd.concat(residual, ignore_index=True).to_csv(out_dir / "pca_residual_by_class.csv", index=False)
    write_json(out_dir / "preprocessing.json", describe)
    write_json(out_dir / "provenance.json", run_metadata({
        "experiment": "E1", "setting": "A", "condition": condition, "seed": args.seed,
        "pilot_fraction": args.pilot, "partition_sizes": sizes, "models": args.models,
        "pca_arms": args.pca_arms, "alphas": args.alphas, "k_grid": args.k_grid,
        "dbscan_sample": args.dbscan_sample, "min_samples": args.min_samples,
        "bootstrap": args.boot, "auc_bootstrap": args.auc_boot}))
    print(f"[ok] E1 {condition} results in {out_dir}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions", nargs="+", default=["NAT", "DED"], choices=["NAT", "DED"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pilot", type=float, default=1.0, help="fraction of each partition (timing pilot)")
    ap.add_argument("--models", nargs="+", default=["kmeans", "dbscan", "nn"])
    ap.add_argument("--pca-arms", nargs="+", default=[str(C.PCA_VARIANCE)])
    ap.add_argument("--alphas", nargs="+", type=float, default=list(C.ALPHAS))
    ap.add_argument("--k-grid", nargs="+", type=int, default=list(C.KMEANS_K_GRID))
    ap.add_argument("--dbscan-sample", type=int, default=C.DBSCAN_FIT_SAMPLE)
    ap.add_argument("--min-samples", type=int, default=C.DBSCAN_MIN_SAMPLES)
    ap.add_argument("--boot", type=int, default=C.BOOTSTRAP_REPLICATES)
    ap.add_argument("--auc-boot", type=int, default=200)
    ap.add_argument("--tag", default="", help="suffix for the output folder (keeps runs separate)")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    data = load_v1()
    print(f"loaded {len(data.labels):,} rows in {time.perf_counter() - t0:.0f} s (peak {_peak_mb()} MB)")
    for condition in args.conditions:
        run_condition(data, condition, args)
    print(f"total {time.perf_counter() - t0:.0f} s, peak {_peak_mb()} MB")


if __name__ == "__main__":
    main()
