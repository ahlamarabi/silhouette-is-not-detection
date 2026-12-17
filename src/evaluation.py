"""The only module that interprets ground-truth labels. It runs after scoring.

Label policies for the V1 "- Attempted" flows (E6a):
  P-B  Attempted -> BENIGN        (Engelen et al. 2021 benchmark choice)
  P-A  Attempted -> parent attack (intent-based; NOT the original CICIDS2017 labelling)
  P-X  Attempted rows excluded

Uncertainty: flows are autocorrelated in time, so confidence intervals resample whole
time blocks (block bootstrap), never individual rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score, roc_auc_score

from src import config as C

POLICIES = ("P-B", "P-A", "P-X")
MIN_CLASS_ROWS_FOR_INFERENCE = 30


def is_attempted(labels: pd.Series) -> np.ndarray:
    return labels.str.endswith(C.ATTEMPTED_SUFFIX).to_numpy()


def base_class(labels: pd.Series) -> pd.Series:
    return labels.str.removesuffix(C.ATTEMPTED_SUFFIX)


def binary_target(labels: pd.Series, policy: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_attack, keep) for a label policy. Scores are never touched here."""
    benign = (labels == C.BENIGN).to_numpy()
    att = is_attempted(labels)
    keep = np.ones(len(labels), dtype=bool)
    if policy == "P-B":
        return ~benign & ~att, keep
    if policy == "P-A":
        return ~benign, keep
    if policy == "P-X":
        return ~benign, ~att
    raise ValueError(f"unknown policy {policy}")


def attack_period_mask(meta: pd.DataFrame, labels: pd.Series,
                       margin_minutes: int = C.ATTACK_WINDOW_MARGIN_MINUTES) -> np.ndarray:
    """Rows inside any attack class's [first, last] timestamp on that day, +/- margin.

    Windows are derived from labels and used ONLY to stratify benign FPR (quiet vs
    attack period); they never influence scoring or thresholds.
    """
    day = meta["Day"].to_numpy()
    ts = meta["Timestamp"].to_numpy()
    cls = base_class(labels).to_numpy()
    att = cls != C.BENIGN
    win = (pd.DataFrame({"Day": day[att], "cls": cls[att], "ts": ts[att]})
           .groupby(["Day", "cls"])["ts"].agg(["min", "max"]))
    margin = np.timedelta64(margin_minutes, "m")
    mask = np.zeros(len(day), dtype=bool)
    for (d, _), r in win.iterrows():
        mask |= (day == d) & (ts >= r["min"].to_datetime64() - margin) & (ts <= r["max"].to_datetime64() + margin)
    return mask


# ---------------------------------------------------------------- block bootstrap
def _block_sums(blocks: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    ub, inv = np.unique(blocks, return_inverse=True)
    return ub, [np.bincount(inv, weights=a.astype(np.float64), minlength=len(ub)) for a in arrays]


def _boot_ratio(num: np.ndarray, den: np.ndarray, n_boot: int, rng) -> np.ndarray:
    pick = rng.integers(0, len(num), size=(n_boot, len(num)))
    d = den[pick].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, num[pick].sum(axis=1) / d, np.nan)


def rate_ci(hits: np.ndarray, blocks: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    """Point estimate and 95% block-bootstrap CI of mean(hits)."""
    if len(hits) == 0:
        return np.nan, np.nan, np.nan
    _, (num, den) = _block_sums(blocks, hits, np.ones(len(hits)))
    boot = _boot_ratio(num, den, n_boot, np.random.default_rng(seed))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5]) if np.isfinite(boot).any() else (np.nan, np.nan)
    return float(hits.mean()), float(lo), float(hi)


def lift_ci(flags: np.ndarray, is_cls: np.ndarray, is_benign: np.ndarray, blocks: np.ndarray,
            n_boot: int, seed: int) -> tuple[float, float, float]:
    """lift = flag rate of a class / flag rate of same-day benign rows, with joint CI."""
    if is_cls.sum() == 0 or is_benign.sum() == 0:
        return np.nan, np.nan, np.nan
    _, (a, b, c, d) = _block_sums(blocks, flags & is_cls, is_cls, flags & is_benign, is_benign)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(a), size=(n_boot, len(a)))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (a[pick].sum(1) / b[pick].sum(1)) / (c[pick].sum(1) / d[pick].sum(1))
    boot = boot[np.isfinite(boot)]
    fpr = c.sum() / d.sum()
    point = (a.sum() / b.sum()) / fpr if fpr > 0 else np.inf
    lo, hi = np.percentile(boot, [2.5, 97.5]) if len(boot) else (np.nan, np.nan)
    return float(point), float(lo), float(hi)


def _grouped(scores: np.ndarray) -> tuple[np.ndarray, int]:
    """Group ids of tied scores, ordered from the highest score (id 0) downwards."""
    uniq, inv = np.unique(scores, return_inverse=True)
    return (len(uniq) - 1 - inv), len(uniq)


def _weighted_auc_ap(group: np.ndarray, n_groups: int, y: np.ndarray,
                     w: np.ndarray) -> tuple[float, float]:
    """Tie-aware ROC-AUC and average precision with row weights (bootstrap multiplicities).

    With unit weights these equal sklearn's roc_auc_score / average_precision_score.
    """
    pos = np.bincount(group, weights=w * y, minlength=n_groups)       # descending score
    neg = np.bincount(group, weights=w * ~y, minlength=n_groups)
    P, N = pos.sum(), neg.sum()
    if P == 0 or N == 0:
        return np.nan, np.nan
    neg_below = N - np.cumsum(neg)                                     # strictly lower scores
    auc = float(np.sum(pos * (neg_below + 0.5 * neg)) / (P * N))
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
    ap = float(np.sum((pos / P) * precision))
    return auc, ap


def auc_ci(scores: np.ndarray, y: np.ndarray, blocks: np.ndarray, n_boot: int,
           seed: int) -> dict[str, float]:
    """ROC-AUC and PR-AUC (average precision) with block-bootstrap 95% CIs."""
    out = {"roc_auc": np.nan, "roc_auc_lo": np.nan, "roc_auc_hi": np.nan,
           "pr_auc": np.nan, "pr_auc_lo": np.nan, "pr_auc_hi": np.nan}
    y = np.asarray(y, dtype=bool)
    if len(y) == 0 or y.all() or not y.any():
        return out
    group, n_groups = _grouped(np.asarray(scores, dtype=np.float64))
    out["roc_auc"], out["pr_auc"] = _weighted_auc_ap(group, n_groups, y, np.ones(len(y)))
    if n_boot <= 0:
        return out
    _, inv = np.unique(blocks, return_inverse=True)
    n_blocks = inv.max() + 1
    rng = np.random.default_rng(seed)
    roc, pr = [], []
    for _ in range(n_boot):
        block_w = np.bincount(rng.integers(0, n_blocks, size=n_blocks), minlength=n_blocks)
        a, p = _weighted_auc_ap(group, n_groups, y, block_w[inv].astype(np.float64))
        if np.isfinite(a):
            roc.append(a)
            pr.append(p)
    if roc:
        out["roc_auc_lo"], out["roc_auc_hi"] = (float(v) for v in np.percentile(roc, [2.5, 97.5]))
        out["pr_auc_lo"], out["pr_auc_hi"] = (float(v) for v in np.percentile(pr, [2.5, 97.5]))
    return out


# ---------------------------------------------------------------- detection tables
def _days(day_all: np.ndarray) -> list[str]:
    present = set(day_all)
    return [d for d in C.DAYS if d in present]


def threshold_tables(flags: np.ndarray, labels: pd.Series, meta: pd.DataFrame, idx: np.ndarray,
                     blocks: np.ndarray, in_attack_period: np.ndarray, policy: str,
                     n_boot: int = C.BOOTSTRAP_REPLICATES,
                     seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-day FPR (overall / quiet / attack period) and per-class flag rate and lift.

    `flags` and `blocks` are aligned with `idx` (test rows); `labels`, `meta` and
    `in_attack_period` are full-length.
    """
    lab = labels.iloc[idx].to_numpy()
    y_all, keep_all = binary_target(labels.iloc[idx], policy)
    day_all = meta["Day"].to_numpy()[idx]
    period = in_attack_period[idx]
    day_rows, cls_rows = [], []
    for d in _days(day_all):
        on_day = day_all == d
        m = on_day & keep_all
        benign = m & ~y_all
        fpr = rate_ci(flags[benign], blocks[benign], n_boot, seed)
        q, a = benign & ~period, benign & period
        fq = rate_ci(flags[q], blocks[q], n_boot, seed)
        fa = rate_ci(flags[a], blocks[a], n_boot, seed)
        att = m & y_all
        day_rows.append({
            "policy": policy, "day": d, "n_benign": int(benign.sum()), "n_attack": int(att.sum()),
            "prevalence": float(att.sum() / m.sum()) if m.any() else np.nan,
            "fpr": fpr[0], "fpr_lo": fpr[1], "fpr_hi": fpr[2],
            "n_benign_quiet": int(q.sum()), "fpr_quiet": fq[0], "fpr_quiet_lo": fq[1], "fpr_quiet_hi": fq[2],
            "n_benign_attack_period": int(a.sum()), "fpr_attack_period": fa[0],
            "fpr_attack_period_lo": fa[1], "fpr_attack_period_hi": fa[2],
            "recall": float(flags[att].mean()) if att.any() else np.nan})
        for cls in sorted(set(lab[on_day]) - {C.BENIGN}):
            is_c = on_day & (lab == cls)
            counted = ("excluded" if not keep_all[is_c].any()
                       else "attack" if y_all[is_c].all() else "benign")
            ref = benign & ~is_c
            sel = is_c | ref
            lift = lift_ci(flags[sel], is_c[sel], ref[sel], blocks[sel], n_boot, seed)
            n = int(is_c.sum())
            cls_rows.append({"policy": policy, "day": d, "label": cls, "counted_as": counted, "n": n,
                             "flag_rate": float(flags[is_c].mean()),
                             "lift": lift[0], "lift_lo": lift[1], "lift_hi": lift[2],
                             "descriptive_only": n < MIN_CLASS_ROWS_FOR_INFERENCE})
    return pd.DataFrame(day_rows), pd.DataFrame(cls_rows)


def ranking_tables(scores: np.ndarray, labels: pd.Series, meta: pd.DataFrame, idx: np.ndarray,
                   blocks: np.ndarray, policy: str, auc_boot: int = 200,
                   seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Threshold-free metrics: within-day ROC-AUC / PR-AUC, and per-class AUC vs same-day
    benign rows. Independent of alpha, so computed once per (model, policy)."""
    lab = labels.iloc[idx].to_numpy()
    y_all, keep_all = binary_target(labels.iloc[idx], policy)
    day_all = meta["Day"].to_numpy()[idx]
    day_rows, cls_rows = [], []
    for d in _days(day_all):
        on_day = day_all == d
        m = on_day & keep_all
        r = auc_ci(scores[m], y_all[m], blocks[m], auc_boot, seed)
        day_rows.append({"policy": policy, "day": d, **r})
        benign = m & ~y_all
        for cls in sorted(set(lab[on_day]) - {C.BENIGN}):
            is_c = on_day & (lab == cls)
            ref = benign & ~is_c
            sel = is_c | ref
            n = int(is_c.sum())
            r = auc_ci(scores[sel], is_c[sel], blocks[sel],
                       auc_boot if n >= MIN_CLASS_ROWS_FOR_INFERENCE else 0, seed)
            cls_rows.append({"policy": policy, "day": d, "label": cls, "n": n,
                             "class_roc_auc": r["roc_auc"], "class_roc_auc_lo": r["roc_auc_lo"],
                             "class_roc_auc_hi": r["roc_auc_hi"], "class_pr_auc": r["pr_auc"]})
    return pd.DataFrame(day_rows), pd.DataFrame(cls_rows)


def detection_evidence(cls_threshold: pd.DataFrame, cls_ranking: pd.DataFrame) -> pd.DataFrame:
    """Pre-registered criterion: n >= 30, class AUC CI above 0.5 AND lift CI above 1."""
    t = cls_threshold.merge(cls_ranking.drop(columns=["n"]), on=["policy", "day", "label"], how="left")
    t["detection_evidence"] = ((t["n"] >= MIN_CLASS_ROWS_FOR_INFERENCE)
                               & (t["class_roc_auc_lo"] > 0.5) & (t["lift_lo"] > 1.0))
    return t


def residual_by_class(residual: np.ndarray, labels: pd.Series, meta: pd.DataFrame,
                      idx: np.ndarray) -> pd.DataFrame:
    """PCA check: does the discarded subspace separate a class from same-day benign rows?"""
    lab = labels.iloc[idx].to_numpy()
    day = meta["Day"].to_numpy()[idx]
    rows = []
    for d in [x for x in C.DAYS if x in set(day)]:
        ben = (day == d) & (lab == C.BENIGN)
        med_b = float(np.median(residual[ben])) if ben.any() else np.nan
        for cls in sorted(set(lab[day == d]) - {C.BENIGN}):
            c = (day == d) & (lab == cls)
            y = np.concatenate([np.ones(c.sum(), bool), np.zeros(ben.sum(), bool)])
            s = np.concatenate([residual[c], residual[ben]])
            rows.append({"day": d, "label": cls, "n": int(c.sum()),
                         "median_residual_share": float(np.median(residual[c])),
                         "median_residual_share_benign": med_b,
                         "residual_auc_vs_benign": float(roc_auc_score(y, s)) if ben.any() else np.nan})
    return pd.DataFrame(rows)


# ============================================================================ E8 triage
def incident_ids(labels: pd.Series, policy: str) -> tuple[np.ndarray, np.ndarray]:
    """(y_attack, incident class) for E8. An incident is one attack class on one day.

    P-B: Attempted rows are benign; P-A: Attempted rows belong to the parent attack's
    incident. P-X is not used in E8 (an analyst cannot exclude alerts).
    """
    if policy not in ("P-B", "P-A"):
        raise ValueError("E8 uses P-B or P-A only")
    y, _ = binary_target(labels, policy)
    cls = base_class(labels).to_numpy() if policy == "P-A" else labels.to_numpy()
    return y, np.where(y, cls, "")


def triage_metrics(groups: np.ndarray, inspected: np.ndarray, y: np.ndarray,
                   incident: np.ndarray, label: np.ndarray) -> dict:
    """SOC metrics of one grouping of one day's alerts under the analyst model.

    A group is escalated iff at least one inspected alert in it is an attack; every
    other group is dismissed as a whole. `label` (full class strings) is used for purity.
    """
    groups = pd.factorize(np.asarray(groups))[0]
    y = np.asarray(y, dtype=bool)
    n, n_groups = len(groups), int(groups.max() + 1) if len(groups) else 0
    reviewed = int(inspected.sum())
    esc_g = np.bincount(groups, weights=(inspected & y).astype(float), minlength=n_groups) > 0
    esc = esc_g[groups]
    size_g = np.bincount(groups, minlength=n_groups)
    att_g = np.bincount(groups, weights=y.astype(float), minlength=n_groups)
    benign_major = (att_g / size_g < 0.5)[groups]
    inc_all = set(np.unique(incident[y]))
    inc_kept = set(np.unique(incident[y & esc]))
    codes = pd.factorize(pd.Series(label))[0]
    top = pd.DataFrame({"g": groups, "c": codes}).value_counts().groupby(level=0).max()
    n_att = int(y.sum())
    return {
        "n_alerts": n, "n_attack_alerts": n_att, "n_groups": n_groups,
        "items_reviewed": reviewed, "reduction": n / reviewed if reviewed else np.nan,
        "groups_escalated": int(esc_g.sum()),
        "attack_alert_recall": float((y & esc).sum() / n_att) if n_att else np.nan,
        "attack_alerts_hidden": int((y & ~esc).sum()),
        "benign_escalated": int((~y & esc).sum()),
        "attack_in_benign_majority": float((y & benign_major).sum() / n_att) if n_att else np.nan,
        "n_incidents": len(inc_all), "incidents_kept": len(inc_kept),
        "incident_recall": len(inc_kept) / len(inc_all) if inc_all else np.nan,
        "incidents_lost": ";".join(sorted(inc_all - inc_kept)),
        "purity": float(top.sum() / n) if n else np.nan,
        "nmi": float(normalized_mutual_info_score(codes, groups)) if n else np.nan,
    }


def prevalence_subsample(idx: np.ndarray, y: np.ndarray, target: float, seed: int) -> np.ndarray:
    """Keep every benign alert and a seeded sample of attack alerts so that attacks make up
    `target` of the stream. If the stream is already at or below `target`, keep everything.
    `y` is aligned with `idx`. This constructs an evaluation scenario; grouping stays label-free.
    """
    y = np.asarray(y, dtype=bool)
    n_ben, n_att = int((~y).sum()), int(y.sum())
    want = int(round(n_ben * target / (1.0 - target)))
    if n_att <= want:
        return np.sort(idx)
    keep_att = np.random.default_rng(seed).choice(np.flatnonzero(y), size=want, replace=False)
    return np.sort(np.concatenate([idx[~y], idx[keep_att]]))
