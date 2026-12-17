"""E8 figures, generated only from logged result files (no hand-typed numbers).

    python -m scripts.figures_e8            # -> results/figures/e8_*.png + e8_*.csv (table view)

F1  Trade-off: review reduction vs attack-alert recall at 5 % attack prevalence (NAT | DED).
F2  Silhouette vs attack-alert recall across the K-Means grid, per day (full alert stream).
F3  Analyst workload per day: alerts vs items to review for three triage strategies.
Every figure has a CSV table view with exactly the plotted numbers.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C

# Reference palette (dataviz skill), light mode. First three categorical slots validate
# all-pairs for scatter forms; slots 2-3 sit below 3:1 contrast, so every series is
# direct-labelled. Random control is a recessive grey with a dashed line (secondary cue).
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#ececec", "#c2c2c2"
KMEANS, SIEM, DBSCAN, RANDOM = "#257de0", "#f47230", "#00b894", "#9c9c9c"
DAYS = ["Tuesday", "Wednesday", "Thursday", "Friday"]
FOOT = "CICIDS2017 (Engelen et al. 2021 corrected), Setting A, DBSCAN detector alerts at alpha = 1 %, seed 0."

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "legend.frameon": False,
})


def load(seed: int) -> pd.DataFrame:
    frames = [pd.read_csv(C.RESULTS_DIR / "e8" / c / f"seed{seed}" / "triage.csv").assign(cond=c)
              for c in ("NAT", "DED")]
    return pd.concat(frames, ignore_index=True)


def primary(t: pd.DataFrame) -> pd.DataFrame:
    return t[(t.detector == "dbscan") & (t.m == 1) & (t.representative == "random") & (t.policy == "P-B")]


def _k(param: pd.Series) -> pd.Series:
    return param.str.extract(r"=(\d+)")[0].astype(float)


def _finish(fig, title: str, subtitle: str, path, note: str = FOOT) -> None:
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.18 / h, title, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 1 - 0.48 / h, subtitle, ha="left", va="top", fontsize=10, color=INK_2)
    fig.text(0.01, 0.01, note, ha="left", fontsize=8, color=INK_2)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"[ok] {path}")


# ---------------------------------------------------------------------------------- F1
def fig_tradeoff(t: pd.DataFrame, out) -> None:
    p = primary(t)
    p = p[p.stream.str.startswith("prev")]
    agg = (p.groupby(["cond", "method", "param"])
           .agg(reduction=("reduction", "median"), attack_recall=("attack_alert_recall", "mean"),
                n=("attack_alert_recall", "size")).reset_index())
    agg.to_csv(out / "e8_tradeoff_prev5.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.22, wspace=0.08)
    for ax, cond in zip(axes, ("NAT", "DED")):
        a = agg[agg.cond == cond]
        for method, colour, ls, name in [("G2", KMEANS, "-", "K-Means"), ("GR", RANDOM, "--", "Random groups")]:
            s = a[a.method == method].assign(k=lambda d: _k(d.param)).sort_values("k")
            ax.plot(s.reduction, s.attack_recall, ls, color=colour, lw=2, marker="o", ms=6,
                    mec="white", mew=1.5, label=name, zorder=3)
            anchor = s[s.k == (10 if method == "G2" else 200)].iloc[0]
            ax.annotate(name,
                        (anchor.reduction, anchor.attack_recall),
                        xytext=(-10, 0) if method == "G2" else (-4, 10), textcoords="offset points",
                        fontsize=9, color=INK, ha="right" if method == "G2" else "left",
                        va="center" if method == "G2" else "bottom", fontweight="bold")
            if method == "G2":
                for _, r in s.iterrows():
                    ax.annotate(f"K={int(r.k)}", (r.reduction, r.attack_recall), xytext=(6, 2),
                                textcoords="offset points", fontsize=7.5, color=INK_2)
        d = a[a.method == "G3"].copy()
        d["ms"] = _k(d.param)
        ax.scatter(d.reduction, d.attack_recall, s=55, color=DBSCAN, marker="D", edgecolor="white",
                   lw=1.5, zorder=4, label="DBSCAN")
        for _, r in d.iterrows():
            dy = {5: 4, 10: 4, 25: -12}[int(r.ms)]
            ax.annotate(f"DBSCAN ms={int(r.ms)}", (r.reduction, r.attack_recall), xytext=(7, dy),
                        textcoords="offset points", fontsize=7.5, color=INK)
        for method, name, mk in [("G1a", "SIEM rule (IPs, port, 5 min)", "s"), ("G1b", "SIEM rule (port, 5 min)", "^")]:
            r = a[a.method == method].iloc[0]
            ax.scatter(r.reduction, r.attack_recall, s=60, color=SIEM, marker=mk, edgecolor="white",
                       lw=1.5, zorder=4, label=name)
            ax.annotate(name, (r.reduction, r.attack_recall), xytext=(6, -12 if method == "G1b" else 4),
                        textcoords="offset points", fontsize=7.5, color=INK)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.05)
        ax.set_xlim(right=ax.get_xlim()[1] * 2.2)
        ax.set_title({"NAT": "With natural duplicates (NAT)", "DED": "Deduplicated (DED)"}[cond],
                     loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("Review reduction (alerts / items the analyst inspects), log scale")
    axes[0].set_ylabel("Attack alerts escalated (share)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8.5, bbox_to_anchor=(0.5, 0.04))
    _finish(fig, "Grouping alerts trades analyst workload against hidden attacks",
            "Streams resampled to 5 % attack alerts; analyst inspects 1 random alert per group. "
            "Mean over 4 days x 5 draws (reduction: median).",
            out / "e8_tradeoff_prev5.png")


# ---------------------------------------------------------------------------------- F2
def fig_silhouette(t: pd.DataFrame, out) -> None:
    p = primary(t)
    p = p[(p.stream == "full") & (p.method == "G2") & (p.cond == "NAT")].copy()
    p["k"] = _k(p.param)
    tab = p[["day", "k", "silhouette", "attack_alert_recall", "incident_recall", "n_alerts"]]
    tab.to_csv(out / "e8_silhouette_vs_recall.csv", index=False)
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.6), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.78, bottom=0.2, wspace=0.08)
    for ax, day in zip(axes, DAYS):
        s = p[p.day == day].sort_values("k")
        best = s.loc[s.silhouette.idxmax()]
        ax.scatter(s.silhouette, s.attack_alert_recall, s=50, color=KMEANS, edgecolor="white", lw=1.5, zorder=3)
        k200 = s[s.k == 200].iloc[0]
        ax.annotate("K=200", (k200.silhouette, k200.attack_alert_recall), xytext=(0, -15),
                    textcoords="offset points", fontsize=8, color=INK_2, ha="center")
        ax.scatter([best.silhouette], [best.attack_alert_recall], s=150, facecolor="none",
                   edgecolor=INK, lw=1.5, zorder=4)
        up = best.attack_alert_recall < 0.5
        ax.annotate(f"K={int(best.k)}: highest\nsilhouette", (best.silhouette, best.attack_alert_recall),
                    xytext=(-10, 16 if up else -30), textcoords="offset points", fontsize=8, color=INK,
                    ha="right")
        ax.set_title(f"{day}  ({int(s.n_alerts.iloc[0]):,} alerts)", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Silhouette of the grouping")
        ax.set_ylim(-0.05, 1.08)
    axes[0].set_ylabel("Attack alerts escalated (share)")
    _finish(fig, "The best-looking clustering is not the safest triage",
            "K-Means on each day's alerts (NAT), one point per K in {2, 5, 10, 20, 50, 100, 200}; "
            "analyst inspects 1 random alert per group. Full alert stream.", out / "e8_silhouette_vs_recall.png")


# ---------------------------------------------------------------------------------- F3
def fig_workload(t: pd.DataFrame, out) -> None:
    p = primary(t)
    p = p[p.stream == "full"]
    pick = [("G0", "", "Every alert", INK_2, "o"), ("G1a", "5min", "SIEM rule (IPs, port, 5 min)", SIEM, "s"),
            ("G2", "k=200", "K-Means, K = 200", KMEANS, "o")]
    rows = []
    for cond in ("NAT", "DED"):
        for day in DAYS:
            for method, param, name, _, _ in pick:
                r = p[(p.cond == cond) & (p.day == day) & (p.method == method) &
                      (p.param.fillna("") == param)].iloc[0]
                rows.append({"cond": cond, "day": day, "strategy": name, "items_reviewed": r.items_reviewed,
                             "attack_alert_recall": r.attack_alert_recall, "incident_recall": r.incident_recall,
                             "benign_escalated": r.benign_escalated})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "e8_workload_by_day.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.78, bottom=0.24, wspace=0.08)
    y = np.arange(len(DAYS))[::-1]
    for ax, cond in zip(axes, ("NAT", "DED")):
        s = tab[tab.cond == cond]
        for i, day in enumerate(DAYS):
            v = s[s.day == day].set_index("strategy").items_reviewed
            ax.plot([v.min(), v.max()], [y[i], y[i]], color=GRID, lw=2, zorder=1)
        for _, _, name, colour, mk in pick:
            v = s[s.strategy == name].set_index("day").reindex(DAYS)
            ax.scatter(v.items_reviewed, y, s=60, color=colour, marker=mk, edgecolor="white", lw=1.5,
                       zorder=3, label=name)
        for i, day in enumerate(DAYS):
            r = s[(s.day == day) & (s.strategy == "K-Means, K = 200")].iloc[0]
            ax.annotate(f"{r.attack_alert_recall:.0%} of attack alerts kept", (r.items_reviewed, y[i]),
                        xytext=(8, -14), textcoords="offset points", fontsize=7.5, color=INK_2, ha="left")
        ax.set_xscale("log")
        ax.set_yticks(y, DAYS)
        ax.set_ylim(-0.7, len(DAYS) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_title({"NAT": "With natural duplicates (NAT)", "DED": "Deduplicated (DED)"}[cond],
                     loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("Items the analyst inspects per day, log scale")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, 0.03))
    _finish(fig, "Analyst workload per day before and after triage",
            "Full alert stream (lab prevalence); analyst inspects 1 random alert per group. "
            "Labels: share of attack alerts still escalated with K-Means, K = 200.",
            out / "e8_workload_by_day.png", note=FOOT + " Escalated groups still need investigation (see CSV).")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    out = C.RESULTS_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    t = load(args.seed)
    fig_tradeoff(t, out)
    fig_silhouette(t, out)
    fig_workload(t, out)


if __name__ == "__main__":
    main()
