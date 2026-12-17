"""E8 figures, generated only from logged result files (no hand-typed numbers).

    python -m scripts.figures_e8            # all complete seeds -> results/figures/e8_*.png + .csv
    python -m scripts.figures_e8 --seeds 0  # a single seed

Seeds change the detector's fit subsample (hence the alert set), the clustering
initialisation, the analyst's draws and the 5 % resamples. Points are means over seeds;
bars show the min-max range across seeds.

F1  Trade-off: review reduction vs attack-alert recall at 5 % attack prevalence (NAT | DED).
F2  Silhouette vs attack-alert recall across the K-Means grid, per day (full alert stream).
F3  Analyst workload per day: alerts vs items to review for three triage strategies.
Every figure has a CSV table view with exactly the plotted numbers.
"""
from __future__ import annotations

import argparse
import re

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
FOOT = "CICIDS2017 (Engelen et al. 2021 corrected), Setting A, DBSCAN detector alerts at alpha = 1 %, {seeds}."

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "legend.frameon": False,
})


def complete_seeds() -> list[int]:
    """Seeds whose full (non-pilot, untagged) run exists for both NAT and DED."""
    found = [{int(d.name[4:]) for d in (C.RESULTS_DIR / "e8" / c).glob("seed*")
              if re.fullmatch(r"seed\d+", d.name) and (d / "triage.csv").exists()} for c in ("NAT", "DED")]
    return sorted(found[0] & found[1])


def load(seeds: list[int]) -> pd.DataFrame:
    frames = [pd.read_csv(C.RESULTS_DIR / "e8" / c / f"seed{s}" / "triage.csv").assign(cond=c, seed=s)
              for c in ("NAT", "DED") for s in seeds]
    return pd.concat(frames, ignore_index=True)


def seeds_text(t: pd.DataFrame, spread: str = "bars") -> str:
    s = sorted(t.seed.unique())
    return f"seed {s[0]}" if len(s) == 1 else f"seeds {', '.join(map(str, s))} (mean; {spread} = min-max across seeds)"


def across_seeds(per_seed: pd.DataFrame, keys: list[str], cols: dict[str, str]) -> pd.DataFrame:
    """Mean and min-max across seeds of per-seed values (cols: name -> 'mean'|'median' label only)."""
    g = per_seed.groupby(keys)
    out = g[list(cols)].mean()
    for c in cols:
        out[f"{c}_min"] = g[c].min()
        out[f"{c}_max"] = g[c].max()
    out["n_seeds"] = g.seed.nunique()
    return out.reset_index()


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
    per_seed = (p.groupby(["seed", "cond", "method", "param"])
                .agg(reduction=("reduction", "median"), attack_recall=("attack_alert_recall", "mean"))
                .reset_index())
    agg = across_seeds(per_seed, ["cond", "method", "param"], {"reduction": "", "attack_recall": ""})
    agg.to_csv(out / "e8_tradeoff_prev5.csv", index=False)
    multi = agg.n_seeds.max() > 1

    def bars(ax, d, colour):
        if multi:
            ax.vlines(d.reduction, d.attack_recall_min, d.attack_recall_max, color=colour, lw=1.2,
                      alpha=0.55, zorder=2)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.22, wspace=0.08)
    for ax, cond in zip(axes, ("NAT", "DED")):
        a = agg[agg.cond == cond]
        for method, colour, ls, name in [("G2", KMEANS, "-", "K-Means"), ("GR", RANDOM, "--", "Random groups")]:
            s = a[a.method == method].assign(k=lambda d: _k(d.param)).sort_values("k")
            bars(ax, s, colour)
            ax.plot(s.reduction, s.attack_recall, ls, color=colour, lw=2, marker="o", ms=6,
                    mec="white", mew=1.5, label=name, zorder=3)
            anchor = s[s.k == (200 if method == "G2" else 20)].iloc[0]
            ax.annotate(name,
                        (anchor.reduction, anchor.attack_recall),
                        xytext=(-10, 0) if method == "G2" else (0, 9), textcoords="offset points",
                        fontsize=9, color=INK, ha="right" if method == "G2" else "center",
                        va="center" if method == "G2" else "bottom", fontweight="bold")
            if method == "G2":
                for _, r in s.iterrows():
                    ax.annotate(f"K={int(r.k)}", (r.reduction, r.attack_recall), xytext=(6, 2),
                                textcoords="offset points", fontsize=7.5, color=INK_2)
        d = a[a.method == "G3"].copy()
        d["ms"] = _k(d.param)
        bars(ax, d, DBSCAN)
        ax.scatter(d.reduction, d.attack_recall, s=55, color=DBSCAN, marker="D", edgecolor="white",
                   lw=1.5, zorder=4, label="DBSCAN")
        for _, r in d.iterrows():
            left = int(r.ms) == 25            # keeps it clear of the random-groups line and label
            ax.annotate(f"DBSCAN ms={int(r.ms)}", (r.reduction, r.attack_recall),
                        xytext=(-8, -2) if left else (7, 4), textcoords="offset points", fontsize=7.5,
                        color=INK, ha="right" if left else "left", va="center" if left else "baseline")
        for method, name, mk in [("G1a", "SIEM rule (IPs, port, 5 min)", "s"), ("G1b", "SIEM rule (port, 5 min)", "^")]:
            r = a[a.method == method].iloc[0]
            bars(ax, a[a.method == method], SIEM)
            ax.scatter(r.reduction, r.attack_recall, s=60, color=SIEM, marker=mk, edgecolor="white",
                       lw=1.5, zorder=4, label=name)
            ax.annotate(name, (r.reduction, r.attack_recall), xytext=(0, -9) if method == "G1b" else (6, 4),
                        textcoords="offset points", fontsize=7.5, color=INK,
                        ha="center" if method == "G1b" else "left", va="top" if method == "G1b" else "bottom")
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
            "Per seed: mean over 4 days x 5 draws (reduction: median).",
            out / "e8_tradeoff_prev5.png", note=FOOT.format(seeds=seeds_text(t)))


# ---------------------------------------------------------------------------------- F2
def fig_silhouette(t: pd.DataFrame, out) -> None:
    p = primary(t)
    p = p[(p.stream == "full") & (p.method == "G2") & (p.cond == "NAT")].copy()
    p["k"] = _k(p.param)
    # which K has the highest silhouette, per seed and day
    top = p.loc[p.groupby(["seed", "day"]).silhouette.idxmax(), ["seed", "day", "k"]]
    p = p.merge(top.assign(is_top=True), on=["seed", "day", "k"], how="left")
    p["is_top"] = p.is_top.eq(True)
    p.to_csv(out / "e8_silhouette_vs_recall_by_seed.csv", index=False,
             columns=["seed", "day", "k", "silhouette", "attack_alert_recall", "incident_recall", "n_alerts", "is_top"])
    tab = across_seeds(p, ["day", "k"], {"silhouette": "", "attack_alert_recall": "", "incident_recall": "",
                                         "n_alerts": ""})
    tab["top_in_seeds"] = p.groupby(["day", "k"]).is_top.sum().values
    tab.to_csv(out / "e8_silhouette_vs_recall.csv", index=False)
    n_seeds = p.seed.nunique()
    p = tab
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.6), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.78, bottom=0.2, wspace=0.08)
    for ax, day in zip(axes, DAYS):
        s = p[p.day == day].sort_values("k")
        best = s.loc[s.silhouette.idxmax()]
        if n_seeds > 1:
            ax.vlines(s.silhouette, s.attack_alert_recall_min, s.attack_alert_recall_max, color=KMEANS,
                      lw=1.2, alpha=0.55, zorder=2)
        ax.scatter(s.silhouette, s.attack_alert_recall, s=50, color=KMEANS, edgecolor="white", lw=1.5, zorder=3)
        k200 = s[s.k == 200].iloc[0]
        ax.annotate("K=200", (k200.silhouette, k200.attack_alert_recall), xytext=(0, -15),
                    textcoords="offset points", fontsize=8, color=INK_2, ha="center")
        ax.scatter([best.silhouette], [best.attack_alert_recall], s=150, facecolor="none",
                   edgecolor=INK, lw=1.5, zorder=4)
        seeds_note = f"\n({int(best.top_in_seeds)}/{n_seeds} seeds)" if n_seeds > 1 else ""
        # label in the empty lower-left corner of every panel, arrow to the circled point
        ax.annotate(f"K={int(best.k)}: highest\nsilhouette{seeds_note}", (best.silhouette, best.attack_alert_recall),
                    xytext=(0.04, 0.06), textcoords="axes fraction", fontsize=8, color=INK,
                    ha="left", va="bottom",
                    arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8, shrinkA=2, shrinkB=7))
        ax.set_title(f"{day}  ({int(round(s.n_alerts.iloc[0])):,} alerts)", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Silhouette of the grouping")
        ax.set_ylim(-0.05, 1.08)
    axes[0].set_ylabel("Attack alerts escalated (share)")
    _finish(fig, "The best-looking clustering is not the safest triage",
            "K-Means on each day's alerts (NAT), one point per K in {2, 5, 10, 20, 50, 100, 200}; "
            "analyst inspects 1 random alert per group. Full alert stream.", out / "e8_silhouette_vs_recall.png",
            note=FOOT.format(seeds=seeds_text(t)) + (" Alert counts: mean over seeds." if n_seeds > 1 else ""))


# ---------------------------------------------------------------------------------- F3
def fig_workload(t: pd.DataFrame, out) -> None:
    p = primary(t)
    p = p[p.stream == "full"]
    pick = [("G0", "", "Every alert", INK_2, "o"), ("G1a", "5min", "SIEM rule (IPs, port, 5 min)", SIEM, "s"),
            ("G2", "k=200", "K-Means, K = 200", KMEANS, "o")]
    rows = []
    for seed in sorted(p.seed.unique()):
        for cond in ("NAT", "DED"):
            for day in DAYS:
                for method, param, name, _, _ in pick:
                    r = p[(p.seed == seed) & (p.cond == cond) & (p.day == day) & (p.method == method) &
                          (p.param.fillna("") == param)].iloc[0]
                    rows.append({"seed": seed, "cond": cond, "day": day, "strategy": name,
                                 "items_reviewed": r.items_reviewed, "attack_alert_recall": r.attack_alert_recall,
                                 "incident_recall": r.incident_recall, "benign_escalated": r.benign_escalated})
    tab = across_seeds(pd.DataFrame(rows), ["cond", "day", "strategy"],
                       {"items_reviewed": "", "attack_alert_recall": "", "incident_recall": "",
                        "benign_escalated": ""})
    tab.to_csv(out / "e8_workload_by_day.csv", index=False)
    multi = tab.n_seeds.max() > 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.78, bottom=0.29, wspace=0.08)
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
            rng = f" ({r.attack_alert_recall_min:.0%}-{r.attack_alert_recall_max:.0%})" if multi else ""
            ax.annotate(f"{r.attack_alert_recall:.0%}{rng} of attack alerts kept", (r.items_reviewed, y[i]),
                        xytext=(8, -14), textcoords="offset points", fontsize=7.5, color=INK_2, ha="left")
        ax.set_xscale("log")
        ax.set_yticks(y, DAYS)
        ax.set_ylim(-0.7, len(DAYS) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_title({"NAT": "With natural duplicates (NAT)", "DED": "Deduplicated (DED)"}[cond],
                     loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("Items the analyst inspects per day, log scale")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, 0.07))
    _finish(fig, "Analyst workload per day before and after triage",
            "Full alert stream (lab prevalence); analyst inspects 1 random alert per group. "
            "Labels: share of attack alerts still escalated with K-Means, K = 200.",
            out / "e8_workload_by_day.png",
            note=FOOT.format(seeds=seeds_text(t, "ranges in brackets")) + "\nEscalated groups still need investigation "
                 "(benign alerts escalated: see CSV).")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="default: every seed with complete NAT and DED results")
    args = ap.parse_args(argv)
    seeds = args.seeds or complete_seeds()
    if not seeds:
        raise SystemExit("no complete E8 seed found under results/e8/{NAT,DED}")
    out = C.RESULTS_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    t = load(seeds)
    print(f"seeds: {seeds}")
    fig_tradeoff(t, out)
    fig_silhouette(t, out)
    fig_workload(t, out)


if __name__ == "__main__":
    main()
