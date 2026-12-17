# Silhouette Is Not Detection

**How feature leakage and data quality shape the evaluation of unsupervised network intrusion
detection on CICIDS2017**

This study grew out of a team project in which we explored clustering (K-Means, DBSCAN) for
SOC alert reduction on CICIDS2017
([team repository](https://github.com/noorhayssan-bot/SIEM-Alert-Reduction)). This repository is an
independent follow-up: it asks how such unsupervised results *should be evaluated*, and whether
grouping SIEM alerts actually reduces analyst workload without hiding attacks.

The alert-reduction setting grouped attack alerts only. This study first asks a *detection*
question on full network traffic (benign and attack flows together), then studies alert triage
on the resulting alert stream (E8).

## Research question

On CICIDS2017, how strongly do feature choices and dataset-quality issues change the measured
performance of K-Means and DBSCAN, and do internal clustering metrics (silhouette) track actual
detection performance?

## Dataset

The primary dataset is the **corrected CICIDS2017** released by Engelen, Rimmer & Joosen (2021),
*Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study*, IEEE SPW,
DOI 10.1109/SPW53761.2021.00009. It fixes CICFlowMeter's TCP flow termination ("TCP appendices")
and labels payload-free attack flows as `"<attack> - Attempted"`.

- Source: <https://intrusion-detection.distrinet-research.be/WTMC2021/>
- Pinned by SHA-256 (archive and each CSV) in [`src/config.py`](src/config.py)
- 2,100,814 flows over 5 days, 84 columns, 9,144 Attempted flows
- Never committed to git; `python -m scripts.get_data` downloads and verifies it

The original CICIDS2017 `MachineLearningCSV` release (no flow identifiers, no Attempted labels)
is not used by the current pipeline; a side-by-side comparison with it is planned for E0.
E0 currently reconciles the corrected data with Table I of Engelen et al. (2021).

## How benign and attack traffic are used

| Partition | Content | Used for |
|---|---|---|
| FIT (first 60 % of Monday) | Benign only | Fitting preprocessing and models |
| CAL (next 20 % of Monday) | Benign only | Setting the alert threshold (false-positive budget alpha) |
| MON-HOLD (last 20 % of Monday) | Benign only | Checking the false-positive rate on unseen benign traffic |
| TEST (Tuesday-Friday) | Benign **and** attacks | Detection metrics, false positives per day, per-class evidence |

Models never see an attack or a label while fitting. Benign traffic on the test days is what makes
false-positive rates, precision-type metrics and per-class lift measurable. Because the benign
traffic itself changes from Monday to the other days, false positives are reported per day and
split into quiet periods and attack periods, so distribution shift is not mistaken for detection.

## Method (pre-registered protocol, implemented parts)

| Element | Choice |
|---|---|
| Setting A | Novelty detection: fit on benign Monday traffic (chronological split above), test on Tuesday-Friday |
| Model inputs | 77 flow statistics + one-hot Protocol. Flow ID, IPs, ports, timestamp and labels are **never** inputs (enforced by tests) |
| Preprocessing | Drop NaN/inf rows; drop columns constant on FIT; signed log1p; StandardScaler fitted on FIT; PCA (DBSCAN only) fitted on FIT |
| Scores | K-Means: distance to nearest centroid. DBSCAN: distance to nearest core point (native rule: `> eps`). Control: 1-NN distance, no clustering |
| Parameter selection | Label-free: K by silhouette on FIT; eps at the knee of the k-distance curve on FIT |
| Thresholds | (1 - alpha) quantile of CAL scores, alpha in {1 %, 5 %}; DBSCAN also with its native eps rule |
| Duplicates | Two conditions: **NAT** (natural frequencies) and **DED** (exact feature duplicates removed within each partition; test partitions on feature vector + label). Event duplicates (same features + Flow ID + timestamp) removed in both, by a pre-registered rule triggered in E0 |
| Label policies | P-B: Attempted -> benign; P-A: Attempted -> attack; P-X: Attempted excluded. Same scores, different labels |
| PCA sensitivity | DBSCAN and 1-NN with PCA at 90 % variance, 26 components, and no PCA; per-class check of the variance PCA discards |
| Metrics | Per-day FPR (quiet vs attack periods), within-day ROC-AUC and PR-AUC, per-class flag rate and lift; 95 % CIs by 5-minute block bootstrap |
| Evidence of detection | For a class with n >= 30: class-vs-benign AUC CI above 0.5 **and** lift CI above 1 |
| Runtime | Wall-clock and process CPU time are both logged; CPU time is the one to compare |

Labels are read only in [`src/evaluation.py`](src/evaluation.py), after scoring.

## E8: SIEM alert triage for SOC analysts

The detector's alerts (alpha = 1 %) are grouped per day so an analyst reviews groups instead of
individual alerts. Groupings are label-free: SIEM aggregation rule (Src IP, Dst IP, Dst Port,
Protocol, 5 min; and a variant without IPs), K-Means for K in {2, ..., 200}, DBSCAN for
min_samples in {5, 10, 25}, and random groups with the same sizes as a control.

Analyst model: the analyst inspects m in {1, 3} alerts per group (random or highest score); a group
is escalated if an inspected alert is an attack, otherwise dismissed as a whole. Reported: review
items, reduction factor, attack-alert recall, incident recall (incident = attack class x day),
benign alerts escalated, attacks hidden in dismissed groups. Because about 25 % of CICIDS2017 test
flows are attacks, the analysis is repeated on streams resampled to 5 % attack alerts.

Seeds 0, 1 and 2 are run. A seed changes the detector's fit subsample (hence the alert set itself),
the clustering initialisation, the analyst's draws and the 5 % resamples; figures show the mean
over seeds with the min-max range.

Memory guard: on dense alert streams sklearn's DBSCAN can need more than 8 GB to store its
eps-neighbourhoods. If they would exceed 150 million entries, the DBSCAN triage fit subsample is
shrunk (a prefix of the same seeded draw) and the run log says so. Below that limit the fit is
unchanged. The guard was added after seed 0 and NAT seed 1 had run; it was triggered in the later
runs only for DBSCAN triage (G3) on the full Wednesday and Friday streams. Those G3 full-stream
values are therefore not strictly comparable across seeds; the 5 % streams, K-Means, the SIEM rules
and the random control are unaffected.

## Status

| Experiment | Status |
|---|---|
| E0 data-quality characterisation | Run |
| E1 baseline, Setting A (K-Means, DBSCAN, 1-NN control; NAT and DED; label policies), seed 0 | Run |
| E1 PCA sensitivity (26 components, no PCA), NAT, seed 0 | Run |
| E5 parameter sensitivity and stability over seeds | Not yet |
| E7 silhouette-based selection vs detection, within equivalent groups | Not yet |
| E3 controlled feature injection | Not yet |
| E1 Setting B (exploratory clustering of mixed traffic) | Not yet |
| E8 SIEM alert triage (grouping alerts for SOC analysts), NAT and DED, seeds 0-2 | Run |

Results are preliminary until the seed and sensitivity runs are complete. No result is reported
in this README by hand: all numbers come from files under `results/`, each written together with
a `provenance.json` (library versions, git commit, data checksums, full protocol constants).

## Results files

```
results/e0/                         data-quality tables (duplicates, conflicts, overlaps, paper reconciliation)
results/e1/{NAT,DED}/seed<N>[_tag]/
  model_summary.csv                 selected parameters, silhouette, dimensions, runtime
  kmeans_k_selection.csv            silhouette per K on FIT (label-free selection)
  mon_hold_fpr.csv                  false-positive rate on held-out benign Monday
  by_day_threshold.csv              per-day FPR (overall / quiet / attack period) and recall
  by_day_ranking.csv                per-day ROC-AUC and PR-AUC with CIs
  by_class.csv                      per-class flag rate, lift, AUC, evidence flag
  pca_residual_by_class.csv         what PCA discards, per class
  preprocessing.json, provenance.json
```

## Reproduce

```bash
conda env create -f environment.yml   # or: pip install -r requirements.txt
python -m scripts.get_data            # ~334 MB download, checksum-verified
python -m pytest                      # must pass before any result is accepted
python -m scripts.run_e0              # data-quality tables -> results/e0/
python -m scripts.run_e1 --pilot 0.1  # timing pilot
python -m scripts.run_e1              # full E1 (NAT + DED)
python -m scripts.run_e1 --conditions NAT --models dbscan nn \
       --pca-arms 26 none --tag pca_sensitivity          # PCA sensitivity
python -m scripts.run_e8 --seed 0     # E8 alert triage -> results/e8/ (repeat for seeds 1, 2)
python -m scripts.figures_e8          # E8 figures over all complete seeds -> results/figures/
```

`python main.py` runs data download, E0 and E1 in sequence (`--pilot` for the 10 % version).
Developed on an 8 GB RAM laptop. On Windows, set `OMP_NUM_THREADS=2` to avoid a known
scikit-learn KMeans/MKL memory-leak warning.

## Layout

```
src/        config, data loading, partitions & duplicates, preprocessing, scorers,
            evaluation (only module reading labels), E0 quality tables, provenance,
            triage (E8 alert grouping, label-free)
scripts/    get_data, run_e0, run_e1, run_e8, figures_e8
tests/      integrity, leakage, partitions, scorers, metrics, provenance
```

## Limitations (by design)

One benign training day (about 8 hours); attack-period windows derived from labels (evaluation
only); a single 2017 laboratory dataset; rare classes (Heartbleed 11, SQL injection 12, XSS 27,
Infiltration 32 flows) are reported descriptively only.

## References

- Engelen, G., Rimmer, V., & Joosen, W. (2021). Troubleshooting an Intrusion Detection Dataset:
  the CICIDS2017 Case Study. IEEE Security and Privacy Workshops, 7-12.
- Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). Toward generating a new intrusion
  detection dataset and intrusion traffic characterization. ICISSP, 108-116.
- Arp, D., et al. (2022). Dos and Don'ts of Machine Learning in Computer Security. USENIX Security.
- Flood, R., Engelen, G., Aspinall, D., & Desmet, L. (2024). Bad Design Smells in Benchmark NIDS
  Datasets. IEEE EuroS&P, 658-675.
