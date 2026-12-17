"""Central configuration: paths, dataset pinning and fixed protocol constants.

Every value here is part of the pre-registered protocol. Changing one changes the
experiment, so changes must be recorded in the results provenance.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "cicids2017_wtmc2021"
RESULTS_DIR = ROOT / "results"

# Engelen, Rimmer & Joosen (2021) regenerated CICIDS2017 ("V1").
DATASET_URL = "https://intrusion-detection.distrinet-research.be/WTMC2021/Dataset/dataset.zip"
ZIP_SHA256 = "4d535da19795d85376ae1397d161329e3b06fc47d9a5a68cd9be2cd7ecee0f2a"
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
CSV_SHA256 = {
    "Monday-WorkingHours.csv": "580bc5b3a48ccaa9b61d6936bb88adb00a6a069a02c974e946bd324bc09971bc",
    "Tuesday-WorkingHours.csv": "59d60eff01526b511fa575a08a9a0e241674276adf1aa07471c947f7d733e19a",
    "Wednesday-WorkingHours.csv": "820446eb19713031827a1893871e30fb9da4c3b21ad5cd15d9a2ef6686a37583",
    "Thursday-WorkingHours.csv": "3db32a8e9a4da80aa15fd0bbf69733c8de8c6e6147fe279770eec1be6c263d65",
    "Friday-WorkingHours.csv": "8bf5a79222d2a553b75fe1ee81cc3ddff89b87befaef52e62368fdb2e3a79def",
}

# Known facts of the pinned files (verified 2026-12-12); used by integrity tests.
EXPECTED_TOTAL_ROWS = 2_100_814
EXPECTED_MONDAY_ROWS = 371_749
EXPECTED_ATTEMPTED_ROWS = 9_144

# Timestamps in V1 are day-first with a 12-hour clock; rows are NOT stored in time order.
TIMESTAMP_FORMAT = "%d/%m/%Y %I:%M:%S %p"

# Columns that identify a flow or its time. Never model inputs (shortcut learning risk,
# Engelen et al. 2021, Sec. III-D); kept only as metadata for analysis.
ID_COLUMNS = ("Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp")
PROTOCOL_COLUMN = "Protocol"
PROTOCOL_VALUES = (0, 6, 17)
LABEL_COLUMN = "Label"
FORBIDDEN_INPUTS = frozenset(ID_COLUMNS) | {"Day", "row_in_file", LABEL_COLUMN}
BENIGN = "BENIGN"
ATTEMPTED_SUFFIX = " - Attempted"

# Setting A partitions of Monday (chronological): FIT / CAL / MON-HOLD.
FIT_FRACTION = 0.60
CAL_FRACTION = 0.20
TEST_BLOCK_MINUTES = 5          # TEST-A / TEST-B alternating blocks and bootstrap blocks
ATTACK_WINDOW_MARGIN_MINUTES = 5

# Model defaults (E1 baseline; E5 sweeps around them).
KMEANS_K_GRID = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30)
KMEANS_N_INIT = 3
SILHOUETTE_SAMPLE = 20_000
DBSCAN_FIT_SAMPLE = 40_000
DBSCAN_MIN_SAMPLES = 25
PCA_VARIANCE = 0.90
ALPHAS = (0.01, 0.05)
BOOTSTRAP_REPLICATES = 1_000
