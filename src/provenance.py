"""Run provenance: every result file is accompanied by what produced it."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from src import config as C

REQUIRED_KEYS = ("created_utc", "python", "libraries", "git", "dataset", "protocol", "run")


def git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=C.ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": None if status is None else bool(status)}


def run_metadata(run: dict) -> dict:
    protocol = {k: getattr(C, k) for k in dir(C) if k.isupper() and k not in ("ROOT", "DATA_DIR", "RESULTS_DIR")}
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "git": git_state(),
        "dataset": {"url": C.DATASET_URL, "zip_sha256": C.ZIP_SHA256, "csv_sha256": C.CSV_SHA256},
        "protocol": protocol,
        "run": run,
    }


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (np.ndarray,)):
            return o.tolist()
        if isinstance(o, (frozenset, set, tuple)):
            return sorted(o) if isinstance(o, (set, frozenset)) else list(o)
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, cls=_Encoder, indent=2), encoding="utf-8")
