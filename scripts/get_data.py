"""Acquire the pinned V1 dataset (Engelen et al. 2021) and verify every checksum.

    python -m scripts.get_data                      # download (~334 MB) and extract
    python -m scripts.get_data --zip path/to/dataset.zip   # use a local copy
"""
from __future__ import annotations

import argparse
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from src import config as C
from src.data import sha256_file, verify_checksums


def _download(url: str, dest: Path, attempts: int = 6) -> None:
    part = dest.with_suffix(".part")
    for i in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0",
                                                   **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as fh:
                if have and r.status != 206:      # server ignored the range: restart
                    fh.seek(0)
                    fh.truncate()
                shutil.copyfileobj(r, fh, length=1 << 20)
            part.replace(dest)
            return
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            print(f"  download interrupted ({exc}); retry {i}/{attempts}")
            time.sleep(min(30, 2 ** i))
    raise RuntimeError(f"could not download {url}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, help="local dataset.zip to use instead of downloading")
    args = ap.parse_args(argv)

    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        verify_checksums(C.DATA_DIR)
        print(f"[ok] all CSVs present and verified in {C.DATA_DIR}")
        return
    except (FileNotFoundError, ValueError):
        pass

    zpath = C.DATA_DIR / "dataset.zip"
    if args.zip:
        if args.zip.resolve() != zpath.resolve():
            shutil.copyfile(args.zip, zpath)
    elif not zpath.exists():
        print(f"Downloading {C.DATASET_URL}")
        _download(C.DATASET_URL, zpath)

    got = sha256_file(zpath)
    if got != C.ZIP_SHA256:
        raise ValueError(f"dataset.zip checksum mismatch: {got} (expected {C.ZIP_SHA256})")
    print("[ok] dataset.zip checksum verified")

    with zipfile.ZipFile(zpath) as z:
        names = set(z.namelist())
        for name in C.CSV_SHA256:            # extract only the expected flat file names
            if name not in names:
                raise ValueError(f"{name} missing from archive")
            with z.open(name) as src, open(C.DATA_DIR / name, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
    verify_checksums(C.DATA_DIR)
    print(f"[ok] {len(C.CSV_SHA256)} CSVs extracted and verified in {C.DATA_DIR}")


if __name__ == "__main__":
    main()
