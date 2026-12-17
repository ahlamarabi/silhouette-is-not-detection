import numpy as np
import pandas as pd
import pytest

from src import config as C


def _data_available() -> bool:
    return all((C.DATA_DIR / n).exists() for n in C.CSV_SHA256)


requires_data = pytest.mark.skipif(not _data_available(),
                                   reason="V1 data not present; run `python -m scripts.get_data`")


@pytest.fixture(scope="session")
def v1():
    if not _data_available():
        pytest.skip("V1 data not present")
    from src.data import load_v1
    return load_v1()


def make_meta(per_day: dict[str, int], seconds: int = 30) -> pd.DataFrame:
    """Chronologically sorted synthetic metadata, `seconds` apart, one block of rows per day."""
    frames = []
    for i, (day, n) in enumerate(per_day.items()):
        start = pd.Timestamp("2017-07-03 14:00:00") + pd.Timedelta(days=i)
        frames.append(pd.DataFrame({"Day": day,
                                    "Timestamp": start + pd.to_timedelta(np.arange(n) * seconds, unit="s")}))
    return pd.concat(frames, ignore_index=True)


def make_features(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"Flow Duration": rng.exponential(1e5, n),
                         "Total Fwd Packet": rng.integers(1, 50, n).astype(float),
                         "Flow Bytes/s": rng.lognormal(5, 2, n),
                         "Constant": np.zeros(n),
                         C.PROTOCOL_COLUMN: rng.choice([6, 17], n).astype(float)})
