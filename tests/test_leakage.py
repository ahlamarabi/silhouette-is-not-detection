"""Tests 4-6: no labels, identifiers or evaluation data can reach model fitting."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.preprocess import P0Preprocessor, signed_log1p
from tests.conftest import make_features

SRC = Path(__file__).resolve().parents[1] / "src"
MODEL_SIDE = ["preprocess.py", "scorers.py", "partition.py", "triage.py"]


@pytest.mark.parametrize("module", MODEL_SIDE)
def test_model_side_modules_never_read_labels(module):
    text = (SRC / module).read_text(encoding="utf-8")
    assert "LABEL_COLUMN" not in text
    assert not re.search(r"""["']Label["']""", text)
    assert not re.search(r"\.labels\b", text)            # FlowData.labels (not sklearn .labels_)
    assert not re.search(r"^\s*(from\s+src(\.evaluation|\s+import\s+.*\bevaluation\b)|import\s+src\.evaluation)",
                         text, flags=re.MULTILINE)


@pytest.mark.parametrize("bad", ["Label", "Src IP", "Dst Port", "Timestamp", "Flow ID", "Day"])
def test_preprocessor_rejects_forbidden_inputs(bad):
    X = make_features(50).assign(**{bad: 1.0})
    with pytest.raises(ValueError):
        P0Preprocessor().fit(X)


def test_preprocessor_parameters_depend_only_on_fit_rows():
    X = make_features(400, seed=1)
    fit_rows, other = np.arange(200), np.arange(200, 400)
    a = P0Preprocessor().fit(X.iloc[fit_rows])
    X2 = X.copy()
    X2.iloc[other, 0] *= 1000.0                           # perturb non-fit rows only
    b = P0Preprocessor().fit(X2.iloc[fit_rows])
    np.testing.assert_array_equal(a.scaler_.mean_, b.scaler_.mean_)
    np.testing.assert_array_equal(a.transform(X, fit_rows), b.transform(X2, fit_rows))
    expected = signed_log1p(X.iloc[fit_rows]["Flow Duration"].to_numpy()).mean()
    assert a.scaler_.mean_[a.columns_.index("Flow Duration")] == pytest.approx(expected)


def test_constant_columns_dropped_on_fit_rows():
    X = make_features(100)
    pre = P0Preprocessor().fit(X)
    assert "Constant" in pre.constant_columns_
    assert "Protocol_0" in pre.constant_columns_           # protocol 0 absent from fit rows
    assert pre.transform(X).shape[1] == len(pre.columns_)


def test_pca_records_components_and_variance():
    pre = P0Preprocessor(pca=0.9).fit(make_features(300))
    d = pre.describe()
    assert d["pca"]["n_components"] == pre.n_components >= 1
    assert d["pca"]["cumulative_variance"][-1] >= 0.9 - 1e-9
    r = pre.residual_fraction(make_features(50, seed=3))
    assert ((r >= 0) & (r <= 1 + 1e-9)).all()
