"""P0 preprocessing, fitted on training rows only.

Steps: Protocol one-hot (fixed categories) -> signed log1p of flow statistics ->
drop columns constant on the training rows -> StandardScaler -> optional PCA.
Model inputs must not contain identifiers, time or labels; this is enforced.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src import config as C

FORBIDDEN_INPUTS = C.FORBIDDEN_INPUTS


def signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


class P0Preprocessor:
    def __init__(self, pca: float | int | None = None, random_state: int = 0):
        self.pca = pca
        self.random_state = random_state

    def _base(self, X: pd.DataFrame) -> pd.DataFrame:
        bad = FORBIDDEN_INPUTS.intersection(X.columns)
        if bad:
            raise ValueError(f"Forbidden model inputs present: {sorted(bad)}")
        cont = X.drop(columns=[C.PROTOCOL_COLUMN])
        base = pd.DataFrame(signed_log1p(cont.to_numpy(dtype=np.float64)),
                            columns=cont.columns, index=X.index)
        proto = X[C.PROTOCOL_COLUMN].to_numpy()
        for p in C.PROTOCOL_VALUES:
            base[f"Protocol_{p}"] = (proto == p).astype(np.float64)
        return base

    def fit(self, X: pd.DataFrame) -> "P0Preprocessor":
        base = self._base(X)
        self.constant_columns_ = [c for c in base.columns if base[c].nunique() <= 1]
        self.columns_ = [c for c in base.columns if c not in self.constant_columns_]
        self.scaler_ = StandardScaler().fit(base[self.columns_].to_numpy())
        self.pca_ = None
        if self.pca is not None:
            self.pca_ = PCA(n_components=self.pca, svd_solver="full",
                            random_state=self.random_state)
            self.pca_.fit(self.scaler_.transform(base[self.columns_].to_numpy()))
        return self

    def _scaled(self, X: pd.DataFrame) -> np.ndarray:
        return self.scaler_.transform(self._base(X)[self.columns_].to_numpy())

    @staticmethod
    def _chunks(X: pd.DataFrame, rows, chunk: int):
        """Yield row blocks without materialising a full copy of X.iloc[rows]."""
        rows = np.arange(len(X)) if rows is None else np.asarray(rows)
        for start in range(0, len(rows), chunk):
            yield X.iloc[rows[start:start + chunk]]

    def transform(self, X: pd.DataFrame, rows=None, chunk: int = 200_000) -> np.ndarray:
        out = []
        for block in self._chunks(X, rows, chunk):
            z = self._scaled(block)
            if self.pca_ is not None:
                z = self.pca_.transform(z)
            out.append(z.astype(np.float32))
        n_out = self.n_components if self.pca_ is not None else len(self.columns_)
        return np.vstack(out) if out else np.empty((0, n_out), dtype=np.float32)

    def residual_fraction(self, X: pd.DataFrame, rows=None, chunk: int = 200_000) -> np.ndarray:
        """Share of each row's squared norm (standardised space) discarded by PCA."""
        if self.pca_ is None:
            raise ValueError("residual_fraction requires PCA")
        out = []
        for block in self._chunks(X, rows, chunk):
            z = self._scaled(block)
            rec = self.pca_.inverse_transform(self.pca_.transform(z))
            total = np.sum(z ** 2, axis=1)
            out.append(np.sum((z - rec) ** 2, axis=1) / np.maximum(total, 1e-12))
        return np.concatenate(out) if out else np.empty(0)

    @property
    def n_components(self) -> int:
        return int(self.pca_.n_components_) if self.pca_ is not None else len(self.columns_)

    def describe(self, top_loadings: int = 5) -> dict:
        d = {"n_input_columns": len(self.columns_) + len(self.constant_columns_),
             "constant_columns_dropped": self.constant_columns_,
             "n_model_columns": len(self.columns_), "pca": None}
        if self.pca_ is not None:
            cv = np.cumsum(self.pca_.explained_variance_ratio_)
            loads = []
            for i, comp in enumerate(self.pca_.components_):
                top = np.argsort(-np.abs(comp))[:top_loadings]
                loads.append({"component": i,
                              "top": [[self.columns_[j], float(comp[j])] for j in top]})
            d["pca"] = {"requested": self.pca, "n_components": self.n_components,
                        "cumulative_variance": cv.tolist(), "top_loadings": loads}
        return d
