"""Low-level sequence utilities: run lengths, imputation methods, scaling.

Everything here is a pure function of one customer's own readings (row-wise), except where
a function explicitly takes fitted parameters - those parameters must come from training
folds only (see ``SequenceScaler``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- run lengths
def runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All runs of True in a 2-D boolean matrix.

    Returns (row, start, length) arrays, one entry per run, in row-major order.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim == 1:
        mask = mask[None, :]
    n, t = mask.shape
    padded = np.zeros((n, t + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    d = np.diff(padded, axis=1)
    sr, sc = np.nonzero(d == 1)
    _, ec = np.nonzero(d == -1)
    return sr, sc, ec - sc


def run_stats(mask: np.ndarray) -> dict[str, np.ndarray]:
    """Per-row number of runs, longest run and mean run length of True values."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim == 1:
        mask = mask[None, :]
    n = mask.shape[0]
    r, _, length = runs(mask)
    count = np.bincount(r, minlength=n)
    longest = np.zeros(n, dtype=np.int32)
    np.maximum.at(longest, r, length)
    total = np.bincount(r, weights=length, minlength=n)
    mean = np.divide(total, count, out=np.zeros(n), where=count > 0)
    return {"count": count, "longest": longest, "mean": mean}


def observed_span(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index of first and last observed reading per row (-1 if the row is all-missing)."""
    obs = ~np.isnan(X)
    any_obs = obs.any(axis=1)
    first = np.where(any_obs, obs.argmax(axis=1), -1)
    last = np.where(any_obs, X.shape[1] - 1 - obs[:, ::-1].argmax(axis=1), -1)
    return first, last


def edge_missing_mask(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks of leading and trailing missing readings (before first / after last observation)."""
    first, last = observed_span(X)
    t = np.arange(X.shape[1])[None, :]
    allnan = first < 0
    lead = (t < first[:, None]) | allnan[:, None]
    trail = (t > last[:, None]) & ~allnan[:, None]
    return lead, trail


# ----------------------------------------------------------------------------- imputation
def impute_zero(X: np.ndarray) -> np.ndarray:
    return np.nan_to_num(X, nan=0.0)


def impute_ffill(X: np.ndarray) -> np.ndarray:
    """Forward fill along time, leading gaps back-filled; all-missing rows -> 0."""
    df = pd.DataFrame(X).T.ffill().bfill()
    return np.nan_to_num(df.T.to_numpy(dtype=X.dtype), nan=0.0)


def impute_linear(X: np.ndarray) -> np.ndarray:
    """Linear interpolation between neighbours; edges take the nearest observed value."""
    out = X.copy()
    t = np.arange(X.shape[1])
    for i in range(X.shape[0]):
        row = X[i]
        ok = ~np.isnan(row)
        if ok.all():
            continue
        if not ok.any():
            out[i] = 0.0
            continue
        out[i] = np.interp(t, t[ok], row[ok])
    return out


def impute_customer_median(X: np.ndarray) -> np.ndarray:
    med = np.nanmedian(np.where(np.isnan(X).all(1, keepdims=True), 0.0, X), axis=1, keepdims=True)
    return np.where(np.isnan(X), med, X)


def impute_local_median(X: np.ndarray, window: int = 31) -> np.ndarray:
    """Centred rolling median of the customer's own observed readings; falls back to customer median."""
    roll = pd.DataFrame(X).T.rolling(window, center=True, min_periods=1).median().T.to_numpy(dtype=X.dtype)
    filled = np.where(np.isnan(X), roll, X)
    return np.where(np.isnan(filled), impute_customer_median(X), filled)


def impute_zheng2018(X: np.ndarray) -> np.ndarray:
    """Rule used by Zheng et al. (2018): mean of both neighbours if both are observed, else 0."""
    prev = np.full_like(X, np.nan)
    nxt = np.full_like(X, np.nan)
    prev[:, 1:] = X[:, :-1]
    nxt[:, :-1] = X[:, 1:]
    both = ~np.isnan(prev) & ~np.isnan(nxt)
    fill = np.where(both, (prev + nxt) / 2.0, 0.0)
    return np.where(np.isnan(X), fill, X)


IMPUTERS = {
    "zero": impute_zero,
    "zheng2018": impute_zheng2018,
    "ffill": impute_ffill,
    "linear": impute_linear,
    "customer_median": impute_customer_median,
    "local_median31": impute_local_median,
}


# ----------------------------------------------------------------------------- scaling
class SequenceScaler:
    """log1p + standardisation of daily sequences, fitted on training rows only.

    mode='global'   : one mean/std over all training readings (keeps absolute level).
    mode='customer' : each customer standardised by its own mean/std (removes level);
                      nothing is learned, so fit() is a no-op.
    clip_quantile   : optional upper clip of log1p readings at a training-set quantile,
                      a guard against rare meter spikes (e.g. 800,003 kWh in one day).
    """

    def __init__(self, mode: str = "global", log: bool = True, clip_quantile: float | None = None):
        if mode not in ("global", "customer"):
            raise ValueError(mode)
        self.mode, self.log, self.clip_quantile = mode, log, clip_quantile
        self.mean_ = self.std_ = self.clip_ = None

    def _pre(self, X: np.ndarray) -> np.ndarray:
        Z = np.log1p(np.clip(X, 0, None)) if self.log else X.astype(np.float64)
        if self.clip_ is not None:
            Z = np.minimum(Z, self.clip_)
        return Z

    def fit(self, X: np.ndarray) -> "SequenceScaler":
        Z = np.log1p(np.clip(X, 0, None)) if self.log else X.astype(np.float64)
        if self.clip_quantile is not None:
            self.clip_ = float(np.nanquantile(Z, self.clip_quantile))
            Z = np.minimum(Z, self.clip_)
        self.mean_ = float(np.nanmean(Z))
        self.std_ = float(np.nanstd(Z)) or 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = self._pre(X)
        if self.mode == "global":
            return ((Z - self.mean_) / self.std_).astype(np.float32)
        mu = np.nanmean(np.where(np.isnan(Z).all(1, keepdims=True), 0.0, Z), axis=1, keepdims=True)
        sd = np.nanstd(np.where(np.isnan(Z).all(1, keepdims=True), 0.0, Z), axis=1, keepdims=True)
        return ((Z - mu) / np.where(sd > 0, sd, 1.0)).astype(np.float32)

    def get_params(self) -> dict:
        return {"mode": self.mode, "log": self.log, "clip_quantile": self.clip_quantile,
                "mean_": self.mean_, "std_": self.std_, "clip_": self.clip_}

    @classmethod
    def from_params(cls, p: dict) -> "SequenceScaler":
        s = cls(p["mode"], p["log"], p["clip_quantile"])
        s.mean_, s.std_, s.clip_ = p["mean_"], p["std_"], p["clip_"]
        return s
