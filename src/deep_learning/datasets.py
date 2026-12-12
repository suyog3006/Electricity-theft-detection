"""Sequence representations for neural networks.

A representation turns raw daily kWh (NaN = missing) into a float32 array (n, channels, T):

    channel 0  value: log1p(kWh), optionally spike-capped, interior gaps imputed, scaled
    channel 1  mask:  1 where the reading was missing (imputed), else 0   [if use_mask]

Leading/trailing gaps (before the first / after the last reading) are not interpolated: they are
set to the training mean (0 after global scaling) and flagged by the mask. With ``impute='mean'``
every missing step is treated that way (constant neutral fill + mask, no fabricated values). Missing readings are
never treated as zero consumption unless ``impute='zero'`` is explicitly requested as a contrast.

Only the global scaler has learned parameters; ``SequenceTransformer.fit`` must be called on
training-fold customers only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .. import features as Fe
from .. import preprocessing as P


@dataclass
class RepConfig:
    impute: str = "linear"          # linear | local_median31 | mean (constant fill) | zero
    scale: str = "global"           # global | customer
    use_mask: bool = True
    cap: str | None = None          # None | robust | zheng2sigma   (applied before log1p)
    resolution: int = 1             # 1 = daily, 7 = weekly means of the daily channels
    shuffle_time: bool = False      # control experiment: permute days within each customer

    def to_dict(self) -> dict:
        return asdict(self)


class SequenceTransformer:
    def __init__(self, cfg: RepConfig):
        self.cfg = cfg
        self.mean_: float | None = None
        self.std_: float | None = None

    def _log(self, X: np.ndarray) -> np.ndarray:
        X = Fe.cap_spikes(np.asarray(X, dtype=np.float64), self.cfg.cap)
        return np.log1p(np.clip(X, 0, None))

    def fit(self, X: np.ndarray) -> "SequenceTransformer":
        Z = self._log(X)
        self.mean_ = float(np.nanmean(Z))
        self.std_ = float(np.nanstd(Z)) or 1.0
        return self

    def transform(self, X: np.ndarray, seed: int = 0) -> np.ndarray:
        if self.mean_ is None and self.cfg.scale == "global":
            raise RuntimeError("fit the transformer on training customers first")
        Z = self._log(X)
        miss = np.isnan(Z)
        lead, trail = P.edge_missing_mask(Z)
        edge = lead | trail
        if self.cfg.impute in ("zero", "mean"):
            V = np.where(miss, 0.0, Z)
        else:
            V = P.IMPUTERS[self.cfg.impute](Z)
        if self.cfg.scale == "global":
            V = (V - self.mean_) / self.std_
            _fill_neutral(V, miss, edge, self.cfg.impute)
        else:
            Vobs = np.where(miss, np.nan, V)
            with np.errstate(all="ignore"):
                mu = np.nanmean(Vobs, 1, keepdims=True)
                sd = np.nanstd(Vobs, 1, keepdims=True)
            mu = np.nan_to_num(mu); sd = np.where(np.nan_to_num(sd) > 0, sd, 1.0)
            V = (V - mu) / sd
            _fill_neutral(V, miss, edge, self.cfg.impute)
        chans = [V]
        if self.cfg.use_mask:
            chans.append(miss.astype(np.float64))
        A = np.stack(chans, axis=1).astype(np.float32)            # (n, C, T)
        if self.cfg.shuffle_time:
            rng = np.random.default_rng(seed)
            for i in range(len(A)):
                A[i] = A[i][:, rng.permutation(A.shape[2])]
        if self.cfg.resolution > 1:
            A = aggregate(A, self.cfg.resolution)
        return A

    def get_params(self) -> dict:
        return {"cfg": self.cfg.to_dict(), "mean_": self.mean_, "std_": self.std_}

    @classmethod
    def from_params(cls, p: dict) -> "SequenceTransformer":
        t = cls(RepConfig(**p["cfg"]))
        t.mean_, t.std_ = p["mean_"], p["std_"]
        return t


def _fill_neutral(V: np.ndarray, miss: np.ndarray, edge: np.ndarray, impute: str) -> None:
    """After scaling: 'mean' sets every missing step to 0 (the training mean), other imputers only the
    leading/trailing edges; 'zero' keeps log1p(0) as an explicit (contrast) fill value."""
    if impute == "mean":
        V[miss] = 0.0
    elif impute != "zero":
        V[edge] = 0.0


def aggregate(A: np.ndarray, factor: int) -> np.ndarray:
    """Mean over non-overlapping blocks of ``factor`` time steps (end padded by edge repetition)."""
    n, c, t = A.shape
    pad = (-t) % factor
    if pad:
        A = np.concatenate([A, np.repeat(A[:, :, -1:], pad, axis=2)], axis=2)
    return A.reshape(n, c, -1, factor).mean(axis=3).astype(np.float32)


class FeatureTransformer:
    """Quantile-normal scaling + median imputation of engineered features, fitted on training rows."""

    def __init__(self):
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import QuantileTransformer
        self.pipe = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                              ("scale", QuantileTransformer(n_quantiles=200, output_distribution="normal",
                                                            subsample=100_000, random_state=42))])

    def fit(self, F):
        self.pipe.fit(F)
        return self

    def transform(self, F) -> np.ndarray:
        return np.clip(self.pipe.transform(F), -5, 5).astype(np.float32)
