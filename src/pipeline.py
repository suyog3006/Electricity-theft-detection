"""The complete, saved prediction pipeline used by evaluation and by the app.

raw daily kWh (n, 1035; NaN = missing, aligned to the training calendar)
    → component models (LightGBM on engineered features and/or a PyTorch network on sequences)
    → weighted mean of component probabilities = theft-risk score
    → risk flag = score ≥ threshold (chosen on out-of-fold predictions, DECISIONS D-threshold)

Everything a component needs (feature columns, fitted scalers, architecture config, weights) is saved
in ``models/final/`` as JSON / LightGBM text / PyTorch state dict - no pickled Python objects, so the
app can load it without executing arbitrary code. Preprocessing is the same code used in training
(``src.features.build_features`` and ``src.deep_learning.datasets.SequenceTransformer``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import features as Fe

ROOT = Path(__file__).resolve().parents[1]
FINAL_DIR = ROOT / "models" / "final"


def align_to_calendar(values: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    """Re-order / re-index a wide frame of daily readings (date-like column names) onto ``dates``.

    Unknown dates are dropped, absent dates become NaN, non-numeric cells become NaN. Negative
    readings are rejected because they never occur in valid data.
    """
    cols = pd.to_datetime(pd.Index(values.columns.astype(str)), errors="coerce")
    keep = ~cols.isna()
    if keep.sum() == 0:
        raise ValueError("no date-like columns found")
    v = values.loc[:, keep].apply(pd.to_numeric, errors="coerce")
    v.columns = cols[keep]
    v = v.T.groupby(level=0).mean().T                    # tolerate duplicated dates
    X = v.reindex(columns=dates).to_numpy(dtype=np.float64)
    if np.nanmin(np.where(np.isnan(X), 0, X)) < 0:
        raise ValueError("negative consumption values are not valid")
    return X


def read_customer_table(raw: pd.DataFrame, dates: pd.DatetimeIndex) -> tuple[list[str], np.ndarray]:
    """Wide customer table (one row per customer, one column per day) -> (names, readings on ``dates``).

    The first column names the customers unless it is itself a date. Other non-date columns (for
    example an SGCC-style ``FLAG`` label) are ignored: nothing but daily readings reaches the model.
    """
    if raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError("the file has no rows or no columns")
    first = str(raw.columns[0])
    first_is_date = pd.notna(pd.to_datetime(pd.Index([first]), errors="coerce")[0])
    if first_is_date:
        return [f"row {i + 1}" for i in range(len(raw))], align_to_calendar(raw, dates)
    return raw.iloc[:, 0].astype(str).tolist(), align_to_calendar(raw.iloc[:, 1:], dates)


# ----------------------------------------------------------------------------- components
class LGBMComponent:
    kind = "lightgbm"

    def __init__(self, booster, columns: list[str]):
        self.booster, self.columns = booster, list(columns)

    @classmethod
    def from_classifier(cls, clf, columns):
        return cls(clf.booster_, columns)

    def features(self, X: np.ndarray, dates: pd.DatetimeIndex) -> pd.DataFrame:
        return Fe.build_features(X, dates)[self.columns]

    def predict_proba(self, X, dates, F: pd.DataFrame | None = None) -> np.ndarray:
        F = self.features(X, dates) if F is None else F[self.columns]
        return self.booster.predict(F)

    def contributions(self, X, dates, F: pd.DataFrame | None = None) -> pd.DataFrame:
        """TreeSHAP contributions in log-odds (LightGBM pred_contrib); last column = expected value."""
        F = self.features(X, dates) if F is None else F[self.columns]
        c = self.booster.predict(F, pred_contrib=True)
        return pd.DataFrame(c, columns=self.columns + ["_base"], index=F.index)

    def save(self, d: Path, name: str) -> dict:
        self.booster.save_model(str(d / f"{name}.txt"))
        return {"kind": self.kind, "file": f"{name}.txt", "columns": self.columns}

    @classmethod
    def load(cls, d: Path, spec: dict):
        import lightgbm as lgb
        return cls(lgb.Booster(model_file=str(d / spec["file"])), spec["columns"])


class NNComponent:
    kind = "nn"

    def __init__(self, arch: str, model_cfg: dict, state_dict, seq_params: dict,
                 feat_columns: list[str] | None = None, feat_params: dict | None = None):
        from .deep_learning.datasets import SequenceTransformer
        from .deep_learning.models import build_model
        self.arch, self.model_cfg = arch, model_cfg
        self.model = build_model(arch, model_cfg)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.seq = SequenceTransformer.from_params(seq_params)
        self.feat_columns = feat_columns
        self.feat_params = feat_params

    def _feature_matrix(self, X, dates, F=None):
        if not self.feat_columns:
            return None
        F = Fe.build_features(X, dates) if F is None else F
        Z = F[self.feat_columns].to_numpy(dtype=np.float64)
        p = self.feat_params                      # median impute + quantile→normal (fitted on training rows)
        Z = np.where(np.isnan(Z), np.asarray(p["median"])[None, :], Z)
        out = np.empty_like(Z)
        from scipy.stats import norm
        for j in range(Z.shape[1]):
            q = np.asarray(p["quantiles"][j]); refs = np.asarray(p["references"])
            u = np.interp(Z[:, j], q, refs)
            # average of forward/backward interpolation, as sklearn does
            u = 0.5 * (u - np.interp(-Z[:, j], -q[::-1], -refs[::-1]))
            u[Z[:, j] + 1e-7 > q[-1]] = 1.0             # sklearn's BOUNDS_THRESHOLD rule
            u[Z[:, j] - 1e-7 < q[0]] = 0.0
            out[:, j] = norm.ppf(np.clip(u, 1e-7, 1 - 1e-7))
        return np.clip(out, -5, 5).astype(np.float32)

    def tensors(self, X, dates, F=None):
        return self.seq.transform(X), self._feature_matrix(X, dates, F)

    def predict_proba(self, X, dates, F=None) -> np.ndarray:
        from .deep_learning.training import predict_proba
        A, Fm = self.tensors(X, dates, F)
        return predict_proba(self.model.to(_device()), A, Fm)

    def save(self, d: Path, name: str) -> dict:
        import torch
        torch.save(self.model.state_dict(), d / f"{name}.pt")
        return {"kind": self.kind, "file": f"{name}.pt", "arch": self.arch, "model_cfg": self.model_cfg,
                "seq_params": self.seq.get_params(), "feat_columns": self.feat_columns,
                "feat_params": self.feat_params}

    @classmethod
    def load(cls, d: Path, spec: dict):
        import torch
        sd = torch.load(d / spec["file"], map_location="cpu", weights_only=True)
        return cls(spec["arch"], spec["model_cfg"], sd, spec["seq_params"], spec.get("feat_columns"),
                   spec.get("feat_params"))


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def feature_transformer_params(ft) -> dict:
    """Serialise a fitted datasets.FeatureTransformer (median imputer + QuantileTransformer) to JSON-able lists."""
    imp, qt = ft.pipe.named_steps["impute"], ft.pipe.named_steps["scale"]
    return {"median": imp.statistics_.tolist(), "quantiles": qt.quantiles_.T.tolist(),
            "references": qt.references_.tolist()}


# ----------------------------------------------------------------------------- pipeline
@dataclass
class TheftRiskPipeline:
    components: list
    weights: list[float]
    threshold: float
    dates: pd.DatetimeIndex
    meta: dict = field(default_factory=dict)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = self._check(X)
        F = Fe.build_features(X, self.dates)
        p = np.zeros(len(X))
        for c, w in zip(self.components, self.weights):
            p += w * c.predict_proba(X, self.dates, F)
        return p / sum(self.weights)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def _check(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if X.shape[1] != len(self.dates):
            raise ValueError(f"expected {len(self.dates)} daily readings per customer "
                             f"({self.dates[0].date()} to {self.dates[-1].date()}), got {X.shape[1]}")
        if np.nanmin(np.where(np.isnan(X), 0, X)) < 0:
            raise ValueError("negative consumption values are not valid")
        return X

    def save(self, d: Path = FINAL_DIR) -> Path:
        d.mkdir(parents=True, exist_ok=True)
        specs = [c.save(d, f"component_{i}") for i, c in enumerate(self.components)]
        cfg = {"components": specs, "weights": self.weights, "threshold": self.threshold,
               "calendar": [self.dates[0].strftime("%Y-%m-%d"), self.dates[-1].strftime("%Y-%m-%d")],
               "meta": self.meta}
        (d / "pipeline.json").write_text(json.dumps(cfg, indent=1))
        return d

    @classmethod
    def load(cls, d: Path = FINAL_DIR) -> "TheftRiskPipeline":
        cfg = json.loads((d / "pipeline.json").read_text())
        comps = [(LGBMComponent if s["kind"] == "lightgbm" else NNComponent).load(d, s) for s in cfg["components"]]
        dates = pd.date_range(*cfg["calendar"], freq="D")
        return cls(comps, cfg["weights"], cfg["threshold"], dates, cfg["meta"])
