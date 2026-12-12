"""Cross-validation runner and model factories for feature-based (traditional ML) models.

Every learned step (imputation, scaling, resampling, the model) is inside the estimator that is
re-fitted on each training fold, so nothing is fitted on validation or test customers.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer, StandardScaler

from . import data as D
from .evaluate import log_result, metric_dict

SEED = D.SEED


def score(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def cv_run(name: str, make_model: Callable[[], object], F, y: np.ndarray, folds: np.ndarray,
           meta: dict | None = None, log: bool = True, verbose: bool = True,
           fit_params: Callable[[np.ndarray], dict] | None = None) -> dict:
    """Fit ``make_model()`` on each training fold, score the validation fold, log everything.

    fit_params(train_idx) may return extra keyword arguments for ``fit`` (e.g. sample weights).
    """
    oof = np.full(len(y), np.nan)
    rows = []
    for k, (tr, va) in enumerate(D.iter_folds(folds)):
        model = make_model()
        Ftr = F.iloc[tr] if isinstance(F, pd.DataFrame) else F[tr]
        Fva = F.iloc[va] if isinstance(F, pd.DataFrame) else F[va]
        kw = fit_params(tr) if fit_params else {}
        t0 = time.perf_counter()
        model.fit(Ftr, y[tr], **kw)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        p = score(model, Fva)
        pred_s = time.perf_counter() - t0
        oof[va] = p
        m = metric_dict(y[va], p)
        m["train_AP"] = metric_dict(y[tr], score(model, Ftr))["AP"]
        m.update(fold=k, fit_s=fit_s, pred_s=pred_s, pred_ms_per_1k=1000 * pred_s / len(va) * 1000)
        rows.append(m)
        if verbose:
            print(f"  fold {k}: AP={m['AP']:.4f}  train_AP={m['train_AP']:.4f}  fit={fit_s:.1f}s", flush=True)
    meta = {"n_features": (F.shape[1] if hasattr(F, "shape") and len(F.shape) == 2 else None), **(meta or {})}
    row = log_result(name, rows, meta, oof) if log else {"experiment": name}
    if verbose:
        ap = np.array([r["AP"] for r in rows])
        print(f"{name}: AP {ap.mean():.4f} ± {ap.std(ddof=1):.4f}")
    return {"row": row, "folds": rows, "oof": oof}


# ----------------------------------------------------------------------------- model factories
def make_lr(C: float = 1.0, class_weight=None, quantile: bool = True) -> Pipeline:
    """Median imputation + (quantile→normal | log/standard) scaling + L2 logistic regression."""
    scale = (QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=100_000,
                                 random_state=SEED) if quantile else StandardScaler())
    return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("scale", scale),
                     ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=3000))])


def log1p_nonneg(X):
    return np.log1p(np.clip(X, 0, None))


def make_lr_sequence(C: float = 0.01, class_weight=None) -> Pipeline:
    """Linear model on the raw daily sequence: log1p → per-day median imputation → standardise → LR."""
    return Pipeline([("log", FunctionTransformer(log1p_nonneg)),
                     ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("scale", StandardScaler()),
                     ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=3000))])


def make_lgbm(**kw):
    from lightgbm import LGBMClassifier
    params = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                  random_state=SEED, n_jobs=16, verbose=-1)
    params.update(kw)
    return LGBMClassifier(**params)


def make_xgb(**kw):
    from xgboost import XGBClassifier
    params = dict(n_estimators=600, learning_rate=0.03, max_depth=6, min_child_weight=5,
                  subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, tree_method="hist",
                  random_state=SEED, n_jobs=16, eval_metric="aucpr")
    params.update(kw)
    return XGBClassifier(**params)


def make_rf(**kw):
    from sklearn.ensemble import RandomForestClassifier
    params = dict(n_estimators=500, min_samples_leaf=5, max_features="sqrt", n_jobs=16, random_state=SEED)
    params.update(kw)
    return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("clf", RandomForestClassifier(**params))])


def make_extratrees(**kw):
    from sklearn.ensemble import ExtraTreesClassifier
    params = dict(n_estimators=500, min_samples_leaf=5, max_features="sqrt", n_jobs=16, random_state=SEED)
    params.update(kw)
    return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("clf", ExtraTreesClassifier(**params))])


def make_histgb(**kw):
    from sklearn.ensemble import HistGradientBoostingClassifier
    params = dict(max_iter=600, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=40,
                  l2_regularization=1.0, early_stopping=False, random_state=SEED)
    params.update(kw)
    return HistGradientBoostingClassifier(**params)


class RuleScore:
    """Hand-made scoring rule with no learned parameters: mean percentile rank of chosen columns."""

    def __init__(self, columns: list[str], signs: list[int] | None = None):
        self.columns, self.signs = columns, signs or [1] * len(columns)

    def fit(self, X, y=None):
        return self

    def decision_function(self, X):
        ranks = [s * X[c].astype(float).fillna(X[c].median()).rank(pct=True).to_numpy()
                 for c, s in zip(self.columns, self.signs)]
        return np.mean(ranks, axis=0)


class ConstantScore:
    def fit(self, X, y=None):
        return self

    def decision_function(self, X):
        return np.zeros(len(X))
