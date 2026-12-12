"""Metrics, result logging and paired fold comparisons.

Primary metric: average precision (PR-AUC). Inspection-budget metrics treat the top-K ranked
customers as "inspected". Validation folds (~7,200 customers, ~615 thieves) are within 13% of the
test-set size (6,356 / 542), so absolute K values are close to comparable between CV and test.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "experiments" / "results" / "cv_results.csv"
FOLD_DIR = ROOT / "experiments" / "results" / "folds"
OOF_DIR = ROOT / "experiments" / "oof"
K_VALUES = (100, 500)


def _order(scores: np.ndarray, seed: int = 0) -> np.ndarray:
    """Descending order with random tie-breaking (constant scores must not look informative)."""
    rng = np.random.default_rng(seed)
    jitter = rng.random(len(scores))
    return np.lexsort((jitter, -np.asarray(scores, dtype=float)))


def precision_at_k(y: np.ndarray, s: np.ndarray, k: int) -> float:
    return float(np.asarray(y)[_order(s)[:k]].mean())


def recall_at_k(y: np.ndarray, s: np.ndarray, k: int) -> float:
    y = np.asarray(y)
    return float(y[_order(s)[:k]].sum() / max(y.sum(), 1))


def map_at_n(y: np.ndarray, s: np.ndarray, n: int = 100) -> float:
    """MAP@N as used by Zheng et al. (2018): mean precision at the rank of each positive in the top N."""
    top = np.asarray(y)[_order(s)[:n]]
    hits = np.cumsum(top)
    prec = hits / np.arange(1, len(top) + 1)
    return float((prec * top).sum() / max(top.sum(), 1))


def metric_dict(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if np.allclose(s, s[0]):           # constant score: AP equals prevalence, AUC 0.5 by definition
        ap, auc = float(y.mean()), 0.5
    else:
        ap, auc = float(average_precision_score(y, s)), float(roc_auc_score(y, s))
    out = {"AP": ap, "AUC": auc, "MAP@100": map_at_n(y, s, 100)}
    for k in K_VALUES:
        out[f"P@{k}"] = precision_at_k(y, s, k)
        out[f"R@{k}"] = recall_at_k(y, s, k)
    p, r = out["P@500"], out["R@500"]
    out["F1@500"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return out


def threshold_metrics(y: np.ndarray, s: np.ndarray, threshold: float) -> dict[str, float]:
    y = np.asarray(y)
    pred = np.asarray(s) >= threshold
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {"threshold": float(threshold), "flagged": tp + fp, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": prec, "recall": rec, "F1": 2 * prec * rec / max(prec + rec, 1e-12)}


# ----------------------------------------------------------------------------- logging
def summarize(fold_rows: list[dict]) -> dict[str, float]:
    df = pd.DataFrame(fold_rows)
    out = {}
    for c in df.columns:
        if c == "fold":
            continue
        out[f"{c}_mean"] = float(df[c].mean())
        out[f"{c}_std"] = float(df[c].std(ddof=1)) if len(df) > 1 else 0.0
    return out


def log_result(name: str, fold_rows: list[dict], meta: dict, oof: np.ndarray | None = None) -> dict:
    """Upsert one experiment into cv_results.csv and store per-fold metrics (+ OOF scores)."""
    FOLD_DIR.mkdir(parents=True, exist_ok=True)
    summ = summarize(fold_rows)
    row = {"experiment": name, **meta, **summ, "logged_at": time.strftime("%Y-%m-%d %H:%M")}
    (FOLD_DIR / f"{name}.json").write_text(json.dumps({"meta": meta, "folds": fold_rows}, indent=1))
    if oof is not None:
        OOF_DIR.mkdir(parents=True, exist_ok=True)
        np.save(OOF_DIR / f"{name}.npy", oof.astype(np.float32))
    if RESULTS_CSV.exists():
        df = pd.read_csv(RESULTS_CSV)
        df = df[df.experiment != name]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(RESULTS_CSV, index=False)
    return row


def load_results() -> pd.DataFrame:
    return pd.read_csv(RESULTS_CSV) if RESULTS_CSV.exists() else pd.DataFrame()


def load_folds(name: str) -> pd.DataFrame:
    return pd.DataFrame(json.loads((FOLD_DIR / f"{name}.json").read_text())["folds"])


def load_oof(name: str) -> np.ndarray:
    return np.load(OOF_DIR / f"{name}.npy")


def compare(a: str, b: str, metric: str = "AP") -> dict[str, float]:
    """Paired comparison of experiment b against a on identical folds."""
    fa, fb = load_folds(a), load_folds(b)
    d = (fb[metric] - fa[metric]).to_numpy()
    return {"a": a, "b": b, "metric": metric, "mean_delta": float(d.mean()),
            "std_delta": float(d.std(ddof=1)), "wins_b": int((d > 0).sum()), "n_folds": len(d)}


def table(names: list[str] | None = None, cols: tuple[str, ...] = ("AP", "AUC", "P@100", "P@500", "R@500"),
          extra: tuple[str, ...] = ()) -> pd.DataFrame:
    df = load_results()
    if names is not None:
        df = df.set_index("experiment").loc[names].reset_index()
    out = df[["experiment", *extra]].copy()
    for c in cols:
        out[c] = df[f"{c}_mean"].map("{:.4f}".format) + " ± " + df[f"{c}_std"].map("{:.4f}".format)
    return out
