"""Stage 4 addendum (D13): automatic time-series features with tsfresh vs the engineered set.

Input per customer: weekly means of observed log1p(kWh) (148 weeks), interior gaps linearly
interpolated, edges filled with the nearest value (tsfresh cannot take NaN). Feature calculators:
tsfresh EfficientFCParameters. No supervised tsfresh feature selection is used (it would have to be
re-run inside every fold to avoid leakage); LightGBM handles the wide table directly.

    python experiments/tsfresh_features.py [--sample 500]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data as D, evaluate as E, features as Fe, preprocessing as P, train as T  # noqa: E402

CACHE = ROOT / "data" / "processed" / "tsfresh_weekly.parquet"


def weekly_log(X: np.ndarray) -> np.ndarray:
    Z = np.log1p(np.clip(X, 0, None))
    n, t = Z.shape
    pad = (-t) % 7
    Zp = np.concatenate([Z, np.full((n, pad), np.nan)], axis=1).reshape(n, -1, 7)
    with np.errstate(all="ignore"):
        W = np.nanmean(Zp, axis=2)
    return P.impute_linear(W)


def _extract_chunk(W: np.ndarray, offset: int) -> pd.DataFrame:
    from tsfresh import extract_features
    from tsfresh.feature_extraction import EfficientFCParameters
    long = pd.DataFrame({"id": np.repeat(np.arange(offset, offset + len(W)), W.shape[1]),
                         "t": np.tile(np.arange(W.shape[1]), len(W)), "v": W.ravel()})
    return extract_features(long, column_id="id", column_sort="t", column_value="v",
                            default_fc_parameters=EfficientFCParameters(), n_jobs=0,
                            disable_progressbar=True)


def extract(X: np.ndarray, ids: np.ndarray, n_jobs: int = 12, chunk: int = 1000) -> pd.DataFrame:
    """tsfresh's own multiprocessing stalls on Windows, so customers are split into chunks that run
    single-process inside joblib workers."""
    W = weekly_log(X)
    if n_jobs <= 1:
        Ft = _extract_chunk(W, 0)
    else:
        from joblib import Parallel, delayed
        parts = Parallel(n_jobs=n_jobs)(delayed(_extract_chunk)(W[i:i + chunk], i)
                                        for i in range(0, len(W), chunk))
        Ft = pd.concat(parts)
    Ft = Ft.sort_index()
    Ft.index = pd.Index(ids, name="CONS_NO")
    Ft.columns = [f"tsf_{i}" for i in range(Ft.shape[1])]       # names are long; mapping saved separately
    return Ft.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def main(sample: int | None) -> None:
    data = D.load_data()
    if sample:
        idx = np.random.default_rng(0).choice(len(data.ids), sample, replace=False)
        t0 = time.perf_counter()
        Ft = extract(data.X[idx], data.ids[idx])
        dt = time.perf_counter() - t0
        print(f"{sample} customers: {Ft.shape[1]} features in {dt:.1f}s -> est. {dt * len(data.ids) / sample / 60:.1f} min for all")
        return
    if not CACHE.exists():
        t0 = time.perf_counter()
        Ft = extract(data.X, data.ids)
        Ft.to_parquet(CACHE)
        print(f"extracted {Ft.shape} in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    tr, folds = D.load_train(data)
    y = tr.y
    Ft = pd.read_parquet(CACHE).loc[tr.ids]
    Ft = Ft.loc[:, Ft.notna().mean() > 0.5]
    Ft = Ft.loc[:, Ft.std() > 0]
    F = Fe.cached_features(tr)
    eng = json.loads((ROOT / "experiments/results/selected_features.json").read_text())["columns"]
    both = pd.concat([F[eng].reset_index(drop=True), Ft.reset_index(drop=True)], axis=1)
    for name, src in [("F_tsfresh_only", Ft.reset_index(drop=True)), ("F_engineered_plus_tsfresh", both)]:
        if (E.FOLD_DIR / f"{name}.json").exists():
            print(f"[skip] {name}")
            continue
        print(f"[run ] {name} ({src.shape[1]} features)", flush=True)
        T.cv_run(name, T.make_lgbm, src, y, folds, verbose=False,
                 meta={"stage": 4, "model": "lgbm", "features": name})
        print(E.compare("F_inc8_monthly", name))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None)
    main(ap.parse_args().sample)
