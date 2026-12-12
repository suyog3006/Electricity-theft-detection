"""Stage 5 (traditional ML) and stage 6 (imbalance + tuning) on the selected engineered features.

    python experiments/traditional_ml.py models        # model-family comparison
    python experiments/traditional_ml.py curves        # learning curves for the finalists
    python experiments/traditional_ml.py imbalance     # class weights / SMOTE / undersampling
    python experiments/traditional_ml.py tune [--n 40] # random search for LightGBM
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
from src import data as D, evaluate as E, features as Fe, train as T  # noqa: E402

FEATURE_SET_FILE = ROOT / "experiments" / "results" / "selected_features.json"
RESULTS = ROOT / "experiments" / "results"


def load():
    tr, folds = D.load_train()
    F = Fe.cached_features(tr)
    cols = json.loads(FEATURE_SET_FILE.read_text())["columns"]
    return F[cols], tr.y, folds


def run(name, make, F, y, folds, force=False, **meta):
    if not force and (E.FOLD_DIR / f"{name}.json").exists():
        print(f"[skip] {name}")
        return
    print(f"[run ] {name}", flush=True)
    T.cv_run(name, make, F, y, folds, verbose=False, meta={"features": "selected", **meta})


def models(F, y, folds):
    for C in (0.01, 0.1, 1.0):
        run(f"M_lr_C{C}", lambda C=C: T.make_lr(C=C), F, y, folds, stage=5, model="logreg", C=C)
    run("M_random_forest", T.make_rf, F, y, folds, stage=5, model="random_forest")
    run("M_extra_trees", T.make_extratrees, F, y, folds, stage=5, model="extra_trees")
    run("M_hist_gb", T.make_histgb, F, y, folds, stage=5, model="hist_gradient_boosting")
    run("M_lightgbm", T.make_lgbm, F, y, folds, stage=5, model="lightgbm")
    run("M_xgboost", T.make_xgb, F, y, folds, stage=5, model="xgboost")


def curves(F, y, folds, finalists=("M_lightgbm", "M_lr_C0.1")):
    """Train on growing fractions of each training fold; score train subset and the validation fold."""
    makers = {"M_lightgbm": T.make_lgbm, "M_xgboost": T.make_xgb, "M_hist_gb": T.make_histgb,
              "M_lr_C0.1": lambda: T.make_lr(C=0.1), "M_random_forest": T.make_rf}
    rows = []
    rng = np.random.default_rng(0)
    for name in finalists:
        for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
            for k, (tr, va) in enumerate(D.iter_folds(folds)):
                sub = tr if frac == 1.0 else np.sort(rng.choice(tr, int(frac * len(tr)), replace=False))
                m = makers[name]()
                m.fit(F.iloc[sub], y[sub])
                rows.append({"model": name, "frac": frac, "n_train": len(sub), "fold": k,
                             "train_AP": E.metric_dict(y[sub], T.score(m, F.iloc[sub]))["AP"],
                             "val_AP": E.metric_dict(y[va], T.score(m, F.iloc[va]))["AP"]})
            print(name, frac, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "learning_curves.csv", index=False)


def imbalance(F, y, folds, base="lightgbm"):
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.under_sampling import RandomUnderSampler
    from sklearn.impute import SimpleImputer

    ratio = (y == 0).sum() / (y == 1).sum()
    lg = lambda **kw: T.make_lgbm(**kw)  # noqa: E731
    imp = lambda: SimpleImputer(strategy="median", keep_empty_features=True)  # noqa: E731
    # LightGBM
    run("I_lgbm_none", lg, F, y, folds, stage=6, model="lightgbm", imbalance="none")
    run("I_lgbm_class_weight", lambda: lg(class_weight="balanced"), F, y, folds, stage=6, model="lightgbm",
        imbalance="class_weight")
    run("I_lgbm_sqrt_weight", lambda: lg(scale_pos_weight=float(np.sqrt(ratio))), F, y, folds, stage=6,
        model="lightgbm", imbalance="sqrt class weight")
    # resamplers need complete data: median-impute inside the fold first (fitted on the training fold)
    run("I_lgbm_smote", lambda: ImbPipeline([("imp", imp()), ("smote", SMOTE(random_state=42)), ("clf", lg())]),
        F, y, folds, stage=6, model="lightgbm", imbalance="SMOTE")
    run("I_lgbm_random_over", lambda: ImbPipeline([("ros", RandomOverSampler(random_state=42)), ("clf", lg())]),
        F, y, folds, stage=6, model="lightgbm", imbalance="random oversampling")
    run("I_lgbm_undersample", lambda: ImbPipeline([("rus", RandomUnderSampler(random_state=42)), ("clf", lg())]),
        F, y, folds, stage=6, model="lightgbm", imbalance="random undersampling")
    # Logistic regression
    run("I_lr_none", lambda: T.make_lr(C=0.1), F, y, folds, stage=6, model="logreg", imbalance="none")
    run("I_lr_class_weight", lambda: T.make_lr(C=0.1, class_weight="balanced"), F, y, folds, stage=6,
        model="logreg", imbalance="class_weight")
    run("I_lr_smote", lambda: ImbPipeline([("imp", imp()), ("smote", SMOTE(random_state=42)),
                                           ("lr", T.make_lr(C=0.1))]), F, y, folds, stage=6, model="logreg",
        imbalance="SMOTE")
    run("I_lr_undersample", lambda: ImbPipeline([("rus", RandomUnderSampler(random_state=42)),
                                                 ("lr", T.make_lr(C=0.1))]), F, y, folds, stage=6,
        model="logreg", imbalance="random undersampling")


def tune(F, y, folds, n_iter: int = 40, seed: int = 42):
    """Random search over LightGBM hyper-parameters, scored by mean CV AP on the fixed folds."""
    from sklearn.model_selection import ParameterSampler
    from scipy.stats import loguniform, randint, uniform
    space = {"learning_rate": loguniform(0.01, 0.1), "n_estimators": randint(200, 1500),
             "num_leaves": randint(8, 128), "min_child_samples": randint(10, 200),
             "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.3, 0.7),
             "reg_lambda": loguniform(1e-3, 30), "reg_alpha": loguniform(1e-3, 10),
             "min_split_gain": uniform(0, 0.5)}
    out = RESULTS / "tuning_lightgbm.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    for i, params in enumerate(ParameterSampler(space, n_iter=n_iter, random_state=seed)):
        if i < len(rows):
            continue
        t0 = time.perf_counter()
        aps = []
        for tr, va in D.iter_folds(folds):
            m = T.make_lgbm(**params)
            m.fit(F.iloc[tr], y[tr])
            aps.append(E.metric_dict(y[va], T.score(m, F.iloc[va]))["AP"])
        rows.append({"trial": i, **params, "AP_mean": float(np.mean(aps)), "AP_std": float(np.std(aps, ddof=1)),
                     **{f"AP_f{k}": a for k, a in enumerate(aps)}, "sec": time.perf_counter() - t0})
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"trial {i}: AP {np.mean(aps):.4f}", flush=True)
    best = max(rows, key=lambda r: r["AP_mean"])
    params = {k: best[k] for k in space}
    params["n_estimators"] = int(params["n_estimators"]); params["num_leaves"] = int(params["num_leaves"])
    params["min_child_samples"] = int(params["min_child_samples"])
    (RESULTS / "best_lightgbm_params.json").write_text(json.dumps(params, indent=1))
    run("M_lightgbm_tuned", lambda: T.make_lgbm(**params), F, y, folds, stage=6, model="lightgbm",
        tuned=json.dumps(params))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+")
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    F, y, folds = load()
    for w in a.what:
        if w == "tune":
            tune(F, y, folds, a.n)
        else:
            globals()[w](F, y, folds)
