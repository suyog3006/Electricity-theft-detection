"""Retrain each model family's representative on ALL training customers and save it as a pipeline.

Selection happens on cross-validation only (DECISIONS D14-D16). This script then refits the chosen
configuration of every family (read back from experiments/results/cv_results.csv, so it is exactly
the cross-validated configuration) on the 36,016 training customers, so that the locked test set
can be scored once for the comparison table in notebook 07. The test set is not touched here.

Neural networks are refitted exactly as inside CV: early stopping on a stratified 10% inner split of
the training customers, scaler / feature transformer fitted on the training customers.

    python experiments/final_models.py <experiment> [<experiment> ...]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sklearn.model_selection import train_test_split  # noqa: E402

from src import data as D, evaluate as E, features as Fe, pipeline as PL, train as T  # noqa: E402
from src.deep_learning import training as TR  # noqa: E402
from src.deep_learning.datasets import FeatureTransformer, RepConfig, SequenceTransformer  # noqa: E402
from src.deep_learning.models import build_model  # noqa: E402

CAND_DIR = ROOT / "models" / "candidates"
SEL = ROOT / "experiments" / "results" / "selected_features.json"


def tree_maker(row):
    name = row["experiment"]
    if "tuned" in str(row.get("tuned", "")) or name == "M_lightgbm_tuned":
        params = json.loads((ROOT / "experiments/results/best_lightgbm_params.json").read_text())
        return lambda: T.make_lgbm(**params)
    return {"M_lightgbm": T.make_lgbm, "M_xgboost": T.make_xgb, "M_random_forest": T.make_rf,
            "M_lr_C0.1": lambda: T.make_lr(C=0.1), "F_drop_missing": T.make_lgbm}[name]


def fit_tree(name: str, row, tr, F) -> dict:
    if name.startswith("B3_lr_raw_sequence"):                        # linear baseline on the raw daily sequence
        import joblib
        t0 = time.perf_counter()
        model = T.make_lr_sequence(C=float(name.rsplit("_C", 1)[1])).fit(tr.X, tr.y)
        d = CAND_DIR / name
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "columns": None}, d / "model.joblib")
        return {"experiment": name, "fit_s": time.perf_counter() - t0}
    cols = (Fe.columns_for(F, [g for g in Fe.GROUPS if g != "missing"]) if name == "F_drop_missing"
            else json.loads(SEL.read_text())["columns"])
    t0 = time.perf_counter()
    model = tree_maker(row)().fit(F[cols], tr.y)
    fit_s = time.perf_counter() - t0
    d = CAND_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "booster_"):                                   # LightGBM -> portable pipeline
        PL.TheftRiskPipeline([PL.LGBMComponent.from_classifier(model, cols)], [1.0], 0.5, tr.dates,
                             {"experiment": name}).save(d)
    else:                                                            # other sklearn models: joblib (local only)
        import joblib
        joblib.dump({"model": model, "columns": cols}, d / "model.joblib")
    return {"experiment": name, "fit_s": fit_s}


def fit_nn(name: str, row, tr, F) -> dict:
    arch = row["model"]
    model_cfg = json.loads(row["model_cfg"])
    rep = RepConfig(**json.loads(row["rep"]))
    tcfg = TR.TrainConfig(**json.loads(row["train_cfg"]))
    y = tr.y
    TR.set_seed(tcfg.seed)
    seq = SequenceTransformer(rep).fit(tr.X)
    A = seq.transform(tr.X)
    feat_cols = feat_params = None
    Fm = None
    if arch == "hybrid" and model_cfg.get("use_feat", True) or arch == "mlp":
        feat_cols = json.loads(SEL.read_text())["columns"]
        ft = FeatureTransformer().fit(F[feat_cols])
        Fm = ft.transform(F[feat_cols])
        feat_params = PL.feature_transformer_params(ft)
    fit_i, in_i = train_test_split(np.arange(len(y)), test_size=tcfg.inner_val_frac, stratify=y,
                                   random_state=tcfg.seed)
    t0 = time.perf_counter()
    if arch == "ae":
        normal = np.where(y == 0)[0]
        fi, ii = train_test_split(normal, test_size=tcfg.inner_val_frac, random_state=tcfg.seed)
        model = build_model("ae", {**model_cfg, "in_ch": A.shape[1]})
        model, hist = TR.train_autoencoder(model, A[fi], A[ii], tcfg)
        best_epoch = int(np.argmin([h["inner_loss"] for h in hist]))
    else:
        model = build_model(arch, model_cfg)
        model, hist, best_epoch = TR.train_classifier(
            model, A[fit_i], None if Fm is None else Fm[fit_i], y[fit_i],
            A[in_i], None if Fm is None else Fm[in_i], y[in_i], tcfg)
    fit_s = time.perf_counter() - t0
    d = CAND_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    if arch == "ae":
        import torch
        torch.save(model.state_dict(), d / "ae.pt")
        (d / "ae.json").write_text(json.dumps({"model_cfg": {**model_cfg, "in_ch": A.shape[1]},
                                               "seq_params": seq.get_params()}))
    else:
        comp = PL.NNComponent(arch, model_cfg, {k: v.cpu() for k, v in model.state_dict().items()},
                              seq.get_params(), feat_cols, feat_params)
        PL.TheftRiskPipeline([comp], [1.0], 0.5, tr.dates, {"experiment": name}).save(d)
    (d / "history.json").write_text(json.dumps(hist))
    return {"experiment": name, "fit_s": fit_s, "best_epoch": best_epoch}


def main(names: list[str]) -> None:
    tr, _ = D.load_train()
    F = Fe.cached_features(tr)
    R = E.load_results().set_index("experiment")
    log = CAND_DIR / "fit_log.json"
    done = json.loads(log.read_text()) if log.exists() else {}
    for name in names:
        row = R.loc[name].copy()
        row["experiment"] = name
        print(f"[fit] {name}", flush=True)
        is_nn = str(row.get("model")) in ("cnn", "rnn", "hybrid", "mlp", "ae")
        info = fit_nn(name, row, tr, F) if is_nn else fit_tree(name, row, tr, F)
        done[name] = info
        print("   ", info, flush=True)
        CAND_DIR.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(done, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
