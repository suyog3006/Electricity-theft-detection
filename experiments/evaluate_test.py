"""Stage 7: the single evaluation on the locked test set.

Every model, threshold and preprocessing choice was fixed before this script was first run (DECISIONS
D21, D22; commit 5be5350). It scores the 6,356 held-out customers with the final pipeline and with each
model family's refitted representative (for the comparison table), stores the scores and metrics, and
refuses to run again so that the test set cannot leak back into model selection. Notebook 07 only reads
the stored outputs.

    python experiments/evaluate_test.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data as D, evaluate as E, features as Fe, train as T  # noqa: E402
from src.pipeline import FINAL_DIR, TheftRiskPipeline  # noqa: E402

OUT = ROOT / "experiments" / "results" / "test"
CAND = ROOT / "models" / "candidates"

FAMILIES = {  # column name -> (label, candidate experiment)
    "rule_level": ("Rule: mean consumption", None),
    "lr_sequence": ("Logistic regression, raw sequence", "B3_lr_raw_sequence_C0.01"),
    "lr_features": ("Logistic regression, features", "M_lr_C0.1"),
    "random_forest": ("Random forest, features", "M_random_forest"),
    "xgboost": ("XGBoost, features", "M_xgboost"),
    "lightgbm": ("LightGBM, features", "M_lightgbm"),
    "lightgbm_no_missing": ("LightGBM, behaviour-only features (no missingness group)", "F_drop_missing"),
    "autoencoder": ("Autoencoder (unsupervised)", "DL_E1_ae_weekly"),
    "lstm": ("LSTM (2x128, weekly)", "DL_R3_lstm_h128_l2_long"),
    "gru": ("GRU (64, weekly)", "DL_R2_gru_h64_long"),
    "hybrid": ("Hybrid wide-and-deep (joint)", "DL_D1_hybrid_both"),
    "cnn_untuned": ("1-D CNN (untuned)", "DL_B3_cnn_kernel3"),
    "cnn_tuned": ("1-D CNN (tuned)", "DL_T06_DL_B3_cnn_kernel3"),
    "cnn_tuned_s43": ("1-D CNN (tuned), seed 43", "DL_S_DL_T06_DL_B3_cnn_kernel3_seed43"),
    "cnn_tuned_s44": ("1-D CNN (tuned), seed 44", "DL_S_DL_T06_DL_B3_cnn_kernel3_seed44"),
}


def score_candidate(name: str, X: np.ndarray, F: pd.DataFrame, dates) -> np.ndarray:
    d = CAND / name
    if (d / "pipeline.json").exists():
        return TheftRiskPipeline.load(d).predict_proba(X)
    if (d / "model.joblib").exists():
        import joblib
        b = joblib.load(d / "model.joblib")
        return b["model"].predict_proba(X if b["columns"] is None else F[b["columns"]])[:, 1]
    if (d / "ae.pt").exists():
        import torch
        from src.deep_learning.datasets import SequenceTransformer
        from src.deep_learning.models import build_model
        from src.deep_learning.training import DEVICE, reconstruction_error
        cfg = json.loads((d / "ae.json").read_text())
        model = build_model("ae", cfg["model_cfg"])
        model.load_state_dict(torch.load(d / "ae.pt", map_location="cpu", weights_only=True))
        A = SequenceTransformer.from_params(cfg["seq_params"]).transform(X)
        with torch.no_grad():
            return reconstruction_error(model.to(DEVICE), A)
    raise FileNotFoundError(d)


def main() -> None:
    if (OUT / "predictions.parquet").exists():
        raise SystemExit(f"The locked test set has already been evaluated ({OUT}). It is evaluated once only.")
    data = D.load_data()
    te = D.load_test(data, i_am_doing_final_evaluation=True)
    print(f"test customers: {len(te.y)} ({int(te.y.sum())} theft, {te.y.mean():.4f})")
    F = Fe.build_features(te.X, te.dates)

    final = TheftRiskPipeline.load(FINAL_DIR)
    t0 = time.perf_counter()
    p_final = final.predict_proba(te.X)
    t_final = time.perf_counter() - t0

    scores = {"final": p_final}
    for col, (_, name) in FAMILIES.items():
        scores[col] = (T.RuleScore(["lvl_mean"]).decision_function(F) if name is None
                       else score_candidate(name, te.X, F, te.dates))
        print(f"  scored {col}", flush=True)
    scores["cnn_tuned_3seeds"] = np.mean([scores["cnn_tuned"], scores["cnn_tuned_s43"], scores["cnn_tuned_s44"]], 0)
    blend = (scores["lightgbm"] + 3 * scores["cnn_tuned_3seeds"]) / 4
    gap = float(np.abs(blend - p_final).max())
    assert gap < 1e-5, f"final pipeline differs from its components by {gap}"

    OUT.mkdir(parents=True, exist_ok=True)
    pred = pd.DataFrame({"CONS_NO": te.ids, "y": te.y.astype(int), **{k: v.astype(float) for k, v in scores.items()}})
    pred.to_parquet(OUT / "predictions.parquet", index=False)

    labels = {"final": "Final: LightGBM + 3 tuned CNNs", "cnn_tuned_3seeds": "1-D CNN (tuned, 3 seeds)",
              **{k: v[0] for k, v in FAMILIES.items()}}
    rows = [{"model": k, "label": labels[k], **E.metric_dict(te.y, pred[k].to_numpy())} for k in labels]
    met = pd.DataFrame(rows)
    met.to_csv(OUT / "metrics.csv", index=False)
    info = {"evaluated_at": time.strftime("%Y-%m-%d %H:%M"), "n": int(len(te.y)), "n_theft": int(te.y.sum()),
            "final_threshold": final.threshold, "final_high_threshold": final.meta["high_threshold"],
            "final_predict_seconds_all_test": t_final, "pipeline_vs_components_max_abs_diff": gap,
            "git_commit_of_frozen_model": "5be5350"}
    (OUT / "run_info.json").write_text(json.dumps(info, indent=1))
    pd.set_option("display.width", 200)
    print(met.drop(columns="model").round(4).to_string(index=False))
    print(info)


if __name__ == "__main__":
    main()
