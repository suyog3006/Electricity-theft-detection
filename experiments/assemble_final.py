"""Assemble the final pipeline (D21, D22) from the refitted candidates and save it to models/final.

Final model = equal-weight mean of LightGBM (89 engineered features) and three seeds of the tuned 1-D CNN
(raw daily sequence + missingness mask), each refitted on all training customers by final_models.py.
Thresholds come from the out-of-fold predictions of the same blend (select_final.py threshold).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import evaluate as E  # noqa: E402
from src.pipeline import FINAL_DIR, TheftRiskPipeline  # noqa: E402

CAND = ROOT / "models" / "candidates"
COMPONENTS = ["M_lightgbm", "DL_T06_DL_B3_cnn_kernel3", "DL_S_DL_T06_DL_B3_cnn_kernel3_seed43",
              "DL_S_DL_T06_DL_B3_cnn_kernel3_seed44"]
CV_NAME = "S_blend_M_lightgbm__DL_ENS_cnn_tuned_3seeds_w0.75"


def main() -> None:
    comps, dates = [], None
    for name in COMPONENTS:
        p = TheftRiskPipeline.load(CAND / name)
        comps += p.components
        dates = p.dates
    thr = json.loads((ROOT / f"experiments/results/threshold_{CV_NAME}.json").read_text())
    ops = E.pd.read_csv(ROOT / f"experiments/results/operating_points_{CV_NAME}.csv")
    high = ops.loc[ops.budget_share == 0.02].iloc[0]
    R = E.load_results().set_index("experiment")
    f1 = thr["f1_optimal"]
    meta = {
        "model_name": "Equal-weight blend of LightGBM (engineered features) and 3 x 1-D CNN (raw daily sequence)",
        "components": COMPONENTS, "cv_experiment": CV_NAME,
        "cv": {"AP_mean": float(R.loc[CV_NAME, "AP_mean"]), "AP_std": float(R.loc[CV_NAME, "AP_std"]),
               "P@100_mean": float(R.loc[CV_NAME, "P@100_mean"]), "P@500_mean": float(R.loc[CV_NAME, "P@500_mean"])},
        "threshold_rule": "F1-maximising threshold on pooled out-of-fold predictions of the 36,016 training customers",
        "budget_share": f1["budget_share"], "oof_precision": f1["precision"], "oof_recall": f1["recall"],
        "high_threshold": float(high.threshold), "high_budget_share": 0.02, "high_oof_precision": float(high.precision),
        "training_customers": 36016, "data": "SGCC smart-meter data, 2014-01-01 to 2016-10-31",
    }
    pipe = TheftRiskPipeline(comps, [1.0] * len(comps), f1["threshold"], dates, meta)
    pipe.save(FINAL_DIR)
    size = sum(f.stat().st_size for f in FINAL_DIR.iterdir()) / 1e6
    print(f"saved {len(comps)} components, threshold {pipe.threshold:.4f}, high tier {meta['high_threshold']:.4f} "
          f"-> {FINAL_DIR} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
