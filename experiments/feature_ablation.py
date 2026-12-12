"""Stage 4: feature-group ablations on the fixed CV folds (training customers only).

Probe model: LightGBM with fixed, untuned default parameters (src/train.make_lgbm), so that
differences reflect the features, not tuning. Results are appended to
experiments/results/cv_results.csv; existing experiments are skipped unless --force.

    python experiments/feature_ablation.py [--force]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data as D, evaluate as E, features as Fe, train as T  # noqa: E402

ORDER = ["level", "change", "dependence", "missing", "variability", "seasonal", "zeros", "monthly"]
ENGINEERED = ORDER[:-1]


def main(force: bool = False) -> None:
    tr, folds = D.load_train()
    y = tr.y
    F = Fe.cached_features(tr)

    def run(name, cols, make=T.make_lgbm, Fsrc=None, **meta):
        if not force and (E.FOLD_DIR / f"{name}.json").exists():
            print(f"[skip] {name}")
            return
        src = F if Fsrc is None else Fsrc
        print(f"[run ] {name} ({len(cols)} features)", flush=True)
        T.cv_run(name, make, src[cols], y, folds, verbose=False,
                 meta={"stage": 4, "model": meta.pop("model", "lgbm"), **meta})

    # 1. incremental addition in EDA order
    for i in range(1, len(ORDER) + 1):
        run(f"F_inc{i}_{ORDER[i - 1]}", Fe.columns_for(F, ORDER[:i]), features="+".join(ORDER[:i]))
    # 2. each group alone
    for g in ORDER:
        run(f"F_only_{g}", Fe.columns_for(F, [g]), features=g)
    # 3. leave one group out of the full set
    for g in ORDER:
        run(f"F_drop_{g}", Fe.columns_for(F, [x for x in ORDER if x != g]), features=f"all-{g}")
    # 4. engineered groups only vs coarse monthly sequence only is covered by F_inc7 / F_only_monthly
    # 5. spike capping (D5)
    all_cols = Fe.columns_for(F, ORDER)
    for cap in ["zheng2sigma", "robust"]:
        Fc = Fe.cached_features(tr, cap)
        run(f"F_all_cap-{cap}", all_cols, Fsrc=Fc, features="all", cap=cap)
    # 6. linear model on engineered features (vs B3 on raw sequence)
    run("F_lr_engineered", Fe.columns_for(F, ENGINEERED), make=lambda: T.make_lr(C=0.1), model="logreg",
        features="engineered (7 groups)")
    run("F_lr_all", all_cols, make=lambda: T.make_lr(C=0.1), model="logreg", features="all")
    # 7. redundancy pruning: drop one feature of every pair with |Spearman rho| > 0.95
    #    (unsupervised: label-free correlations among training customers)
    eng = Fe.columns_for(F, ENGINEERED)
    rho = F[eng].rank().corr().abs()
    upper = rho.where(np.triu(np.ones(rho.shape, dtype=bool), 1))
    drop = sorted({c for c in upper.columns if (upper[c] > 0.95).any()})
    kept = [c for c in all_cols if c not in drop]
    pd.Series(drop, name="dropped").to_csv(ROOT / "experiments" / "results" / "pruned_features.csv", index=False)
    run("F_all_pruned95", kept, features=f"all minus {len(drop)} redundant")
    # 8. robustness: features from Jan-Oct 2016 only (near-complete coverage, after the regime change)
    m16 = (tr.dates.year == 2016)
    F16 = Fe.build_features(tr.X[:, m16], tr.dates[m16])
    F16 = F16.loc[:, F16.notna().mean() > 0.01]
    run("F_2016only_all", list(F16.columns), Fsrc=F16, features="all groups, 2016 data only")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
