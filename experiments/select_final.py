"""Stage 6: blends of finished models and the operating threshold, from out-of-fold predictions only.

    python experiments/select_final.py blend A B [--weights 0,0.25,0.5,0.75,1]
        Weighted mean of two models' OOF probabilities, scored per fold (same folds, so fold deltas
        are paired). Each weight is logged as experiment S_blend_<A>__<B>_w<w> (w = weight of B).

    python experiments/select_final.py threshold <experiment>
        Operating table (inspection budget -> threshold, precision, recall, F1, lift, thieves per 500
        inspections) from the pooled OOF scores, plus the F1-maximising threshold. Writes
        experiments/results/operating_points_<experiment>.csv and threshold_<experiment>.json.

The OOF scores come from five fold models; the final model is refitted on all training customers, so
the score scale can shift slightly. That is why the threshold is reported together with the budget it
implies, and the flagged share on the test set is checked against it in notebook 07.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data as D, evaluate as E  # noqa: E402

RES = ROOT / "experiments" / "results"
BUDGETS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.0853, 0.10, 0.15, 0.20, 0.30]


def blend(a: str, b: str, weights: list[float]) -> None:
    tr, folds = D.load_train()
    pa, pb = E.load_oof(a), E.load_oof(b)
    R = E.load_results().set_index("experiment")
    for w in weights:
        name = f"S_blend_{a}__{b}_w{w:g}"
        s = (1 - w) * pa + w * pb
        rows = []
        for k, (_, va) in enumerate(D.iter_folds(folds)):
            rows.append({"fold": k, **E.metric_dict(tr.y[va], s[va])})
        meta = {"model": "blend", "features": f"{a} + {b}", "n_features": np.nan,
                "fit_s_mean": R.loc[a, "fit_s_mean"] + R.loc[b, "fit_s_mean"],
                "notes": f"weight {w:g} on {b}"}
        row = E.log_result(name, rows, meta, s)
        c = E.compare(a, name)
        print(f"w={w:<5g} AP {row['AP_mean']:.4f} ± {row['AP_std']:.4f}   vs {a}: {c['mean_delta']:+.4f} "
              f"({c['wins_b']}/5)   vs {b}: {E.compare(b, name)['mean_delta']:+.4f} ({E.compare(b, name)['wins_b']}/5)")


def average(name: str, runs: list[str]) -> None:
    """Mean of several runs' OOF probabilities (e.g. one CNN trained with different seeds)."""
    tr, folds = D.load_train()
    s = np.mean([E.load_oof(r) for r in runs], axis=0)
    R = E.load_results().set_index("experiment")
    rows = [{"fold": k, **E.metric_dict(tr.y[va], s[va])} for k, (_, va) in enumerate(D.iter_folds(folds))]
    meta = {"model": "average", "features": " + ".join(runs), "n_features": np.nan,
            "fit_s_mean": float(sum(R.loc[r, "fit_s_mean"] for r in runs)),
            "n_params": float(sum(R.loc[r, "n_params"] for r in runs)), "notes": f"mean of {len(runs)} runs"}
    row = E.log_result(name, rows, meta, s)
    print(f"{name}: AP {row['AP_mean']:.4f} ± {row['AP_std']:.4f}",
          "| vs first run:", {k: round(v, 4) if isinstance(v, float) else v for k, v in E.compare(runs[0], name).items()
                              if k in ("mean_delta", "wins_b")})


def operating_table(y: np.ndarray, s: np.ndarray, budgets=BUDGETS) -> pd.DataFrame:
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    n, pos = len(y), y.sum()
    rows = []
    for b in budgets:
        k = max(int(round(b * n)), 1)
        tp = int(ys[:k].sum())
        prec, rec = tp / k, tp / pos
        rows.append({"budget_share": b, "inspections": k, "threshold": float(s[order][k - 1]),
                     "thieves_found": tp, "precision": prec, "recall": rec,
                     "F1": 2 * prec * rec / (prec + rec) if tp else 0.0, "lift_vs_random": prec / (pos / n),
                     "thieves_per_500": 500 * prec, "random_per_500": 500 * pos / n, "missed": int(pos - tp)})
    return pd.DataFrame(rows)


def best_f1(y: np.ndarray, s: np.ndarray) -> dict:
    order = np.argsort(-s, kind="stable")
    tp = np.cumsum(y[order])
    k = np.arange(1, len(y) + 1)
    prec, rec = tp / k, tp / y.sum()
    f1 = np.where(tp > 0, 2 * prec * rec / (prec + rec), 0)
    i = int(np.argmax(f1))
    return {"threshold": float(s[order][i]), "inspections": int(i + 1), "budget_share": float((i + 1) / len(y)),
            "precision": float(prec[i]), "recall": float(rec[i]), "F1": float(f1[i])}


def threshold(name: str) -> None:
    tr, folds = D.load_train()
    s = E.load_oof(name).astype(float)
    tab = operating_table(tr.y, s)
    f1 = best_f1(tr.y, s)
    # stability: F1-optimal budget and its threshold per fold
    per_fold = []
    for k, (_, va) in enumerate(D.iter_folds(folds)):
        b = best_f1(tr.y[va], s[va])
        per_fold.append({"fold": k, **b})
    tab.to_csv(RES / f"operating_points_{name}.csv", index=False)
    out = {"experiment": name, "pooled_oof_AP": E.metric_dict(tr.y, s)["AP"], "f1_optimal": f1,
           "per_fold_f1_optimal": per_fold}
    (RES / f"threshold_{name}.json").write_text(json.dumps(out, indent=1))
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string(index=False))
    print("F1-optimal:", {k: round(v, 4) if isinstance(v, float) else v for k, v in f1.items()})
    print(pd.DataFrame(per_fold).round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("blend"); b.add_argument("a"); b.add_argument("b")
    b.add_argument("--weights", default="0.25,0.5,0.75")
    t = sub.add_parser("threshold"); t.add_argument("name")
    a = sub.add_parser("average"); a.add_argument("name"); a.add_argument("runs", nargs="+")
    args = ap.parse_args()
    if args.cmd == "blend":
        blend(args.a, args.b, [float(w) for w in args.weights.split(",")])
    elif args.cmd == "average":
        average(args.name, args.runs)
    else:
        threshold(args.name)
