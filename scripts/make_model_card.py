"""Write app/model_card.json: the locked test-set summary that the app shows next to each score.

Reads only the stored outputs of the single test run (experiments/results/test/); it never scores
the test set again.

Usage:
    python scripts/make_model_card.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "experiments" / "results" / "test"


def main() -> None:
    info = json.loads((TEST / "run_info.json").read_text())
    met = pd.read_csv(TEST / "metrics.csv").set_index("model")
    pred = pd.read_parquet(TEST / "predictions.parquet")
    y, s = pred.y.to_numpy(), pred.final.to_numpy()
    flag, high = s >= info["final_threshold"], s >= info["final_high_threshold"]
    top500 = np.argsort(-s, kind="stable")[:500]
    card = {"model": "final blend (models/final)", "frozen_commit": info["git_commit_of_frozen_model"],
            "test": {"evaluated_at": info["evaluated_at"], "n": info["n"], "n_theft": info["n_theft"],
                     "AP": float(met.loc["final", "AP"]), "AUC": float(met.loc["final", "AUC"]),
                     "flagged": int(flag.sum()), "precision": float(y[flag].mean()),
                     "recall": float(y[flag].sum() / y.sum()), "high_flagged": int(high.sum()),
                     "high_precision": float(y[high].mean()), "thieves_in_top500": int(y[top500].sum()),
                     "random_in_500": float(500 * y.mean())}}
    out = ROOT / "app" / "model_card.json"
    out.write_text(json.dumps(card, indent=1))
    print(json.dumps(card["test"]), "->", out)


if __name__ == "__main__":
    main()
