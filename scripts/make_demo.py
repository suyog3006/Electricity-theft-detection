"""Build the small customer sample bundled with the Streamlit app (app/demo/customers.parquet).

The demo shows held-out TEST customers, so it is built only after the single final evaluation
(notebook 07). Sampling is stratified (random within each label) and fixed by seed; the label is kept
so the app can show the historical outcome next to the score.

    python scripts/make_demo.py --n 300                    # test customers (after final evaluation)
    python scripts/make_demo.py --source train --out X.parquet   # app development only, not bundled
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data as D  # noqa: E402

OUT = ROOT / "app" / "demo" / "customers.parquet"


def main(n: int, source: str, out: Path, theft_share: float = 0.3, seed: int = 7) -> None:
    data = D.load_data()
    part = (D.load_test(data, i_am_doing_final_evaluation=True) if source == "test" else D.load_train(data)[0])
    rng = np.random.default_rng(seed)
    n_theft = int(round(n * theft_share))
    idx = np.r_[rng.choice(np.flatnonzero(part.y == 1), n_theft, replace=False),
                rng.choice(np.flatnonzero(part.y == 0), n - n_theft, replace=False)]
    idx.sort()
    cols = [f"d_{d:%Y%m%d}" for d in part.dates]
    df = pd.DataFrame(part.X[idx].astype(np.float32), columns=cols)
    df.insert(0, "label", part.y[idx].astype(np.int8))
    df.insert(0, "customer", part.ids[idx])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False, compression="zstd")
    print(f"{len(df)} {source} customers ({n_theft} theft-labelled, over-represented for the demo) -> {out} "
          f"({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--source", choices=["test", "train"], default="test")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    main(a.n, a.source, a.out)
