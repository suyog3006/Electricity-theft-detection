"""Loading, structural cleaning and splitting of the SGCC electricity-theft dataset.

Design rules (see DECISIONS.md, D1-D4):
* Structural repairs only: chronological column order and a complete daily calendar.
  No values are removed, clipped or imputed here; those are *learned* preprocessing steps
  that live inside the cross-validated pipelines.
* Missing readings stay NaN. They are never read as zero consumption.
* The 15% stratified test split is created once, from the customer IDs sorted
  alphabetically (so the raw file's label-sorted row order cannot influence it), and
  is only reachable through ``load_test`` with an explicit acknowledgement flag.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "data.csv"
INTERIM_NPZ = ROOT / "data" / "interim" / "sgcc.npz"
SPLIT_CSV = ROOT / "data" / "splits" / "split.csv"

SEED = 42
TEST_SIZE = 0.15
N_FOLDS = 5
START, END = pd.Timestamp("2014-01-01"), pd.Timestamp("2016-10-31")
ID_COL, LABEL_COL = "CONS_NO", "FLAG"


@dataclass
class SGCCData:
    """Customer-by-day consumption matrix with labels."""

    ids: np.ndarray            # (n,) customer IDs (str) - identifiers only, never features
    X: np.ndarray              # (n, T) float32 daily kWh, NaN = missing reading
    y: np.ndarray              # (n,) int8 label, 1 = theft
    dates: pd.DatetimeIndex    # (T,) chronological calendar
    report: dict = field(default_factory=dict)

    def subset(self, mask_or_idx) -> "SGCCData":
        return SGCCData(self.ids[mask_or_idx], self.X[mask_or_idx], self.y[mask_or_idx],
                        self.dates, self.report)

    def __len__(self) -> int:
        return len(self.ids)


def parse_raw(df: pd.DataFrame) -> SGCCData:
    """Validate the raw frame and return a chronologically ordered, gap-free daily matrix."""
    report: dict = {"raw_shape": list(df.shape)}
    if ID_COL not in df or LABEL_COL not in df:
        raise ValueError(f"expected {ID_COL} and {LABEL_COL} columns")

    ids = df[ID_COL].astype(str).to_numpy(dtype=str)
    if pd.Index(ids).has_duplicates:
        raise ValueError("duplicate customer IDs")
    labels = pd.to_numeric(df[LABEL_COL], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("FLAG must be 0/1 for every customer")

    value_cols = [c for c in df.columns if c not in (ID_COL, LABEL_COL)]
    dates = pd.to_datetime(pd.Index(value_cols), format="%Y/%m/%d", errors="coerce")
    if dates.isna().any():
        raise ValueError(f"unparseable date columns: {list(pd.Index(value_cols)[dates.isna()])[:5]}")
    if dates.has_duplicates:
        raise ValueError("duplicate date columns")
    report["raw_columns_chronological"] = bool(dates.is_monotonic_increasing)

    values = df[value_cols].apply(pd.to_numeric, errors="coerce")
    report["non_numeric_cells"] = int((values.isna() & df[value_cols].notna()).to_numpy().sum())
    values.columns = dates
    calendar = pd.date_range(dates.min(), dates.max(), freq="D")
    absent = calendar.difference(dates)
    report["calendar_days_absent_from_file"] = [d.strftime("%Y-%m-%d") for d in absent]
    values = values.reindex(columns=calendar)          # sorts chronologically, inserts NaN days

    X = values.to_numpy(dtype=np.float32)
    report["negative_cells"] = int((X < 0).sum())
    report["n_customers"], report["n_days"] = X.shape
    report["missing_fraction"] = float(np.isnan(X).mean())
    report["theft_fraction"] = float(labels.mean())
    return SGCCData(ids, X, labels.to_numpy(dtype=np.int8), calendar, report)


def build_interim(raw_csv: Path = RAW_CSV, out: Path = INTERIM_NPZ) -> SGCCData:
    data = parse_raw(pd.read_csv(raw_csv))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=data.ids, X=data.X, y=data.y,
             dates=np.asarray(data.dates.strftime("%Y-%m-%d"), dtype=str),
             report=np.array([json.dumps(data.report)]))
    return data


def load_data(path: Path = INTERIM_NPZ) -> SGCCData:
    """Load the full cleaned matrix (all customers, incl. test). Use load_train/load_test in modelling code."""
    if not path.exists():
        return build_interim(out=path)
    z = np.load(path, allow_pickle=False)
    return SGCCData(z["ids"], z["X"], z["y"], pd.DatetimeIndex(z["dates"]),
                    json.loads(str(z["report"][0])))


def make_split(ids: np.ndarray, y: np.ndarray, test_size: float = TEST_SIZE,
               n_folds: int = N_FOLDS, seed: int = SEED) -> pd.DataFrame:
    """Stratified locked test split + stratified CV folds on the remaining customers.

    Customers are first sorted by ID so the result does not depend on raw row order.
    Returns a frame with columns CONS_NO, FLAG, split ('train'/'test'), fold (-1 for test).
    """
    frame = pd.DataFrame({ID_COL: ids, LABEL_COL: y}).sort_values(ID_COL, ignore_index=True)
    tr_idx, te_idx = train_test_split(frame.index.to_numpy(), test_size=test_size,
                                      stratify=frame[LABEL_COL], random_state=seed)
    frame["split"] = "train"
    frame.loc[te_idx, "split"] = "test"
    frame["fold"] = -1
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    tr_idx = np.sort(tr_idx)
    for k, (_, va) in enumerate(skf.split(tr_idx, frame.loc[tr_idx, LABEL_COL])):
        frame.loc[tr_idx[va], "fold"] = k
    return frame


def load_split(path: Path = SPLIT_CSV) -> pd.DataFrame:
    if not path.exists():
        data = load_data()
        split = make_split(data.ids, data.y)
        path.parent.mkdir(parents=True, exist_ok=True)
        split.to_csv(path, index=False)
    return pd.read_csv(path, dtype={ID_COL: str})


def _aligned(data: SGCCData, split: pd.DataFrame) -> pd.DataFrame:
    s = split.set_index(ID_COL).loc[data.ids]
    if not np.array_equal(s[LABEL_COL].to_numpy(), data.y):
        raise ValueError("split file labels disagree with data")
    return s


def load_train(data: SGCCData | None = None) -> tuple[SGCCData, np.ndarray]:
    """Training customers and their CV fold ids (0..N_FOLDS-1)."""
    data = data or load_data()
    s = _aligned(data, load_split())
    mask = (s["split"] == "train").to_numpy()
    return data.subset(mask), s["fold"].to_numpy()[mask]


def load_test(data: SGCCData | None = None, *, i_am_doing_final_evaluation: bool = False) -> SGCCData:
    """The locked test set. Only the final-evaluation stage may pass the flag."""
    if not i_am_doing_final_evaluation:
        raise PermissionError("The test set is locked until final evaluation (stage 7).")
    data = data or load_data()
    s = _aligned(data, load_split())
    return data.subset((s["split"] == "test").to_numpy())


def iter_folds(folds: np.ndarray):
    """Yield (train_idx, val_idx) for the fixed CV folds."""
    for k in range(int(folds.max()) + 1):
        yield np.where(folds != k)[0], np.where(folds == k)[0]
