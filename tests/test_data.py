"""Tests for structural cleaning, splitting and missingness utilities (no real data needed)."""
import numpy as np
import pandas as pd
import pytest

from src import data as D
from src import preprocessing as P


def _raw_frame():
    # string-ordered columns and one absent day (2014-01-03), labels sorted like the real file
    cols = ["2014/1/1", "2014/1/10", "2014/1/2", "2014/1/4", "2014/1/5", "2014/1/6",
            "2014/1/7", "2014/1/8", "2014/1/9"]
    rng = np.random.default_rng(0)
    vals = rng.random((6, len(cols))).round(2)
    vals[0, 1] = np.nan
    df = pd.DataFrame(vals, columns=cols)
    df.insert(0, "FLAG", [1, 1, 0, 0, 0, 0])
    df.insert(0, "CONS_NO", [f"C{i}" for i in range(6)])
    return df


def test_parse_raw_orders_dates_and_fills_calendar():
    d = D.parse_raw(_raw_frame())
    assert d.dates.is_monotonic_increasing
    assert len(d.dates) == 10                       # 1..10 Jan, incl. the absent 3 Jan
    assert d.report["calendar_days_absent_from_file"] == ["2014-01-03"]
    assert np.isnan(d.X[:, 2]).all()                # inserted day is missing, not zero
    raw = _raw_frame()
    assert d.X[0, 9] == pytest.approx(np.nan, nan_ok=True)   # 2014/1/10 of row 0 was NaN
    assert d.X[1, 9] == pytest.approx(raw.loc[1, "2014/1/10"])
    assert d.X[3, 1] == pytest.approx(raw.loc[3, "2014/1/2"])


def test_parse_raw_rejects_bad_labels_and_duplicate_ids():
    df = _raw_frame()
    df.loc[0, "FLAG"] = 2
    with pytest.raises(ValueError):
        D.parse_raw(df)
    df = _raw_frame()
    df.loc[1, "CONS_NO"] = "C0"
    with pytest.raises(ValueError):
        D.parse_raw(df)


def test_split_is_stratified_deterministic_and_order_independent():
    rng = np.random.default_rng(1)
    ids = np.array([f"id{i:05d}" for i in range(2000)])
    y = (rng.random(2000) < 0.1).astype(int)
    a = D.make_split(ids, y)
    perm = rng.permutation(2000)
    b = D.make_split(ids[perm], y[perm])            # raw row order must not matter
    pd.testing.assert_frame_equal(a, b)
    test = a[a.split == "test"]
    assert abs(len(test) / 2000 - D.TEST_SIZE) < 0.01
    assert abs(test.FLAG.mean() - y.mean()) < 0.01
    assert (a.loc[a.split == "test", "fold"] == -1).all()
    assert set(a.loc[a.split == "train", "fold"]) == set(range(D.N_FOLDS))


def test_test_set_is_locked():
    with pytest.raises(PermissionError):
        D.load_test()


def test_runs_and_run_stats():
    m = np.array([[1, 1, 0, 1, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=bool)
    r, s, L = P.runs(m)
    assert r.tolist() == [0, 0, 0] and s.tolist() == [0, 3, 6] and L.tolist() == [2, 1, 3]
    st = P.run_stats(m)
    assert st["count"].tolist() == [3, 0] and st["longest"].tolist() == [3, 0]


def test_edge_missing_masks():
    X = np.array([[np.nan, np.nan, 1, np.nan, 2, np.nan], [np.nan] * 6])
    lead, trail = P.edge_missing_mask(X)
    assert lead[0].tolist() == [True, True, False, False, False, False]
    assert trail[0].tolist() == [False, False, False, False, False, True]
    assert lead[1].all() and not trail[1].any()


@pytest.mark.parametrize("name", list(P.IMPUTERS))
def test_imputers_fill_everything_and_keep_observed(name):
    X = np.array([[1.0, np.nan, 3.0, np.nan, np.nan, 6.0], [np.nan] * 6, [2.0] * 6], dtype=np.float32)
    out = P.IMPUTERS[name](X)
    assert not np.isnan(out).any()
    obs = ~np.isnan(X)
    np.testing.assert_allclose(out[obs], X[obs])


def test_linear_imputation_values():
    X = np.array([[np.nan, 1.0, np.nan, 3.0, np.nan]])
    np.testing.assert_allclose(P.impute_linear(X)[0], [1, 1, 2, 3, 3])


def test_sequence_scaler_fits_on_train_only():
    tr = np.array([[0.0, 1.0, np.nan], [3.0, np.nan, 7.0]])
    sc = P.SequenceScaler("global").fit(tr)
    z = np.log1p(tr)
    assert sc.mean_ == pytest.approx(np.nanmean(z))
    other = np.array([[100.0, 100.0, 100.0]])
    out = sc.transform(other)                      # transform must not refit
    assert out[0, 0] == pytest.approx((np.log1p(100) - sc.mean_) / sc.std_)
    clone = P.SequenceScaler.from_params(sc.get_params())
    np.testing.assert_allclose(clone.transform(other), out)
