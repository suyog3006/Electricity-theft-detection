"""Feature generation, sequence construction, missingness handling and model shapes."""
import numpy as np
import pandas as pd
import pytest
import torch

from src import features as Fe
from src.deep_learning import datasets as DS, models as M, training as TR

DATES = pd.date_range("2014-01-01", "2016-10-31", freq="D")
T = len(DATES)


def _series(rng, n=6):
    X = rng.gamma(2.0, 3.0, size=(n, T))
    X[0, :400] = np.nan                       # late start (leading missing)
    X[1, 200:230] = np.nan                    # 30-day interior gap
    X[2, 500:520] = 0.0                       # 20-day zero spell inside active use
    X[3, :] = np.nan                          # all missing
    X[4, 600:] *= 4                           # upward level shift
    return X


def test_feature_table_shape_and_groups():
    X = _series(np.random.default_rng(0))
    F = Fe.build_features(X, DATES)
    assert len(F) == len(X)
    assert set(Fe.group_of(c) for c in F.columns) == set(Fe.GROUPS)
    assert F.iloc[3].isna().sum() > 0          # all-missing customer -> NaN features, no crash
    assert np.isfinite(F.iloc[[0, 1, 2, 4, 5]].drop(columns=Fe.columns_for(F, ["monthly"])).fillna(0)).all().all()


def test_features_capture_designed_patterns():
    X = _series(np.random.default_rng(1))
    F = Fe.build_features(X, DATES)
    assert F.loc[1, "miss_longest_gap"] == 30
    assert F.loc[0, "miss_lead_share"] == pytest.approx(400 / T, abs=1e-6)
    assert F.loc[2, "zero_longest_run_active"] == 20
    assert F.loc[4, "chg_break_shift"] > 1.0          # log(4) ≈ 1.39 upward shift
    assert abs(F.loc[5, "chg_break_shift"]) < 0.3
    assert F.loc[4, "chg_yoy_16_15"] > 1.0


def test_features_are_row_wise():
    """A customer's features must not depend on which other customers are in the batch."""
    X = _series(np.random.default_rng(2))
    full = Fe.build_features(X, DATES)
    alone = Fe.build_features(X[[4]], DATES)
    pd.testing.assert_series_equal(full.iloc[4].reset_index(drop=True), alone.iloc[0].reset_index(drop=True),
                                   check_names=False)


def test_missing_never_read_as_zero_in_features():
    X = np.full((1, T), 5.0)
    Xm = X.copy(); Xm[0, 100:300] = np.nan
    a, b = Fe.build_features(X, DATES), Fe.build_features(Xm, DATES)
    assert b.loc[0, "lvl_mean"] == pytest.approx(5.0)
    assert b.loc[0, "zero_share_obs"] == 0.0
    assert a.loc[0, "lvl_mean"] == b.loc[0, "lvl_mean"]


def test_spike_capping_only_touches_spikes():
    X = np.full((1, 50), 2.0); X[0, 10] = 1e6; X[0, 20] = np.nan
    out = Fe.cap_spikes(X, "robust")
    assert out[0, 10] < 1e3 and np.isnan(out[0, 20]) and out[0, 0] == 2.0


@pytest.mark.parametrize("impute", ["linear", "local_median31", "mean", "zero"])
@pytest.mark.parametrize("scale", ["global", "customer"])
def test_sequence_transformer_channels_and_no_nan(impute, scale):
    X = _series(np.random.default_rng(3))
    rep = DS.RepConfig(impute=impute, scale=scale)
    t = DS.SequenceTransformer(rep).fit(X[:3])
    A = t.transform(X)
    assert A.shape == (len(X), 2, T) and A.dtype == np.float32
    assert not np.isnan(A).any()
    np.testing.assert_array_equal(A[:, 1], np.isnan(X).astype(np.float32))       # mask channel
    if impute != "zero":
        assert np.all(A[0, 0, :400] == 0.0)                                       # leading gap -> neutral 0
    if impute == "mean":
        assert np.all(A[:, 0][np.isnan(X)] == 0.0)                                # every gap -> neutral 0


def test_scaler_uses_training_rows_only():
    X = _series(np.random.default_rng(4))
    t1 = DS.SequenceTransformer(DS.RepConfig()).fit(X[:3])
    X2 = X.copy(); X2[3:] *= 100                                                  # change non-training rows
    t2 = DS.SequenceTransformer(DS.RepConfig()).fit(X2[:3])
    assert t1.mean_ == t2.mean_ and t1.std_ == t2.std_


def test_weekly_aggregation_shape():
    A = np.random.default_rng(5).random((3, 2, T)).astype(np.float32)
    W = DS.aggregate(A, 7)
    assert W.shape == (3, 2, int(np.ceil(T / 7)))
    np.testing.assert_allclose(W[:, :, 0], A[:, :, :7].mean(2), rtol=1e-6)


def test_cv_cache_path_matches_transformer():
    """The cached CV path must produce exactly what the deployable transformer produces."""
    X = _series(np.random.default_rng(6))
    for rep in [DS.RepConfig(), DS.RepConfig(scale="customer", impute="local_median31"), DS.RepConfig(resolution=7),
                DS.RepConfig(impute="mean"), DS.RepConfig(impute="zero", scale="customer")]:
        t = DS.SequenceTransformer(rep).fit(X[:4])
        cache = TR.prepare_sequences(X, rep)
        mean, std = TR.fit_scaler_stats(cache, np.arange(4))
        assert mean == pytest.approx(t.mean_) and std == pytest.approx(t.std_)
        np.testing.assert_allclose(TR.finish_sequences(cache, np.arange(len(X)), mean, std), t.transform(X),
                                   rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("arch,cfg,length", [
    ("cnn", {"enc": {"in_ch": 2, "channels": (8, 16)}}, T),
    ("cnn", {"enc": {"in_ch": 2, "channels": (8, 16), "head": "global"}}, T),
    ("rnn", {"cell": "lstm", "hidden": 8}, 148),
    ("rnn", {"cell": "gru", "hidden": 8, "bidirectional": True}, 148),
    ("hybrid", {"enc": {"in_ch": 2, "channels": (8,)}, "n_features": 5}, T),
    ("mlp", {"n_features": 5}, T),
])
def test_model_output_shapes(arch, cfg, length):
    m = M.build_model(arch, cfg).eval()
    x = torch.randn(4, 2, length)
    f = torch.randn(4, 5)
    assert m(x, f).shape == (4,)


def test_autoencoder_reconstructs_input_length():
    m = M.build_model("ae", {"channels": (8, 16, 32)}).eval()
    for L in (148, T):
        assert m(torch.randn(3, 2, L)).shape == (3, L)
