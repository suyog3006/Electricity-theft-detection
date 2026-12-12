"""Model saving/loading, prediction consistency and end-to-end inference on synthetic customers."""
import numpy as np
import pandas as pd
import pytest
import torch

from src import features as Fe
from src import pipeline as PL
from src.deep_learning import datasets as DS, models as M

DATES = pd.date_range("2014-01-01", "2016-10-31", freq="D")


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.gamma(2.0, 3.0, size=(n, len(DATES)))
    y = (rng.random(n) < 0.2).astype(int)
    X[y == 1, 700:] *= 3                                   # theft-labelled: upward level shift
    X[rng.random(X.shape) < 0.1] = np.nan
    return X, y


@pytest.fixture(scope="module")
def lgbm_pipeline(tmp_path_factory):
    from lightgbm import LGBMClassifier
    X, y = _data()
    F = Fe.build_features(X, DATES)
    clf = LGBMClassifier(n_estimators=30, verbose=-1, random_state=0).fit(F, y)
    pipe = PL.TheftRiskPipeline([PL.LGBMComponent.from_classifier(clf, list(F.columns))], [1.0], 0.5, DATES,
                                {"name": "test"})
    d = tmp_path_factory.mktemp("final")
    pipe.save(d)
    return pipe, d, X, clf, F


def test_lgbm_roundtrip_identical_predictions(lgbm_pipeline):
    pipe, d, X, clf, F = lgbm_pipeline
    loaded = PL.TheftRiskPipeline.load(d)
    np.testing.assert_allclose(loaded.predict_proba(X), clf.predict_proba(F)[:, 1], rtol=1e-6)
    assert loaded.threshold == 0.5 and loaded.meta["name"] == "test"


def test_prediction_is_per_customer(lgbm_pipeline):
    pipe, _, X, _, _ = lgbm_pipeline
    np.testing.assert_allclose(pipe.predict_proba(X[[5]]), pipe.predict_proba(X)[[5]], rtol=1e-6)


def test_contributions_sum_to_logit(lgbm_pipeline):
    pipe, _, X, _, _ = lgbm_pipeline
    comp = pipe.components[0]
    c = comp.contributions(X[:10], DATES)
    p = comp.predict_proba(X[:10], DATES)
    np.testing.assert_allclose(1 / (1 + np.exp(-c.sum(1).to_numpy())), p, rtol=1e-5)


def test_input_validation(lgbm_pipeline):
    pipe = lgbm_pipeline[0]
    with pytest.raises(ValueError):
        pipe.predict_proba(np.ones((2, 100)))
    bad = np.ones((1, len(DATES))); bad[0, 3] = -1
    with pytest.raises(ValueError):
        pipe.predict_proba(bad)


def test_align_to_calendar_handles_order_and_gaps():
    X, _ = _data(3)
    df = pd.DataFrame(X, columns=[d.strftime("%Y/%-m/%-d") if False else f"{d.year}/{d.month}/{d.day}" for d in DATES])
    df = df.drop(columns=[df.columns[10]]).sample(frac=1.0, axis=1, random_state=0)
    A = PL.align_to_calendar(df, DATES)
    assert np.isnan(A[:, 10]).all()
    np.testing.assert_allclose(np.delete(A, 10, axis=1), np.delete(X, 10, axis=1))


def test_feature_param_serialisation_matches_sklearn():
    X, _ = _data(200, seed=1)
    F = Fe.build_features(X, DATES)
    cols = Fe.columns_for(F, ["level", "missing"])
    ft = DS.FeatureTransformer().fit(F[cols])
    comp = PL.NNComponent.__new__(PL.NNComponent)
    comp.feat_columns, comp.feat_params = cols, PL.feature_transformer_params(ft)
    X2, _ = _data(50, seed=2)
    F2 = Fe.build_features(X2, DATES)
    np.testing.assert_allclose(comp._feature_matrix(X2, DATES, F2), ft.transform(F2[cols]), atol=1e-4)


def test_nn_component_roundtrip(tmp_path):
    X, y = _data(64)
    rep = DS.RepConfig()
    seq = DS.SequenceTransformer(rep).fit(X)
    cfg = {"enc": {"in_ch": 2, "channels": (8, 16)}}
    torch.manual_seed(0)
    model = M.build_model("cnn", cfg)
    comp = PL.NNComponent("cnn", cfg, model.state_dict(), seq.get_params())
    pipe = PL.TheftRiskPipeline([comp], [1.0], 0.3, DATES)
    pipe.save(tmp_path)
    p1 = pipe.predict_proba(X[:8])
    p2 = PL.TheftRiskPipeline.load(tmp_path).predict_proba(X[:8])
    np.testing.assert_allclose(p1, p2, rtol=1e-4, atol=1e-6)
    assert ((p1 >= 0) & (p1 <= 1)).all()


def test_read_customer_table_sgcc_layout():
    """SGCC-style upload: CONS_NO, FLAG, unordered non-padded date columns; FLAG must not be read."""
    rng = np.random.default_rng(1)
    vals = rng.gamma(2, 3, size=(3, len(DATES)))
    vals[0, 5:9] = np.nan
    cols = [f"{d.year}/{d.month}/{d.day}" for d in DATES]
    df = pd.DataFrame(vals, columns=cols)
    order = rng.permutation(len(cols))
    df = df.iloc[:, order]
    df.insert(0, "FLAG", [1, 0, 1])
    df.insert(0, "CONS_NO", ["A1", "B2", "C3"])
    names, X = PL.read_customer_table(df, DATES)
    assert names == ["A1", "B2", "C3"]
    np.testing.assert_allclose(X, vals)                   # FLAG ignored, columns re-ordered, gaps kept
    no_id = pd.DataFrame(vals[:1], columns=[str(d.date()) for d in DATES])
    names2, X2 = PL.read_customer_table(no_id, DATES)
    assert names2 == ["row 1"] and np.allclose(X2, vals[:1], equal_nan=True)
    with pytest.raises(ValueError):
        PL.read_customer_table(pd.DataFrame({"id": ["x"], "foo": [1.0]}), DATES)
