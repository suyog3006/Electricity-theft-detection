"""The saved final pipeline and the Streamlit app (skipped until models/final and the demo sample exist)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.pipeline import FINAL_DIR, LGBMComponent, NNComponent, TheftRiskPipeline

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "app" / "demo" / "customers.parquet"
pytestmark = pytest.mark.skipif(not (FINAL_DIR / "pipeline.json").exists() or not DEMO.exists(),
                                reason="final model or demo sample not built")


@pytest.fixture(scope="module")
def final():
    return TheftRiskPipeline.load(FINAL_DIR)


@pytest.fixture(scope="module")
def demo():
    d = pd.read_parquet(DEMO)
    return d, d[[c for c in d.columns if c.startswith("d_")]].to_numpy(dtype=np.float64)


def test_final_pipeline_structure(final):
    assert [type(c) for c in final.components] == [LGBMComponent, NNComponent, NNComponent, NNComponent]
    assert np.allclose(final.weights, 1.0)
    assert 0 < final.threshold < final.meta["high_threshold"] < 1
    assert len(final.dates) == 1035 and str(final.dates[0].date()) == "2014-01-01"
    assert len(final.components[0].columns) == 89 and "CONS_NO" not in final.components[0].columns


def test_demo_calendar_matches_model(final, demo):
    d, _ = demo
    cols = [c for c in d.columns if c.startswith("d_")]
    assert cols == [f"d_{x:%Y%m%d}" for x in final.dates]


def test_final_scores_are_valid_and_reproducible(final, demo):
    _, X = demo
    p1 = final.predict_proba(X[:40])
    p2 = TheftRiskPipeline.load(FINAL_DIR).predict_proba(X[:40])
    assert ((p1 >= 0) & (p1 <= 1)).all()
    np.testing.assert_allclose(p1, p2, atol=1e-6)


def test_final_equals_mean_of_components(final, demo):
    _, X = demo
    parts = [c.predict_proba(X[:40], final.dates) for c in final.components]
    np.testing.assert_allclose(final.predict_proba(X[:40]), np.mean(parts, axis=0), atol=1e-9)


def test_missing_values_are_not_zero(final, demo):
    """Replacing a customer's gaps by zeros must change the score: missing is not read as 0 kWh."""
    _, X = demo
    i = int(np.argmax(np.isnan(X).mean(1) > 0.2))
    x0 = np.where(np.isnan(X[i]), 0.0, X[i])
    assert abs(final.predict_proba(X[[i]])[0] - final.predict_proba(x0[None, :])[0]) > 1e-4


def test_streamlit_app_end_to_end(final, demo):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    m = {x.label: x.value for x in at.metric}
    assert {"Theft-risk score", "Risk class", "Historical label"} <= set(m)
    d, X = demo
    # default view: highest-risk demo customer; the app must show exactly the pipeline's score for it
    assert m["Theft-risk score"] == f"{final.predict_proba(X).max():.2f}"
    assert m["Risk class"] in {"High priority", "Inspect", "Low"}
    card = json.loads((ROOT / "app" / "model_card.json").read_text())
    assert card["test"]["n"] == 6356
