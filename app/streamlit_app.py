"""Electricity-theft risk explorer (Streamlit).

Loads the exact saved pipeline from models/final (preprocessing + model(s) + threshold) and scores
historical SGCC customers from app/demo/customers.parquet, or a CSV uploaded by the user. All
preprocessing and prediction logic lives in src/ - this file only handles display.

Run locally:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import features as Fe  # noqa: E402
from src.pipeline import FINAL_DIR, LGBMComponent, NNComponent, TheftRiskPipeline, align_to_calendar  # noqa: E402

MODEL_DIR = Path(os.environ.get("ETD_MODEL_DIR", FINAL_DIR))          # override only for development
DEMO = Path(os.environ.get("ETD_DEMO", ROOT / "app" / "demo" / "customers.parquet"))
BLUE, ORANGE, GREY, RED = "#257de0", "#f47230", "#9c9c9c", "#dc3c3d"

FEATURE_TEXT = {  # plain-language names for the most common drivers
    "lvl_mean": "average daily consumption", "lvl_median": "typical daily consumption", "lvl_max": "highest daily reading",
    "lvl_mean_2016": "average consumption in 2016", "lvl_mean_pre2016": "average consumption before 2016",
    "lvl_mean_last90": "consumption in the last 90 days", "chg_break_shift": "size of the largest level shift",
    "chg_break_pos": "timing of the largest level shift", "chg_slope": "long-term trend",
    "chg_yoy_16_15": "change 2016 vs 2015", "chg_yoy_15_14": "change 2015 vs 2014", "chg_2016_vs_pre": "2016 vs earlier years",
    "chg_last3_vs_first3": "last months vs first months", "chg_max_mom_drop": "sharpest month-to-month drop",
    "chg_max_mom_rise": "sharpest month-to-month rise", "chg_n_drops50": "number of months with a >50% drop",
    "chg_min_month_rel": "lowest month vs typical month", "miss_share": "share of days without a reading",
    "miss_longest_gap": "longest gap without readings", "miss_interior_share": "days missing inside the history",
    "miss_lead_share": "late start of the history", "miss_n_gaps": "number of reading gaps",
    "miss_share_pre2016": "missing readings before 2016", "miss_share_2016": "missing readings in 2016",
    "miss_first_obs": "date of the first reading", "zero_share_obs": "share of zero readings",
    "zero_longest_run_active": "longest zero-consumption spell", "dep_acf1": "day-to-day persistence",
    "dep_acf7": "weekly persistence", "dep_acf30": "monthly persistence", "dep_acf91": "quarterly persistence",
    "dep_acf364": "year-to-year repetition", "var_cv": "relative variability", "var_std_log": "variability",
    "var_mean_abs_diff_log": "typical day-to-day change", "var_max_jump_log": "largest day-to-day jump",
    "sea_month_amp": "seasonal swing", "sea_summer_winter": "summer vs winter use",
}


def describe(col: str) -> str:
    if col in FEATURE_TEXT:
        return FEATURE_TEXT[col]
    if col.startswith("mon_"):
        _, y, m = col.split("_")
        return f"consumption in {pd.Timestamp(int(y), int(m), 1):%b %Y}"
    return col


def fmt_value(col: str, v: float) -> str:
    """Human-readable value of an engineered feature (see src/features.py for definitions)."""
    if v is None or not np.isfinite(v):
        return "no data"
    if col.startswith("mon_") or (col.startswith("lvl_") and "share" not in col):
        return f"{np.expm1(v) if col.startswith('mon_') else v:.1f} kWh/day"
    if col in ("chg_break_shift", "chg_slope") or col.startswith(("chg_yoy", "chg_2016", "chg_last3")) \
            or col in ("chg_max_mom_drop", "chg_max_mom_rise", "chg_min_month_rel", "sea_summer_winter"):
        return f"{np.expm1(v) * 100:+.0f}%"
    if "share" in col or col in ("miss_first_obs", "chg_break_pos"):
        return f"{v * 100:.0f}%" if "share" in col else f"{v * 100:.0f}% into the history"
    if col in ("miss_longest_gap", "zero_longest_run_active") or col.startswith("miss_n_") or col.startswith("chg_n_"):
        return f"{v:.0f}" + (" days" if "longest" in col else "")
    return f"{v:.2f}"


def reasons_chart(top: pd.Series, feats: pd.Series):
    labels = [f"{describe(k)}: {fmt_value(k, feats[k])}" for k in top.index][::-1]
    vals = top.to_numpy()[::-1]
    fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker_color=[ORANGE if v > 0 else BLUE for v in vals],
                           hovertemplate="%{y}<br>contribution %{x:+.2f} (log-odds)<extra></extra>"))
    fig.update_layout(height=60 + 38 * len(vals), margin=dict(l=10, r=10, t=10, b=30), plot_bgcolor="white",
                      xaxis_title="pushes the score down  ←   0   →  pushes the score up", bargap=0.35)
    fig.update_xaxes(gridcolor="#e6e6e6", zeroline=True, zerolinecolor="#9c9c9c")
    return fig


@st.cache_resource
def load_pipeline() -> TheftRiskPipeline:
    return TheftRiskPipeline.load(MODEL_DIR)


@st.cache_data
def load_demo() -> pd.DataFrame:
    return pd.read_parquet(DEMO)


@st.cache_data
def score_demo(_pipe_id: str, values: np.ndarray) -> np.ndarray:
    return load_pipeline().predict_proba(values)


def consumption_chart(dates, x):
    s = pd.Series(x, index=dates)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=s, mode="lines", line=dict(color=BLUE, width=1), name="daily kWh",
                             hovertemplate="%{x|%d %b %Y}: %{y:.1f} kWh<extra></extra>"))
    fig.add_trace(go.Scatter(x=dates, y=s.rolling(30, min_periods=10).mean(), mode="lines",
                             line=dict(color="#191919", width=2), name="30-day average",
                             hovertemplate="%{x|%d %b %Y}: %{y:.1f} kWh (30-day avg)<extra></extra>"))
    miss = s.isna().to_numpy()
    if miss.any():
        edges = np.flatnonzero(np.diff(np.r_[0, miss.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            fig.add_vrect(x0=dates[a], x1=dates[min(b, len(dates) - 1)], fillcolor=GREY, opacity=0.18, line_width=0)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12),
                      yaxis_title="kWh per day", plot_bgcolor="white", hovermode="x unified")
    fig.update_xaxes(gridcolor="#e6e6e6"); fig.update_yaxes(gridcolor="#e6e6e6")
    return fig


def lgbm_reasons(comp: LGBMComponent, x, dates, k=6):
    c = comp.contributions(x[None, :], dates).iloc[0]
    base = c.pop("_base")
    feats = comp.features(x[None, :], dates).iloc[0]
    top = c.reindex(c.abs().sort_values(ascending=False).index)[:k]
    return base, top, feats


def main():
    st.set_page_config(page_title="Electricity theft risk explorer", layout="wide")
    if not (MODEL_DIR / "pipeline.json").exists():
        st.error(f"No saved model found in {MODEL_DIR}. Run the training pipeline first (see README).")
        st.stop()
    pipe = load_pipeline()
    meta = pipe.meta
    st.title("Electricity theft risk explorer")
    st.caption("Historical SGCC smart-meter data (Jan 2014 - Oct 2016). Scores are **retrospective model "
               "outputs for past consumption**, not real-time monitoring, and a high score is a reason to "
               "inspect, never proof of theft.")

    with st.sidebar:
        st.header("Customer")
        source = st.radio("Data source", ["Demo customers (held-out test set)", "Upload a CSV"], index=0)
        x = label = None
        if source.startswith("Demo"):
            demo = load_demo()
            dates = pipe.dates
            vals = demo[[c for c in demo.columns if c.startswith("d_")]].to_numpy(dtype=np.float64)
            scores = score_demo(json.dumps(meta, sort_keys=True), vals)
            order = np.argsort(-scores)
            view = st.selectbox("Show", ["Highest risk first", "Lowest risk first", "Theft-labelled only",
                                         "Normal-labelled only"])
            idx = order if view != "Lowest risk first" else order[::-1]
            if view.startswith("Theft"):
                idx = [i for i in order if demo.label.iloc[i] == 1]
            elif view.startswith("Normal"):
                idx = [i for i in order if demo.label.iloc[i] == 0]
            opts = {f"{demo.customer.iloc[i]}  ·  risk {scores[i]:.2f}": i for i in idx}
            pick = opts[st.selectbox("Customer", list(opts))]
            x, label = vals[pick], int(demo.label.iloc[pick])
            st.caption(f"{len(demo)} randomly sampled held-out customers (theft cases over-represented for the "
                       "demo); labels come from historical inspections.")
        else:
            st.markdown("One row per customer, one column per day (`YYYY-MM-DD` or `YYYY/M/D`), kWh values; "
                        "missing days may be blank. Days outside the 2014-01-01 to 2016-10-31 calendar are ignored.")
            up = st.file_uploader("CSV file", type="csv")
            if up is None:
                st.stop()
            try:
                raw = pd.read_csv(up)
                ident = raw.columns[0] if not pd.to_datetime(pd.Index([str(raw.columns[0])]), errors="coerce").notna()[0] else None
                Xu = align_to_calendar(raw.drop(columns=[ident]) if ident else raw, pipe.dates)
            except Exception as e:                                    # user-facing validation message
                st.error(f"Could not read the file: {e}")
                st.stop()
            if np.isnan(Xu).all(axis=1).any():
                st.warning("Some rows have no readings inside the calendar; their scores rest on missingness alone.")
            names = raw[ident].astype(str).tolist() if ident else [f"row {i + 1}" for i in range(len(Xu))]
            pick = st.selectbox("Customer", range(len(Xu)), format_func=lambda i: names[i])
            x = Xu[pick]

    dates = pipe.dates
    p = float(pipe.predict_proba(x[None, :])[0])
    flagged = p >= pipe.threshold
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Theft-risk score", f"{p:.2f}")
    c2.metric("Decision", "Inspect" if flagged else "No action",
              help=f"Inspect when the score is at least {pipe.threshold:.3f} (see 'What does this score mean?').")
    c3.metric("Days with a reading", f"{int((~np.isnan(x)).sum())} / {len(x)}")
    if label is not None:
        c4.metric("Historical label", "Theft" if label == 1 else "Normal")
    st.plotly_chart(consumption_chart(dates, x), use_container_width=True)
    st.caption("Grey bands: days without a meter reading (never treated as zero consumption).")

    F = Fe.build_features(x[None, :], dates).iloc[0]
    st.subheader("Consumption behaviour")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Average use", f"{F['lvl_mean']:.1f} kWh/day" if np.isfinite(F["lvl_mean"]) else "-")
    shift = F["chg_break_shift"]
    b2.metric("Largest level shift", f"{np.expm1(shift) * 100:+.0f}%" if np.isfinite(shift) else "-",
              help="change in typical monthly consumption at the most pronounced break point")
    b3.metric("Longest gap without readings", f"{int(F['miss_longest_gap'])} days")
    b4.metric("Longest zero spell (while active)", f"{int(F['zero_longest_run_active'])} days")

    st.subheader("Main reasons for this score")
    lg = [c for c in pipe.components if isinstance(c, LGBMComponent)]
    nn = [c for c in pipe.components if isinstance(c, NNComponent)]
    if lg:
        base, top, feats = lgbm_reasons(lg[0], x, dates)
        st.plotly_chart(reasons_chart(top, feats), use_container_width=True)
        st.caption("TreeSHAP contributions of the gradient-boosting component, in log-odds: orange factors pushed "
                   "this customer's score up, blue ones down. They describe what moved the model's score, not why "
                   "the customer behaved this way, and they are not proof of theft.")
    if nn:
        from src.deep_learning.evaluation import occlusion
        A, Fm = nn[0].tensors(x[None, :], dates)
        centres, delta = occlusion(nn[0].model, A, Fm, window=30 if A.shape[-1] > 300 else 4,
                                   stride=15 if A.shape[-1] > 300 else 2)
        step = 1 if A.shape[-1] == len(dates) else 7
        cd = [dates[min(int(c) * step, len(dates) - 1)] for c in centres]
        fig = go.Figure(go.Bar(x=cd, y=delta[0], marker_color=[ORANGE if v > 0 else BLUE for v in delta[0]],
                               hovertemplate="%{x|%b %Y}: %{y:+.3f}<extra></extra>"))
        fig.update_layout(height=240, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                          yaxis_title="score change if hidden")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Occlusion for the neural-network component: how much the score falls when a month of "
                   "readings is hidden. Orange periods pushed the score up.")

    with st.expander("What does this score mean?"):
        cv = meta.get("cv", {})
        st.markdown(f"""
* The score ranks customers by how closely their consumption history resembles customers whose inspections
  found theft. It is **not a calibrated probability of theft** and not evidence on its own.
* Model: **{meta.get('model_name', 'see README')}**. Customers scoring at least **{pipe.threshold:.3f}** are
  recommended for inspection; this threshold corresponds to an inspection budget of about
  **{meta.get('budget_share', float('nan')) * 100:.1f}% of customers**.
* On the held-out test set, {meta.get('test_summary', 'see README for test-set results')}.
* Labels come from past inspections: some thieves were probably never caught, so "normal" is not certain.
* Missing-reading patterns contribute strongly to the score. They may reflect tampering, or the way the
  utility recorded data, so the score should support, not replace, an inspector's judgement.
""")


if __name__ == "__main__":
    main()
