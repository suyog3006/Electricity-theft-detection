"""Engineered customer-level features, organised in groups motivated by the EDA (DECISIONS D7).

Every feature is a function of one customer's own daily readings and the fixed calendar, so
there are no learned parameters and computing features for all customers cannot leak
information across folds. Statistics are computed on *observed* readings; missing readings are
never treated as zero. All-missing customers get NaN features (tree models handle NaN; other
models impute inside their CV pipeline).

Groups
------
level       consumption level and quantiles (H3)
variability dispersion, skew, day-to-day changes
zeros       zero shares and zero spells inside the active span (H2)
missing     missing shares and gap structure (H1)
change      long-range change on monthly means: trend breaks, YoY, slopes, drops (H4)
seasonal    weekly and annual shape ratios
dependence  autocorrelation of daily log consumption
monthly     the coarse sequence itself: log1p monthly means (34 values)
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import preprocessing as P

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "processed"
GROUPS = ["level", "variability", "zeros", "missing", "change", "seasonal", "dependence", "monthly"]
MIN_DAYS_PER_MONTH = 10
EPS = 1e-3


# ----------------------------------------------------------------------------- helpers
def _nanmean(a, axis=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _nanstd(a, axis=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanstd(a, axis=axis)


def _nanquantile(a, q, axis=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanquantile(a, q, axis=axis)


def _div(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=(b != 0) & ~np.isnan(b))


def cap_spikes(X: np.ndarray, method: str | None) -> np.ndarray:
    """Optional per-customer spike capping (D5 experiment). Uses only the customer's own readings."""
    if method in (None, "none"):
        return X
    if method == "zheng2sigma":                       # Zheng et al. (2018): cap at mean + 2*std
        cap = _nanmean(X)[:, None] + 2 * _nanstd(X)[:, None]
    elif method == "robust":                          # only extreme spikes: 10x the customer's 95th percentile
        cap = 10 * np.maximum(_nanquantile(X, 0.95)[:, None], 1.0)   # (q95 stays put with up to 5% spiky days)
    else:
        raise ValueError(method)
    return np.where(np.isnan(X), X, np.minimum(X, cap))


def monthly_means(X: np.ndarray, dates: pd.DatetimeIndex, min_days: int = MIN_DAYS_PER_MONTH):
    """Monthly mean kWh/day per customer; NaN for months with fewer than ``min_days`` readings."""
    key = dates.to_period("M")
    months = pd.PeriodIndex(sorted(set(key)))
    out = np.full((X.shape[0], len(months)), np.nan)
    for j, m in enumerate(months):
        cols = np.where(key == m)[0]
        block = X[:, cols]
        n = (~np.isnan(block)).sum(1)
        out[:, j] = np.where(n >= min_days, _nanmean(block), np.nan)
    return out, months


def acf_observed(Z: np.ndarray, lag: int, min_pairs: int = 30) -> np.ndarray:
    """Per-row autocorrelation at ``lag`` over pairs where both readings are observed."""
    Zc = Z - _nanmean(Z)[:, None]
    a, b = Zc[:, :-lag], Zc[:, lag:]
    ok = ~np.isnan(a) & ~np.isnan(b)
    num = np.where(ok, a * b, 0).sum(1)
    den = np.sqrt(np.where(ok, a * a, 0).sum(1) * np.where(ok, b * b, 0).sum(1))
    return np.where((ok.sum(1) >= min_pairs) & (den > 0), num / np.where(den > 0, den, 1), np.nan)


def _break_stats(lm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best single change point on each row's valid monthly log means: (shift after-before, relative position)."""
    shift = np.full(len(lm), np.nan)
    pos = np.full(len(lm), np.nan)
    for i, row in enumerate(lm):
        v = row[~np.isnan(row)]
        n = len(v)
        if n < 6:
            continue
        cs = np.cumsum(v); cs2 = np.cumsum(v * v)
        k = np.arange(3, n - 2)                        # at least 3 months each side
        left_n, right_n = k, n - k
        left_s, right_s = cs[k - 1], cs[-1] - cs[k - 1]
        sse = (cs2[k - 1] - left_s ** 2 / left_n) + ((cs2[-1] - cs2[k - 1]) - right_s ** 2 / right_n)
        b = int(np.argmin(sse))
        shift[i] = right_s[b] / right_n[b] - left_s[b] / left_n[b]
        pos[i] = k[b] / n
    return shift, pos


def _slope(lm: np.ndarray) -> np.ndarray:
    """OLS slope of monthly log means per year (12 months), NaN with fewer than 6 valid months."""
    t = np.arange(lm.shape[1], dtype=float)[None, :]
    ok = ~np.isnan(lm)
    n = ok.sum(1)
    tm = np.where(ok, t, 0).sum(1) / np.maximum(n, 1)
    vm = np.where(ok, lm, 0).sum(1) / np.maximum(n, 1)
    cov = np.where(ok, (t - tm[:, None]) * (np.nan_to_num(lm) - vm[:, None]), 0).sum(1)
    var = np.where(ok, (t - tm[:, None]) ** 2, 0).sum(1)
    return np.where((n >= 6) & (var > 0), 12 * cov / np.where(var > 0, var, 1), np.nan)


# ----------------------------------------------------------------------------- groups
def level(X, dates, ctx):
    q = _nanquantile(X, [0.1, 0.25, 0.5, 0.75, 0.9])
    y16 = (dates.year == 2016)
    last90 = np.arange(len(dates)) >= len(dates) - 90
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mx = np.nanmax(X, 1)
    return {"lvl_mean": ctx["mean"], "lvl_median": q[2], "lvl_q10": q[0], "lvl_q25": q[1],
            "lvl_q75": q[3], "lvl_q90": q[4], "lvl_max": mx,
            "lvl_mean_2016": _nanmean(X[:, y16]), "lvl_mean_pre2016": _nanmean(X[:, ~y16]),
            "lvl_mean_last90": _nanmean(X[:, last90])}


def variability(X, dates, ctx):
    Z = ctx["logX"]
    std = _nanstd(X)
    q25, q50, q75 = _nanquantile(X, [0.25, 0.5, 0.75])
    zc = Z - _nanmean(Z)[:, None]
    sd_z = _nanstd(Z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        skew = _nanmean(zc ** 3) / np.where(sd_z > 0, sd_z ** 3, np.nan)
        kurt = _nanmean(zc ** 4) / np.where(sd_z > 0, sd_z ** 4, np.nan) - 3
        d = np.abs(np.diff(Z, axis=1))
        max_jump = np.nanmax(d, 1)
    return {"var_std": std, "var_cv": _div(std, ctx["mean"]), "var_iqr_rel": _div(q75 - q25, q50 + EPS),
            "var_std_log": sd_z, "var_skew_log": skew, "var_kurt_log": kurt,
            "var_mean_abs_diff_log": _nanmean(d), "var_max_jump_log": max_jump}


def zeros(X, dates, ctx):
    obs, active = ctx["obs"], ctx["active"]
    zero = (X == 0)
    za = zero & active
    zs = P.run_stats(za)
    r, _, L = P.runs(za)
    n_obs = np.maximum(obs.sum(1), 1)
    t = np.arange(X.shape[1])[None, :]
    fp, lp = ctx["first_pos"], ctx["last_pos"]
    return {"zero_share_obs": zero.sum(1) / n_obs,
            "zero_share_active": za.sum(1) / np.maximum((active & obs).sum(1), 1),
            "zero_longest_run_active": zs["longest"],
            "zero_n_spells7_active": np.bincount(r[L >= 7], minlength=len(X)),
            "zero_all": (fp < 0).astype(float),
            "zero_before_first_use": (zero & (t < fp[:, None])).sum(1) / n_obs,
            "zero_after_last_use": (zero & (t > lp[:, None]) & (fp[:, None] >= 0)).sum(1) / n_obs}


def missing(X, dates, ctx):
    miss = ~ctx["obs"]
    lead, trail = P.edge_missing_mask(X)
    interior = miss & ~lead & ~trail
    gs = P.run_stats(interior)
    first, _ = P.observed_span(X)
    y16 = (dates.year == 2016)
    return {"miss_share": miss.mean(1), "miss_lead_share": lead.mean(1), "miss_trail_share": trail.mean(1),
            "miss_interior_share": interior.mean(1), "miss_longest_gap": gs["longest"],
            "miss_n_gaps": gs["count"], "miss_share_pre2016": miss[:, ~y16].mean(1),
            "miss_share_2016": miss[:, y16].mean(1),
            "miss_first_obs": np.where(first >= 0, first / X.shape[1], np.nan)}


def change(X, dates, ctx):
    mm, months = ctx["monthly"], ctx["months"]
    lm = np.log1p(mm)
    shift, pos = _break_stats(lm)
    yr = np.array([m.year for m in months]); mo = np.array([m.month for m in months])
    def mean_cols(mask):
        return _nanmean(mm[:, mask])
    m16 = (yr == 2016)
    m15_10 = (yr == 2015) & (mo <= 10)
    d = np.diff(lm, axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        max_drop = np.nanmin(d, 1)
        max_rise = np.nanmax(d, 1)
        med_m = np.nanmedian(mm, 1)
        min_m = np.nanmin(mm, 1)
    first3 = np.full(len(X), np.nan); last3 = np.full(len(X), np.nan)
    for i, row in enumerate(mm):
        v = row[~np.isnan(row)]
        if len(v) >= 6:
            first3[i], last3[i] = v[:3].mean(), v[-3:].mean()
    return {"chg_break_shift": shift, "chg_break_pos": pos, "chg_slope": _slope(lm),
            "chg_yoy_16_15": np.log((mean_cols(m16) + EPS) / (mean_cols(m15_10) + EPS)),
            "chg_yoy_15_14": np.log((mean_cols(yr == 2015) + EPS) / (mean_cols(yr == 2014) + EPS)),
            "chg_2016_vs_pre": np.log((mean_cols(m16) + EPS) / (mean_cols(~m16) + EPS)),
            "chg_last3_vs_first3": np.log((last3 + EPS) / (first3 + EPS)),
            "chg_max_mom_drop": max_drop, "chg_max_mom_rise": max_rise,
            "chg_n_drops50": np.where(np.isnan(d), False, d < np.log(0.5)).sum(1).astype(float),
            "chg_min_month_rel": np.log((min_m + EPS) / (med_m + EPS))}


def seasonal(X, dates, ctx):
    shape = X / np.where(ctx["mean"] > 0, ctx["mean"], np.nan)[:, None]
    dow = dates.dayofweek.to_numpy(); mon = dates.month.to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        g_dow = pd.DataFrame(shape.T).groupby(dow).mean().to_numpy()
        g_mon = pd.DataFrame(shape.T).groupby(mon).mean().to_numpy()
        dow_amp = np.nanmax(g_dow, 0) - np.nanmin(g_dow, 0)
        mon_amp = np.nanmax(g_mon, 0) - np.nanmin(g_mon, 0)
    weekend = _nanmean(X[:, dow >= 5]); weekday = _nanmean(X[:, dow < 5])
    summer = _nanmean(X[:, np.isin(mon, [7, 8])]); winter = _nanmean(X[:, np.isin(mon, [12, 1, 2])])
    return {"sea_dow_amp": dow_amp, "sea_weekend_ratio": np.log((weekend + EPS) / (weekday + EPS)),
            "sea_month_amp": mon_amp, "sea_summer_winter": np.log((summer + EPS) / (winter + EPS))}


def dependence(X, dates, ctx):
    Z = ctx["logX"]
    a = {k: acf_observed(Z, k) for k in (1, 6, 7, 8, 30, 91, 364)}
    return {"dep_acf1": a[1], "dep_acf7": a[7], "dep_acf30": a[30], "dep_acf91": a[91],
            "dep_acf364": a[364], "dep_week_peak": a[7] - (a[6] + a[8]) / 2}


def monthly(X, dates, ctx):
    lm = np.log1p(ctx["monthly"])
    return {f"mon_{m.year}_{m.month:02d}": lm[:, j] for j, m in enumerate(ctx["months"])}


GROUP_FUNCS = {"level": level, "variability": variability, "zeros": zeros, "missing": missing,
               "change": change, "seasonal": seasonal, "dependence": dependence, "monthly": monthly}


def _context(X: np.ndarray, dates: pd.DatetimeIndex) -> dict:
    obs = ~np.isnan(X)
    pos = X > 0
    first_pos = np.where(pos.any(1), pos.argmax(1), -1)
    last_pos = np.where(pos.any(1), X.shape[1] - 1 - pos[:, ::-1].argmax(1), -1)
    t = np.arange(X.shape[1])[None, :]
    active = (t >= first_pos[:, None]) & (t <= last_pos[:, None]) & (first_pos[:, None] >= 0)
    mm, months = monthly_means(X, dates)
    return {"obs": obs, "mean": _nanmean(X), "logX": np.log1p(X), "first_pos": first_pos,
            "last_pos": last_pos, "active": active, "monthly": mm, "months": months}


def build_features(X: np.ndarray, dates: pd.DatetimeIndex, groups: list[str] | None = None,
                   cap: str | None = None) -> pd.DataFrame:
    """Feature table (one row per customer, in the order of ``X``)."""
    X = cap_spikes(np.asarray(X, dtype=np.float64), cap)
    ctx = _context(X, dates)
    cols: dict[str, np.ndarray] = {}
    for g in groups or GROUPS:
        cols.update(GROUP_FUNCS[g](X, dates, ctx))
    F = pd.DataFrame({k: np.asarray(v, dtype=np.float64) for k, v in cols.items()})
    return F.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def group_of(column: str) -> str:
    prefix = column.split("_")[0]
    return {"lvl": "level", "var": "variability", "zero": "zeros", "miss": "missing", "chg": "change",
            "sea": "seasonal", "dep": "dependence", "mon": "monthly"}[prefix]


def columns_for(F: pd.DataFrame, groups: list[str]) -> list[str]:
    return [c for c in F.columns if group_of(c) in groups]


def cached_features(data, cap: str | None = None) -> pd.DataFrame:
    """Features for every customer in ``data`` (all groups), cached by CONS_NO in data/processed/."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"features_cap-{cap or 'none'}.parquet"
    if path.exists():
        F = pd.read_parquet(path)
        if set(data.ids) <= set(F.index):
            return F.loc[data.ids]
    F = build_features(data.X, data.dates, cap=cap)
    F.index = pd.Index(data.ids, name="CONS_NO")
    F.to_parquet(path)
    return F
