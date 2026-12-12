# %% [markdown]
# # 02 · Exploratory data analysis (training customers only)
#
# Questions: how do theft-labelled and normal customers differ in *level*, *distribution*,
# *weekly/seasonal shape*, *zero spells*, *sudden drops / trend breaks* and *temporal dependence*?
# Each finding is turned into a hypothesis that stage 4 (features) or stage 5 (sequence
# models) tests. The locked test set is never loaded here.

# %%
import sys, pathlib, warnings
ROOT = pathlib.Path.cwd().parent
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import average_precision_score as AP
from src import data as D, preprocessing as P, viz as V
warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 140)

tr, folds = D.load_train()
X, y, dates = tr.X.astype(np.float64), tr.y, tr.dates
miss = np.isnan(X)
print(f"training customers: {len(y)} | theft-labelled: {y.sum()} ({y.mean():.2%}) | days: {X.shape[1]}")

# %% [markdown]
# ## 1. Class balance and consumption level

# %%
cust_mean = np.nanmean(X, 1)
cust_med = np.nanmedian(X, 1)
lvl = pd.DataFrame({"y": y, "mean": cust_mean, "median": cust_med})
print(lvl.groupby("y")[["mean", "median"]].describe(percentiles=[.25, .5, .75]).T.round(2))
print("\nMann-Whitney U on customer mean (normal vs theft): p =",
      f"{stats.mannwhitneyu(cust_mean[(y == 0) & ~np.isnan(cust_mean)], cust_mean[(y == 1) & ~np.isnan(cust_mean)]).pvalue:.2e}")

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
bins = np.linspace(-2, 4.5, 60)
for c in (0, 1):
    v = np.log10(cust_mean[(y == c) & (cust_mean > 0)])
    ax.hist(v, bins=bins, density=True, histtype="step", lw=2, color=V.CLASS_COLORS[c], label=V.CLASS_NAMES[c])
ax.set(xlabel="log10(mean daily kWh per customer)", ylabel="density",
       title="Theft-labelled customers sit at a higher consumption level")
ax.legend()
V.savefig(fig, "02_customer_level"); plt.show()


# %% [markdown]
# **Finding 1: theft-labelled customers consume more.** Median daily mean 8.8 vs 5.5 kWh
# (p < 1e-170), and the heavy tail of very large consumers is mostly theft-labelled. Level alone is the
# single strongest statistic in this notebook (AP 0.19, 2.2× prevalence; §9). Possible explanations
# include inspections concentrating on larger accounts (selection bias in the labels) and commercial
# users having more incentive to steal. Both are plausible and cannot be separated with this data.
# **H3:** level/distribution features form the strongest feature family.

# %% [markdown]
# ## 2. Skewness of readings and candidate transforms
# Pooled readings and per-customer skewness, raw vs log1p. Transforms matter for linear
# models and neural networks (tree models are invariant to monotone transforms).

# %%
obs_vals = X[~miss]
print(f"pooled skewness raw: {stats.skew(obs_vals):.1f} | log1p: {stats.skew(np.log1p(obs_vals)):.2f}")
sk_raw = stats.skew(X, axis=1, nan_policy="omit")
sk_log = stats.skew(np.log1p(X), axis=1, nan_policy="omit")
print("median per-customer skewness raw/log1p:",
      np.round(np.nanmedian(np.asarray(sk_raw, float)), 2), np.round(np.nanmedian(np.asarray(sk_log, float)), 2))
print("per-customer skewness (raw) by class:", pd.Series(np.asarray(sk_raw, float)).groupby(y).median().round(2).to_dict())


# %% [markdown]
# **Finding 2: skew is a scale problem that log1p solves.** Pooled raw skewness is about 2,400 (driven by
# spikes and large users); after log1p it is 0.20, and the median customer's log1p skewness is 0.01.
# → **D8:** every model input works on log1p(kWh). Tree models are invariant to the transform; for
# linear and neural models, global vs per-customer scaling is compared experimentally.

# %% [markdown]
# ## 3. Consumption over calendar time
# Absolute medians are dominated by a few large users, so each customer is first divided by
# their own mean (a *shape* view); curves show the average shape per class, smoothed over 7 days.

# %%
shape = X / np.where(cust_mean > 0, cust_mean, np.nan)[:, None]
daily = pd.DataFrame({c: np.nanmean(shape[y == c], 0) for c in (0, 1)}, index=dates)
fig, ax = plt.subplots(figsize=(9, 3.8))
for c in (0, 1):
    ax.plot(daily.index, daily[c].rolling(7, center=True, min_periods=1).mean(), color=V.CLASS_COLORS[c],
            lw=1.6, label=V.CLASS_NAMES[c])
ax.axhline(1, color=V.NEUTRAL, lw=1)
ax.set(ylabel="consumption / customer mean", title="Average consumption shape over time (7-day smoothed)")
ax.legend(loc="upper left")
V.savefig(fig, "02_shape_over_time"); plt.show()
yr = pd.Series(dates.year, index=dates)
print("mean shape by year:", {int(k): tuple(np.round(daily.loc[yr == k].mean().to_numpy(), 3)) for k in (2014, 2015, 2016)})


# %% [markdown]
# **Finding 3: theft-labelled consumption *rises* over the observation window.** Relative to their own
# average, theft-labelled customers sit at 0.82 in 2014, 0.92 in 2015 and 1.19 in 2016 (normal customers:
# 1.00, 0.93, 1.05). Both classes share the summer peaks, and normal customers show clearer winter peaks
# in early 2014 and 2015.
#
# This is the opposite of the textbook "consumption drops when theft starts" pattern. A plausible
# explanation is **label timing**: if customers were labelled after an inspection and their metering was
# then corrected, recorded consumption would rise *after* detection. In that case part of the learnable
# signal is a consequence of detection, not a precursor of theft. This cannot be verified (inspection
# dates are not published) and is listed as a key limitation. **H4:** long-range change features
# (level shift, year-on-year ratio) carry strong signal; tested in stage 4.

# %% [markdown]
# ## 4. Weekly and seasonal profiles

# %%
dow = pd.DataFrame({c: pd.Series(np.nanmean(shape[y == c], 0), index=dates).groupby(dates.dayofweek).mean()
                    for c in (0, 1)})
month = pd.DataFrame({c: pd.Series(np.nanmean(shape[y == c], 0), index=dates).groupby(dates.month).mean()
                      for c in (0, 1)})
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for c in (0, 1):
    axes[0].plot(range(7), dow[c], marker="o", color=V.CLASS_COLORS[c], label=V.CLASS_NAMES[c])
    axes[1].plot(range(1, 13), month[c], marker="o", color=V.CLASS_COLORS[c], label=V.CLASS_NAMES[c])
axes[0].set(xticks=range(7), xticklabels=list("MTWTFSS"), title="Day-of-week shape", ylabel="consumption / customer mean")
axes[1].set(xticks=range(1, 13), title="Month-of-year shape")
axes[1].legend(loc="upper center")
V.savefig(fig, "02_weekly_seasonal"); plt.show()
print("day-of-week range (max-min) normal/theft:", np.round(dow.max() - dow.min(), 3).tolist())
print("month-of-year range normal/theft:", np.round(month.max() - month.min(), 3).tolist())


# %% [markdown]
# **Finding 4: weekly periodicity is weak for both classes.** The day-of-week profile varies by only
# 2-3% of the mean and the per-customer weekly amplitude is the same for both classes (0.11). The
# seasonal (month-of-year) amplitude is similar at class level and slightly larger per customer for
# theft-labelled customers (1.15 vs 0.99). Zheng et al. (2018) motivated a 2-D weekly CNN with weekly
# periodicity; in this data, weekly structure does not separate the classes. Weekly reshaping is
# therefore not assumed to be the right inductive bias and is tested rather than adopted.

# %%
# per-customer weekly / seasonal strength
def per_customer_group_range(M, keys):
    g = pd.DataFrame(M.T).groupby(keys).mean().to_numpy()      # (groups, customers)
    return (np.nanmax(g, 0) - np.nanmin(g, 0))
dow_amp = per_customer_group_range(shape, dates.dayofweek.to_numpy())
mon_amp = per_customer_group_range(shape, dates.month.to_numpy())
print("median per-customer day-of-week amplitude:", pd.Series(dow_amp).groupby(y).median().round(3).to_dict())
print("median per-customer month-of-year amplitude:", pd.Series(mon_amp).groupby(y).median().round(3).to_dict())

# %% [markdown]
# ## 5. Individual trajectories
# Six random customers per class, weekly mean kWh (log scale). Gaps are missing weeks.

# %%
rng = np.random.default_rng(7)
week_key = dates.to_period("W").start_time
weekly = pd.DataFrame(X.T, index=week_key).groupby(level=0).mean().T.to_numpy()
wk_dates = pd.DatetimeIndex(sorted(set(week_key)))
fig, axes = plt.subplots(4, 3, figsize=(11, 8), sharex=True)
picks = {1: rng.choice(np.where((y == 1) & (miss.mean(1) < .5))[0], 6, replace=False),
         0: rng.choice(np.where((y == 0) & (miss.mean(1) < .5))[0], 6, replace=False)}
for k, (c, idx) in enumerate([(1, i) for i in picks[1]] + [(0, i) for i in picks[0]]):
    ax = axes.flat[k]
    ax.plot(wk_dates, np.log1p(weekly[idx]), color=V.CLASS_COLORS[c], lw=1.3)
    ax.set_title(f"{V.CLASS_NAMES[c]} #{k % 6 + 1}", fontsize=9, loc="left")
import matplotlib.dates as mdates
for ax in axes[:, 0]:
    ax.set_ylabel("log1p(kWh/day)")
for ax in axes.flat:
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.suptitle("Weekly consumption of sampled customers (top two rows: theft-labelled)", x=0.01, ha="left",
             fontweight="semibold")
fig.tight_layout()
V.savefig(fig, "02_trajectories"); plt.show()


# %% [markdown]
# **Finding 5: individual histories are heterogeneous.** Sampled theft-labelled customers show step-ups
# (#2, #6), isolated dips (#5) and an essentially all-zero history (#3). Normal customers also show
# abrupt level drops after gaps (#4). No single visual template identifies theft, which argues for
# models that combine several pattern types.

# %% [markdown]
# ## 6. Zero spells inside active consumption (H2)
# "Active span" = from the first to the last *positive* reading. Zero runs inside it are
# interruptions of an otherwise consuming meter, as opposed to all-zero or late-starting histories.

# %%
pos = X > 0
first_pos = np.where(pos.any(1), pos.argmax(1), -1)
last_pos = np.where(pos.any(1), X.shape[1] - 1 - pos[:, ::-1].argmax(1), -1)
t = np.arange(X.shape[1])[None, :]
active = (t >= first_pos[:, None]) & (t <= last_pos[:, None]) & (first_pos[:, None] >= 0)
zero_in_active = (X == 0) & active
zs = P.run_stats(zero_in_active)
r_, s_, L_ = P.runs(zero_in_active)
long_spells = np.bincount(r_[L_ >= 7], minlength=len(y))
act_days = np.maximum((active & ~miss).sum(1), 1)
eda = pd.DataFrame({"y": y,
                    "zero_share_active": zero_in_active.sum(1) / act_days,
                    "longest_zero_spell": zs["longest"],
                    "n_zero_spells_7d+": long_spells})
print(eda.groupby("y").agg(["mean", "median"]).T.round(3))
for col in eda.columns[1:]:
    print(f"AP({col}) = {AP(y, eda[col]):.4f}")
# zeros *outside* the active span: before the first / after the last positive reading
obs = ~miss
zero_before = ((X == 0) & (t < first_pos[:, None])).sum(1) / np.maximum(obs.sum(1), 1)
zero_after = ((X == 0) & (t > last_pos[:, None]) & (first_pos[:, None] >= 0)).sum(1) / np.maximum(obs.sum(1), 1)
edge = pd.DataFrame({"y": y, "zero_before_first_use": zero_before, "zero_after_last_use": zero_after,
                     "all_zero": first_pos < 0})
print(edge.groupby("y").mean().T.round(4))
for col in ["zero_before_first_use", "zero_after_last_use"]:
    print(f"AP({col}) high={AP(y, edge[col]):.4f} low={AP(y, -edge[col]):.4f}")
print("theft rate: customers with zero_after_last_use > 0:", round(y[zero_after > 0].mean(), 3), "n =", (zero_after > 0).sum())
print("theft rate: customers with zero_before_first_use > 0:", round(y[zero_before > 0].mean(), 3), "n =", (zero_before > 0).sum())
print("theft rate by number of >=7-day zero spells inside active span:")
print(eda.groupby(np.minimum(eda["n_zero_spells_7d+"], 4)).y.agg(["size", "mean"]).round(3))


# %% [markdown]
# **Finding 6: zero spells are not informative on their own (H2 not supported univariately).**
# Zero share inside the active span, the longest zero spell and the number of ≥7-day zero spells all
# have AP 0.083-0.086, equal to prevalence. Zeros before first use or after last use are not
# informative either. The elevated theft rate in the 5-50% zero-share bands seen in notebook 01 is
# therefore not explained by a simple zero pattern; it may interact with level. Zero features stay in
# the stage-4 ablation only to test for such interactions, and are dropped if they add nothing.

# %% [markdown]
# ## 7. Sudden drops and trend breaks
# Monthly means per customer; statistics computed on months with at least 10 observed days.
# * `yoy_2016_vs_2015`: Jan-Oct 2016 mean / Jan-Oct 2015 mean (year-on-year, season-matched).
# * `max_mom_drop`: largest month-over-month relative drop.
# * `break_ratio`: best single change point on monthly log means, mean after / mean before.

# %%
mkey = dates.to_period("M")
mdf = pd.DataFrame(X.T, index=mkey)
mmean = mdf.groupby(level=0).mean().T.to_numpy()
mcount = (~mdf.isna()).groupby(level=0).sum().T.to_numpy()
mmean[mcount < 10] = np.nan
months = sorted(set(mkey))
def masked_mean(M, cols):
    return np.nanmean(M[:, cols], 1)
m15 = [i for i, m in enumerate(months) if m.year == 2015 and m.month <= 10]
m16 = [i for i, m in enumerate(months) if m.year == 2016]
yoy = (masked_mean(mmean, m16) + 1e-3) / (masked_mean(mmean, m15) + 1e-3)
lm = np.log1p(mmean)
mom = np.nanmin(np.diff(lm, axis=1), axis=1)        # most negative log change between consecutive months
def break_ratio(row):
    v = row[~np.isnan(row)]
    if len(v) < 6:
        return np.nan
    best, br = -1, 0.0
    for k in range(3, len(v) - 2):
        a, b = v[:k].mean(), v[k:].mean()
        sse = ((v[:k] - a) ** 2).sum() + ((v[k:] - b) ** 2).sum()
        gain = ((v - v.mean()) ** 2).sum() - sse
        if gain > best:
            best, br = gain, b - a
    return br
brk = np.array([break_ratio(r) for r in lm])
chg = pd.DataFrame({"y": y, "log_yoy_2016_vs_2015": np.log(yoy), "max_mom_log_drop": mom, "break_log_shift": brk})
print(chg.groupby("y").agg(["mean", "median"]).T.round(3))
for col in chg.columns[1:]:
    v = chg[col].fillna(chg[col].median())
    print(f"{col:24s} AP(high)={AP(y, v):.4f} AP(low)={AP(y, -v):.4f}  missing={chg[col].isna().mean():.1%}")


# %% [markdown]
# **Finding 7: trend breaks are strongly informative, but in the *upward* direction.** The level shift
# at the best single change point in monthly log consumption has AP 0.16 (1.9× prevalence): the median
# theft-labelled customer shifts up by 0.56 log units vs 0.12 for normal customers. Year-on-year
# 2016/2015 is also higher for theft-labelled customers (AP 0.116, but missing for 28% of customers who
# lack 2015 data). Sudden month-over-month drops are only mildly more severe for theft-labelled
# customers (AP 0.110). See Finding 3 on label timing.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for c in (0, 1):
    for ax, col, lab in [(axes[0], "log_yoy_2016_vs_2015", "log(Jan-Oct 2016 mean / Jan-Oct 2015 mean)"),
                         (axes[1], "break_log_shift", "level shift at best change point (log)")]:
        v = np.sort(chg.loc[chg.y == c, col].dropna().clip(-4, 4).to_numpy())
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=V.CLASS_COLORS[c], label=V.CLASS_NAMES[c])
        ax.set_xlabel(lab)
axes[0].set(ylabel="cumulative share of customers", title="Year-on-year change")
axes[1].set_title("Largest level shift (trend break)")
axes[0].axvline(0, color=V.NEUTRAL, lw=1); axes[1].axvline(0, color=V.NEUTRAL, lw=1)
axes[1].legend(loc="lower right")
V.savefig(fig, "02_drops_and_breaks"); plt.show()

# %% [markdown]
# ## 8. Autocorrelation and periodicity
# Per-customer autocorrelation of log1p readings over pairs where both days are observed
# (no imputation), averaged by class.

# %%
Z = np.log1p(X)
Zc = Z - np.nanmean(Z, 1, keepdims=True)
lags = list(range(1, 36)) + [60, 91, 182, 364]
acf = {}
for k in lags:
    a, b = Zc[:, :-k], Zc[:, k:]
    ok = ~np.isnan(a) & ~np.isnan(b)
    n = ok.sum(1)
    num = np.where(ok, a * b, 0).sum(1)
    den = np.sqrt(np.where(ok, a * a, 0).sum(1) * np.where(ok, b * b, 0).sum(1))
    acf[k] = np.where((n > 30) & (den > 0), num / np.where(den > 0, den, 1), np.nan)
acf = pd.DataFrame(acf)
acf_cls = acf.groupby(y).mean().T
print(acf_cls.loc[[1, 2, 7, 14, 30, 91, 182, 364]].round(3).rename(columns={0: "normal", 1: "theft"}))
fig, ax = plt.subplots(figsize=(8, 3.6))
short = [k for k in lags if k <= 35]
for c in (0, 1):
    ax.plot(short, acf_cls.loc[short, c], marker="o", ms=4, color=V.CLASS_COLORS[c], label=V.CLASS_NAMES[c])
ax.set(xlabel="lag (days)", ylabel="mean autocorrelation", title="Autocorrelation of daily log consumption")
ax.legend()
V.savefig(fig, "02_autocorrelation"); plt.show()
w7 = acf[7] - (acf[6] + acf[8]) / 2
print("weekly peak (acf7 - mean(acf6, acf8)) median by class:", w7.groupby(y).median().round(4).to_dict())
for k in [1, 7, 30, 364]:
    v = acf[k].fillna(acf[k].median())
    print(f"AP(acf lag {k:3d}) high={AP(y, v):.4f} low={AP(y, -v):.4f}")


# %% [markdown]
# **Finding 8: higher short-lag autocorrelation for theft-labelled customers reflects
# non-stationarity.** Autocorrelation is higher for theft-labelled customers at every lag up to about
# 3 months (lag 1: 0.82 vs 0.72; lag 91: 0.14 vs 0.04) but *lower* at lag 364 (-0.02 vs 0.06). This is
# the signature of slow level shifts rather than richer daily dynamics: a series that drifts upward is
# autocorrelated at short lags and loses its annual repetition. There is no weekly peak in either class.

# %% [markdown]
# ## 9. Univariate signal map
# Which *families* of statistics separate the classes on their own? Each statistic is used
# directly as a ranking score (best direction shown). This is a descriptive map, not feature
# selection: the final feature set is chosen by cross-validated ablation in stage 4.

# %%
with np.errstate(all="ignore"):
    base = pd.DataFrame({
        "level: mean": cust_mean, "level: median": cust_med, "level: max": np.nanmax(X, 1),
        "variability: std/mean": np.nanstd(X, 1) / np.where(cust_mean > 0, cust_mean, np.nan),
        "variability: skew(log1p)": np.asarray(sk_log, float),
        "zeros: share of observed": (X == 0).sum(1) / np.maximum((~miss).sum(1), 1),
        "zeros: share inside active span": eda["zero_share_active"],
        "zeros: >=7-day spells inside active": eda["n_zero_spells_7d+"],
        "missing: share": miss.mean(1),
        "missing: longest interior gap": P.run_stats(miss & ~np.logical_or(*P.edge_missing_mask(X)))["longest"],
        "change: log YoY 2016/2015": chg["log_yoy_2016_vs_2015"],
        "change: max month drop": chg["max_mom_log_drop"],
        "change: break shift": chg["break_log_shift"],
        "season: day-of-week amplitude": dow_amp, "season: month amplitude": mon_amp,
        "dependence: acf lag 1": acf[1], "dependence: acf lag 7": acf[7], "dependence: acf lag 364": acf[364],
    })
rows = []
for col in base.columns:
    v = base[col].astype(float)
    v = v.fillna(v.median())
    hi, lo = AP(y, v), AP(y, -v)
    rows.append((col, max(hi, lo), "high" if hi >= lo else "low"))
sig = pd.DataFrame(rows, columns=["statistic", "best AP", "theft when"]).sort_values("best AP", ascending=False)
sig["lift vs prevalence"] = (sig["best AP"] / y.mean()).round(2)
print(sig.round(4).to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(8, 5.2))
s = sig.iloc[::-1]
ax.barh(s.statistic, s["best AP"], color=V.NORMAL, height=0.6)
ax.axvline(y.mean(), color=V.TEXT2, lw=1.2, ls="--")
ax.text(y.mean() + 0.002, -0.9, "prevalence", color=V.TEXT2, fontsize=8)
ax.set(xlabel="average precision of the statistic alone (training customers)",
       title="No single statistic is close to sufficient")
ax.grid(axis="y", visible=False)
V.savefig(fig, "02_univariate_signal"); plt.show()

# %% [markdown]
# **Finding 9: no single statistic is close to sufficient.** The best one (customer mean) reaches AP
# 0.19. The informative families are, in order: **level**, **long-range change / trend break**,
# **temporal dependence** (largely the same non-stationarity), and **interior missingness**.
# Zero-based, variability and weekly-seasonal statistics are near prevalence on their own.
#
# ## Where is the signal? Implications for modelling
#
# | Question | Evidence so far | Consequence |
# |---|---|---|
# | Statistical / behavioural? | Level is the strongest single family (H3) | Engineered level/distribution features are essential; per-customer normalisation for sequence models risks deleting the strongest signal → test global vs per-customer scaling |
# | Local temporal patterns (days)? | Weak weekly periodicity, zero spells uninformative | Small convolution kernels on daily data alone are unlikely to be enough |
# | Long-term sequential structure (months)? | Trend breaks, YoY change, ACF up to 90 days (H4) | Sequence models need a long receptive field (pooling / dilation, or weekly-aggregated inputs for RNNs) |
# | Missingness? | Interior gaps informative (H1), but tied to the pre-2016 collection regime | Measure its contribution separately; keep a mask channel for sequence models |
# | Combination? | Several weak, partly independent families | Multivariate models (boosting) and a hybrid of engineered + learned features are justified experiments |
#
# **Hypotheses carried forward:** H1 missingness features help · H2 zero-spell features help only
# through interactions (expected: no) · H3 level features are the strongest family · H4 change /
# trend-break features add signal beyond level · H5 sequence models gain from global (level-preserving)
# scaling over per-customer scaling · H6 sequence models need a monthly-scale receptive field.

