# %% [markdown]
# # 01 · Data handling and quality investigation
#
# **Goal:** understand the raw SGCC file completely, apply only *structural* repairs,
# lock away a stratified 15% test set, and then study missingness, zero readings,
# extreme values and imputation on the **training customers only**.
#
# Raw data: `data/raw/data.csv` from the authors' release
# (github.com/henryRDlab/ElectricityTheftDetection @ `8db682e`), produced by
# `scripts/download_data.py` with pinned SHA-256 checksums.

# %%
import sys, pathlib, hashlib
ROOT = pathlib.Path.cwd().parent
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score as AP
from src import data as D, preprocessing as P, viz as V
pd.set_option("display.width", 140, "display.max_columns", 20)

# %% [markdown]
# ## 1. Structural checks on the raw file (all customers)
# These checks concern file integrity only (types, IDs, labels, calendar) and do not
# look at value distributions, so running them before the split leaks nothing.

# %%
raw = pd.read_csv(D.RAW_CSV)
print("raw shape:", raw.shape)
print("first columns:", list(raw.columns[:4]), "...", list(raw.columns[-2:]))
print("dtypes:", raw.dtypes.value_counts().to_dict())
print("CONS_NO unique:", raw.CONS_NO.nunique(), "| null IDs:", raw.CONS_NO.isna().sum())
print("FLAG values:", raw.FLAG.value_counts().to_dict())
print("label of first 3615 rows:", raw.FLAG.iloc[:3615].unique(), "| remaining rows:", raw.FLAG.iloc[3615:].unique())

# %%
data = D.parse_raw(raw)
for k, v in data.report.items():
    print(f"{k:32s} {v}")


# %% [markdown]
# **Findings.** 42,372 unique 32-character IDs, labels strictly 0/1 (3,615 theft = 8.53%), no
# negative or non-numeric readings. Three structural problems were found and repaired in `src/data.py`:
#
# 1. Date columns are stored in *string* order (`2014/1/1, 2014/1/10, 2014/1/11, …`) and are re-sorted chronologically.
# 2. One calendar day, **2016-09-18, is absent** from the file (1,034 columns for a 1,035-day period).
#    It is inserted as an all-missing day so the series stay on a regular daily grid, which weekly
#    profiles and convolutions rely on.
# 3. **Rows are sorted by label** (all 3,615 thieves first). Row position is a perfect label leak, so the
#    split is built from alphabetically sorted IDs and no model ever sees row order.

# %% [markdown]
# ## 2. Duplicates and degenerate customers (all customers)
# Identical consumption histories under different IDs would leak information between
# the train and test sets, so they must be checked before splitting.

# %%
X_all, y_all = data.X, data.y
filled = np.where(np.isnan(X_all), -1.0, X_all)
h = pd.util.hash_pandas_object(pd.DataFrame(filled), index=False).to_numpy()
trivial = np.nan_to_num(X_all) .sum(1) == 0          # every reading is 0 or missing
allnan = np.isnan(X_all).all(1)
g = pd.DataFrame({"h": h, "y": y_all, "trivial": trivial})
dup = g[g.h.duplicated(keep=False)]
print(f"rows sharing an identical history with another row: {len(dup)}")
print(f"  of which all-zero/all-missing ('trivial'): {dup.trivial.sum()}")
nt = dup[~dup.trivial].groupby("h").y.agg(["size", "min", "max"])
print(f"  non-trivial duplicate groups: {len(nt)} (sizes {nt['size'].tolist()}, label conflicts: {(nt['min'] != nt['max']).sum()})")
print(f"\ntrivial customers (no positive reading): {trivial.sum()}  theft share {y_all[trivial].mean():.3f}")
print(f"all-missing customers: {allnan.sum()}  labels {np.bincount(y_all[allnan], minlength=2).tolist()}")


# %% [markdown]
# **Findings.** 1,010 of the 1,014 rows that share a history with another row are *trivial* customers
# whose readings are all zero or missing: identical by construction, not copied customers. The other
# two pairs are normal customers with near-zero use and agree on the label. There is no evidence of
# duplicated customers, so nothing is removed and there is no cross-split leakage to fix.
#
# The 2,114 trivial customers are kept: only 1.7% of them are labelled theft (vs 8.5% overall), which
# is information in its own right. The 5 all-missing customers (3 theft) are kept as well; any model can
# only score them from the absence of data, and that limitation is documented.

# %% [markdown]
# ## 3. Locked test split
# Stratified 15% split on customer ID order (seed 42), plus 5 stratified CV folds on the
# training customers. The split file lives in `data/splits/` (git-ignored); its content
# hash is recorded so any regeneration can be verified.

# %%
split = D.load_split()
print(split.groupby("split").FLAG.agg(n="size", theft="sum", rate="mean"))
print(split[split.split == "train"].groupby("fold").FLAG.agg(n="size", theft="sum", rate="mean"))
test_ids = sorted(split.loc[split.split == "test", "CONS_NO"])
print("test-ID sha256[:16]:", hashlib.sha256("\n".join(test_ids).encode()).hexdigest()[:16])

# %% [markdown]
# **From here on, everything uses training customers only.**

# %%
tr, folds = D.load_train(data)
X, y, dates = tr.X, tr.y, tr.dates
miss = np.isnan(X)
lead, trail = P.edge_missing_mask(X)
interior = miss & ~lead & ~trail
print(f"train customers: {len(y)}  theft rate {y.mean():.4f}")
print(f"missing readings: {miss.mean():.3%}")
print(f"  leading (before first reading): {lead.sum() / miss.sum():.1%} of missing")
print(f"  trailing (after last reading):  {trail.sum() / miss.sum():.1%} of missing")
print(f"  interior gaps:                  {interior.sum() / miss.sum():.1%} of missing")


# %% [markdown]
# **Findings.** About 72% of missing readings are *leading*: the customer's series starts after
# 1 Jan 2014 (late connection or enrolment). Interior gaps are 27.5% and trailing gaps are negligible.
# These have different meanings and are analysed separately.

# %% [markdown]
# ## 4. Missingness by customer, date and class

# %%
cust = pd.DataFrame({
    "y": y, "miss": miss.mean(1), "lead": lead.mean(1), "trail": trail.mean(1),
    "interior": interior.mean(1), "longest_gap": P.run_stats(interior)["longest"],
    "n_gaps": P.run_stats(interior)["count"],
})
summary = cust.groupby("y").agg(["mean", "median"]).T.round(3)
summary.columns = ["normal", "theft"]
print(summary)
print("\ncustomers with no missing reading:", (cust["miss"] == 0).groupby(cust.y).mean().round(3).to_dict())


# %% [markdown]
# **Findings.** Theft-labelled customers have more missing data (median 21% vs 9% of days) and much
# longer interior gaps (mean longest gap 102 vs 58 days), but fewer separate gaps (median 3 vs 5).
# No customer is complete, partly because 2016-09-18 is missing for everyone.

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
for c in (0, 1):
    v = np.sort(cust.loc[cust.y == c, "miss"].to_numpy())
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=V.CLASS_COLORS[c], label=V.CLASS_NAMES[c])
ax.set(xlabel="share of a customer's 1,035 days that are missing", ylabel="cumulative share of customers",
       title="Theft-labelled customers have more missing days")
ax.legend(loc="lower right")
V.savefig(fig, "01_missing_per_customer_ecdf"); plt.show()

# %%
by_day = pd.DataFrame({c: miss[y == c].mean(0) for c in (0, 1)}, index=dates)
fig, ax = plt.subplots(figsize=(9, 3.8))
for c in (0, 1):
    ax.plot(by_day.index, by_day[c], color=V.CLASS_COLORS[c], lw=1.5, label=V.CLASS_NAMES[c])
ax.set(ylabel="share of customers missing", title="Coverage jumps on 1 Jan 2016; before it, theft-labelled customers miss more days")
ax.legend(loc="upper right")
V.savefig(fig, "01_missing_by_date"); plt.show()
print("days where >50% of customers are missing:", (miss.mean(0) > 0.5).sum())
print("worst days:", by_day.mean(1).sort_values(ascending=False).head(5).round(3).to_dict())


# %% [markdown]
# **Interpretation.** Missingness is dominated by a *data-collection regime change*: on 1 Jan 2016 the
# share of customers missing drops from roughly 40% to about 2%. Before that date, the theft-labelled
# group is missing more often, and the gap widens through 2015 (about 54% vs 42% by December 2015).
# 2014-10-03 (99.8% missing) and the inserted 2016-09-18 are system-wide outages.
#
# This matters for the whole project: a model can exploit *how the utility collected data* for
# inspected customers rather than *how customers consumed electricity*. The contribution of
# missingness features is therefore measured explicitly in the feature ablation (stage 4), and the
# 2016-only period, where coverage is nearly complete, is used as a robustness check.

# %%
r, s, L = P.runs(interior)
gaps = pd.DataFrame({"y": y[r], "len": L})
bins = [0, 1, 3, 7, 30, 90, 10_000]
labels = ["1", "2-3", "4-7", "8-30", "31-90", ">90"]
gaps["bucket"] = pd.cut(gaps.len, bins, labels=labels)
tab = pd.crosstab(gaps.bucket, gaps.y, normalize="columns").round(3)
tab.columns = ["normal", "theft"]
print(f"interior gaps: {len(gaps)}; median length {gaps.len.median():.0f} days, 90th pct {gaps.len.quantile(.9):.0f}")
print(tab)


# %% [markdown]
# **Findings.** Most interior gaps are short (median 2 days, 90% at most 6 days), but theft-labelled
# customers have twice the share of very long gaps (>90 days: 5.8% vs 2.7% of their gaps).

# %% [markdown]
# ### Does missingness itself carry predictive signal?
# Each statistic is used directly as a score (no fitting), so its average precision on
# the training customers is a fair descriptive measure. Prevalence (the AP of a random
# score) is the reference. Lower missingness for thieves means the *negated* statistic
# ranks thieves first, so both directions are shown.

# %%
prev = y.mean()
rows = []
for col in ["miss", "lead", "trail", "interior", "longest_gap", "n_gaps"]:
    rows.append((col, AP(y, cust[col]), AP(y, -cust[col])))
print(f"prevalence (random ranking AP): {prev:.4f}")
print(pd.DataFrame(rows, columns=["statistic", "AP(high=theft)", "AP(low=theft)"]).round(4).to_string(index=False))


# %% [markdown]
# **Findings.** Missingness is a weak but real signal. The longest interior gap alone reaches AP 0.122
# (1.43× the 0.085 prevalence) and the interior-gap share 0.118, while leading missingness carries
# almost nothing. **Hypothesis H1:** gap-based missingness features add predictive value; it is tested in
# the feature ablation, together with how much of the final score relies on them (see the regime-change
# caveat above). Consequence for preprocessing: imputation must never erase where data was missing, so
# sequence models get an explicit mask channel.

# %% [markdown]
# ## 5. Zero readings
# A zero is an *observed* reading (distinct from NaN). It may mean a vacant property,
# a disconnected meter, or bypassed metering - so zeros are investigated, not removed.

# %%
obs = ~miss
zero = (X == 0)
cust["zero_frac_obs"] = np.divide(zero.sum(1), obs.sum(1), out=np.full(len(y), np.nan), where=obs.sum(1) > 0)
cust["longest_zero_run"] = P.run_stats(zero)["longest"]
cust["all_zero"] = (np.nan_to_num(X).sum(1) == 0)
z = cust.groupby("y")[["zero_frac_obs", "longest_zero_run", "all_zero"]].agg(["mean", "median"]).T.round(3)
z.columns = ["normal", "theft"]
print(z)
zf = cust.zero_frac_obs.fillna(1.0)
print("\nAP(zero share of observed readings):", round(AP(y, zf), 4), "| AP(longest zero run):", round(AP(y, cust.longest_zero_run), 4))
print("theft rate among customers by zero-share band:")
print(cust.assign(band=pd.cut(zf, [-0.01, 0, 0.05, 0.2, 0.5, 0.99, 1.0])).groupby("band", observed=True).y.agg(["size", "mean"]).round(3))


# %% [markdown]
# **Findings.** The naive "zero = theft" idea is wrong for this data. Theft-labelled customers have
# *fewer* zero readings on average, and all-zero customers are mostly normal (1.0% of thieves vs 5.3% of
# normal customers are all-zero). The relationship is **non-monotonic**: customers with 5-50% zero days
# have an elevated theft rate (11-12%), while customers with a few zeros sit at 7.5% and customers who
# are almost always zero at 1.7%. One plausible reading is that permanent zeros are vacant or
# disconnected premises, while intermittent zero spells inside otherwise active consumption are the
# suspicious pattern. That is why a single monotonic zero score fails (AP 0.076, below prevalence).
#
# **Hypothesis H2:** features that separate *intermittent* zero spells within active consumption from
# all-zero histories help, even though overall zero share does not. Tested in stage 4.

# %% [markdown]
# ## 6. Extreme values

# %%
mx = np.nanmax(np.where(miss.all(1, keepdims=True), 0, X), axis=1)
med = np.nanmedian(np.where(miss.all(1, keepdims=True), 0, X), axis=1)
q = np.nanquantile(X, [0.5, 0.9, 0.99, 0.999, 0.9999])
print("training reading quantiles (50/90/99/99.9/99.99%):", np.round(q, 1))
ext = pd.DataFrame({"y": y, "max": mx, "median": med})
top = ext.sort_values("max", ascending=False).head(12)
top["max/median"] = (top["max"] / top["median"].replace(0, np.nan)).round(0)
# how many days of each top customer exceed 10x their median?
idx = top.index.to_numpy()
top["days>10x_median"] = [(X[i] > 10 * max(med[i], 1e-9)).sum() for i in idx]
print(top.round(1).to_string())
print("\ncustomers with any reading > 10,000 kWh/day:", (mx > 1e4).sum(), "theft share:", ext.y[mx > 1e4].mean().round(3))


# %% [markdown]
# **Findings.** Readings are extremely right-skewed (median 4.6 kWh/day, 99.99th percentile about 2,026).
# Some extremes are clearly recording errors: isolated single-day spikes of 640,000-800,003 kWh for
# customers whose median is 0-4 kWh (up to 225,000× their median). Others are genuine large consumers
# (one customer has a median of 14,880 kWh/day). Spikes affect a few dozen customers and are **not
# removed**. log1p is used for scale everywhere downstream, and per-customer spike capping vs no capping
# is compared by cross-validation in the modelling stages instead of being decided here.

# %% [markdown]
# ## 7. Imputation benchmark (mask transplant)
# To compare imputation methods on the gap structure that actually occurs, real interior
# missingness masks from training customers with 2-50% interior gaps (donors) are
# transplanted onto training customers that are almost complete (<2% missing, targets).
# Hidden readings are then imputed by each method and compared with the true values.
# Every method uses only the customer's own readings, so nothing is learned across customers.

# %%
rng = np.random.default_rng(42)
targets = np.where(miss.mean(1) < 0.02)[0]
donors = np.where((interior.mean(1) > 0.02) & (interior.mean(1) < 0.5))[0]
hide = interior[rng.choice(donors, len(targets))] & ~miss[targets]
Xt = X[targets]
Xm = Xt.copy(); Xm[hide] = np.nan
truth = Xt[hide]
# gap length of every hidden reading
r, s, L = P.runs(np.isnan(Xm))
rows_ = np.repeat(r, L); cols_ = np.repeat(s, L) + (np.arange(L.sum()) - np.repeat(np.cumsum(L) - L, L))
gap_len = np.zeros(Xm.shape, dtype=np.int32); gap_len[rows_, cols_] = np.repeat(L, L)
glen = gap_len[hide]
print(f"targets: {len(targets)} customers, hidden readings: {hide.sum():,} ({hide.mean():.1%} of their days)")
res = []
for name, f in P.IMPUTERS.items():
    est = f(Xm)[hide]
    err_log = np.abs(np.log1p(est) - np.log1p(truth))
    err = np.abs(est - truth)
    row = {"method": name, "MAE_kWh": err.mean(), "MAE_log1p": err_log.mean()}
    for lo, hi, lab in [(1, 1, "1d"), (2, 7, "2-7d"), (8, 30, "8-30d"), (31, 10_000, ">30d")]:
        m = (glen >= lo) & (glen <= hi)
        row[f"log_{lab}"] = err_log[m].mean()
    res.append(row)
imp = pd.DataFrame(res).set_index("method").sort_values("MAE_log1p")
print(imp.round(3))
print("share of hidden readings by gap length:", pd.Series(pd.cut(glen, [0, 1, 7, 30, 10_000])).value_counts(normalize=True).sort_index().round(3).to_dict())

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
order = imp.index[::-1]
ax.barh(order, imp.loc[order, "MAE_log1p"], color=V.NEUTRAL, height=0.6)
best = imp.index[0]
ax.barh([best], [imp.loc[best, "MAE_log1p"]], color=V.NORMAL, height=0.6)
for i, m in enumerate(order):
    ax.text(imp.loc[m, "MAE_log1p"] + 0.01, i, f"{imp.loc[m, 'MAE_log1p']:.3f}", va="center", fontsize=9, color=V.TEXT2)
ax.set(xlabel="mean absolute error on log1p(kWh), hidden readings", title="Imputation error on transplanted real gaps")
ax.grid(axis="y", visible=False)
V.savefig(fig, "01_imputation_benchmark"); plt.show()

# %% [markdown]
# **Findings.** Linear interpolation and the 31-day local median clearly beat zero-filling and the
# Zheng et al. (2018) neighbour rule, which zero-fills any gap longer than one day (log-MAE about 1.6
# vs about 0.32). Linear interpolation is best for short gaps (1-7 days, the large majority of gap
# *events*); the local median is slightly better on very long gaps, which contain most hidden
# *readings*. The two are close overall (0.315 vs 0.322).
#
# Caveat: targets are near-complete customers, who may behave differently from customers with many
# gaps, so this benchmark ranks methods for reconstruction only. Whether reconstruction quality
# matters for *classification* is tested again with the sequence models (stage 5).
#
# ## Stage-1 decisions (details in DECISIONS.md)
# * **D1** Chronological re-ordering + insertion of the absent 2016-09-18 as missing.
# * **D2** No customer is removed (no true duplicates; trivial/all-missing customers are informative).
# * **D3** Locked stratified 15% test split by sorted ID (seed 42) + 5 stratified CV folds.
# * **D4** Missing values stay NaN. Feature-based models compute statistics on observed readings and
#   use native NaN handling; sequence models use linear interpolation for interior gaps plus a
#   missingness mask channel (local median kept as the alternative to compare).
# * **D5** Extreme values are kept; capping vs not capping is an experiment, not an assumption.

