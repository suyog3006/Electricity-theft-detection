# %% [markdown]
# # 04 · Feature engineering and ablation
#
# 89 row-wise features in 8 groups (`src/features.py`), each motivated by an EDA finding (D7).
# Every feature uses only that customer's own readings, so it can be computed once without leakage;
# all *learned* steps stay inside the CV folds.
#
# **Probe model:** LightGBM with fixed, untuned defaults (`src/train.make_lgbm`), so differences
# reflect features, not tuning. All runs: `experiments/feature_ablation.py` → `experiments/results/`.

# %%
import sys, pathlib, json, warnings
ROOT = pathlib.Path.cwd().parent
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import data as D, features as Fe, train as T, evaluate as E, viz as V
warnings.filterwarnings("ignore")
pd.set_option("display.width", 160, "display.max_columns", 20)
R = E.load_results().set_index("experiment")
ORDER = ["level", "change", "dependence", "missing", "variability", "seasonal", "zeros", "monthly"]
tr, folds = D.load_train(); y = tr.y
F = Fe.cached_features(tr)
print({g: len(Fe.columns_for(F, [g])) for g in ORDER})

def paired(a, b):
    c = E.compare(a, b)
    return f"{c['mean_delta']:+.4f} ({c['wins_b']}/5 folds better)"

# %% [markdown]
# ## 1. Incremental addition (EDA order: strongest univariate family first)

# %%
inc = [f"F_inc{i}_{g}" for i, g in enumerate(ORDER, 1)]
rows = []
for i, n in enumerate(inc):
    rows.append({"step": f"+ {ORDER[i]}", "n_features": int(R.loc[n, "n_features"]),
                 "AP": f"{R.loc[n, 'AP_mean']:.4f} ± {R.loc[n, 'AP_std']:.4f}",
                 "P@100": round(R.loc[n, "P@100_mean"], 3), "P@500": round(R.loc[n, "P@500_mean"], 3),
                 "train_AP": round(R.loc[n, "train_AP_mean"], 3),
                 "Δ vs previous step": paired(inc[i - 1], n) if i else "-"})
print(pd.DataFrame(rows).to_string(index=False))
print("\nreference B3 (LR on raw daily sequence):", round(R.loc["B3_lr_raw_sequence_C0.01", "AP_mean"], 4))

# %%
fig, ax = plt.subplots(figsize=(8.5, 3.8))
m = [R.loc[n, "AP_mean"] for n in inc]; s = [R.loc[n, "AP_std"] for n in inc]
ax.errorbar(range(len(inc)), m, yerr=s, color=V.NORMAL, marker="o", capsize=3, lw=2)
ax.axhline(R.loc["B3_lr_raw_sequence_C0.01", "AP_mean"], color=V.TEXT2, ls="--", lw=1)
ax.text(len(inc) - 1, R.loc["B3_lr_raw_sequence_C0.01", "AP_mean"] + 0.004, "baseline B3", ha="right", color=V.TEXT2, fontsize=8)
ax.set_xticks(range(len(inc)), [f"+{g}" for g in ORDER], rotation=20)
ax.set(ylabel="CV average precision (mean ± sd)", title="Adding feature groups one at a time (LightGBM)")
V.savefig(fig, "04_incremental_groups"); plt.show()


# %% [markdown]
# **Findings.** The first four groups give large, consistent gains (5/5 folds each):
# level 0.305 → +change 0.366 → +dependence 0.402 → **+missing 0.527**. Later groups add little
# (seasonal −0.004, the others +0.005 to +0.008 each, mostly 4/5 folds), close to the fold noise
# (sd ≈ 0.015-0.02). The complete set reaches **AP 0.541 ± 0.019** (P@100 0.90, P@500 0.57),
# nearly double the best baseline (B3, 0.293). Training AP of 0.95 shows the untuned model overfits
# strongly, which tuning addresses in stage 6.
#
# Hypotheses: **H4 supported**: change features add +0.061 on top of level. **H1 strongly supported**:
# missingness adds +0.125. **H2** (zeros only via interactions): small late gain (+0.008, 4/5 folds),
# consistent with the prediction.

# %% [markdown]
# ## 2. Each group alone, and leave-one-group-out from the full set

# %%
full = inc[-1]
rows = []
for g in ORDER:
    rows.append({"group": g, "n": len(Fe.columns_for(F, [g])),
                 "alone AP": round(R.loc[f"F_only_{g}", "AP_mean"], 4),
                 "drop from full: AP": round(R.loc[f"F_drop_{g}", "AP_mean"], 4),
                 "Δ when dropped": paired(full, f"F_drop_{g}")})
logo = pd.DataFrame(rows)
print(f"full set AP {R.loc[full, 'AP_mean']:.4f}")
print(logo.to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
d = [E.compare(full, f"F_drop_{g}")["mean_delta"] for g in ORDER]
order = np.argsort(d)
ax.barh([ORDER[i] for i in order][::-1], [d[i] for i in order][::-1],
        color=[V.THEFT if d[i] < 0 else V.NEUTRAL for i in order][::-1], height=0.6)
ax.axvline(0, color=V.TEXT2, lw=1)
ax.set(xlabel="change in CV AP when the group is removed from the full set",
       title="Which groups carry information the others do not?")
ax.grid(axis="y", visible=False)
V.savefig(fig, "04_leave_one_group_out"); plt.show()


# %% [markdown]
# **Findings.** Removing any group lowers mean AP, so no group meets the removal rule (§5).
# Missingness is the only group whose loss is large (−0.078, 0/5 folds better). The others cost
# 0.0025-0.007 each because their information overlaps: monthly means already contain level and
# change. Alone, missingness (0.404) and the monthly sequence (0.405) are the strongest groups, ahead
# of level (0.305). So **H3 holds only for single statistics**: as a group, level is largely redundant
# given the rest.

# %% [markdown]
# ## 3. Spike capping (D5), redundancy and a linear model on engineered features

# %%
for n in ["F_all_cap-zheng2sigma", "F_all_cap-robust", "F_all_pruned95"]:
    print(f"{n:24s} AP {R.loc[n, 'AP_mean']:.4f}   vs full: {paired(full, n)}")
print("pruned features:", pd.read_csv(ROOT / "experiments/results/pruned_features.csv").dropped.tolist())
for n in ["F_lr_engineered", "F_lr_all"]:
    print(f"{n:24s} AP {R.loc[n, 'AP_mean']:.4f}   vs B3 raw-sequence LR: {paired('B3_lr_raw_sequence_C0.01', n)}")


# %% [markdown]
# **Findings.**
# * **Spike capping (D5 resolved): no capping.** Zheng et al.'s mean+2σ cap rewrites 3.9% of readings
#   across 94% of customers and lowers AP by 0.0085 (0/5 folds). The robust cap (10× the customer's
#   95th percentile, 0.012% of readings) is neutral (−0.002, 2/5). Log scale and tree splits already
#   make rare spikes harmless, and aggressive capping destroys information.
# * **Redundancy:** dropping the 10 features with |Spearman ρ| > 0.95 to another feature *lowers* AP
#   by 0.016 (0/5). Near-duplicate statistics differ exactly where it matters (e.g. 2016 vs pre-2016
#   means encode change), so they are kept.
# * **Linear model on engineered features:** AP 0.342-0.345, better than the same model on the raw
#   sequence (+0.05, 5/5) but far below LightGBM. Non-linearity and interactions matter.

# %% [markdown]
# ## 4. Robustness: features from 2016 only
# 2016 has near-complete coverage (D4). A model that only sees Jan-Oct 2016 cannot exploit the
# 2014-2015 collection gaps, nor long-range change across years.

# %%
print(f"F_2016only_all AP {R.loc['F_2016only_all', 'AP_mean']:.4f}  vs full: {paired(full, 'F_2016only_all')}")


# %% [markdown]
# **Findings.** With 2016 data only, AP falls to 0.349 (−0.19, 0/5). Most of the signal needs the
# multi-year history: long-range change across years and the 2014-2015 gap structure. The model is
# therefore not suited to customers with only a short history, which matters for deployment.

# %% [markdown]
# ## 5. Selecting the feature set
# Rule, fixed before looking at the selected set's score: start from all groups; a group is
# removed only if dropping it does not lower AP on average **and** improves at least 3/5 folds.
# The reduced set is then cross-validated, and kept only if it is not worse than the full set
# (paired mean delta ≥ -0.002); otherwise the full set is kept.

# %%
drop_groups = [g for g in ORDER if E.compare(full, f"F_drop_{g}")["mean_delta"] >= 0
               and E.compare(full, f"F_drop_{g}")["wins_b"] >= 3]
keep_groups = [g for g in ORDER if g not in drop_groups]
print("groups proposed for removal:", drop_groups)
if drop_groups:
    name = "F_selected_" + "-".join(keep_groups)
    if not (E.FOLD_DIR / f"{name}.json").exists():
        T.cv_run(name, T.make_lgbm, F[Fe.columns_for(F, keep_groups)], y, folds, verbose=False,
                 meta={"stage": 4, "model": "lgbm", "features": "+".join(keep_groups)})
    delta = E.compare(full, name)
    print(f"{name}: {paired(full, name)}")
    chosen = keep_groups if delta["mean_delta"] >= -0.002 else ORDER
else:
    chosen = ORDER
cols = Fe.columns_for(F, chosen)
(ROOT / "experiments/results/selected_features.json").write_text(json.dumps({"groups": chosen, "columns": cols}, indent=1))
print(f"selected groups: {chosen} ({len(cols)} features)")

# %% [markdown]
# ## 6. What the model uses: LightGBM gain importance (averaged over the 5 training folds)

# %%
imp = []
for k, (tr_i, va_i) in enumerate(D.iter_folds(folds)):
    mdl = T.make_lgbm().fit(F.iloc[tr_i][cols], y[tr_i])
    imp.append(pd.Series(mdl.booster_.feature_importance("gain"), index=cols))
imp = pd.concat(imp, axis=1).mean(1)
imp = imp / imp.sum()
grp = imp.groupby([Fe.group_of(c) for c in imp.index]).sum().sort_values(ascending=False)
print("share of total gain by group:", grp.round(3).to_dict())
top = imp.sort_values(ascending=False).head(20)
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(top.index[::-1], top.values[::-1], color=[V.SERIES[ORDER.index(Fe.group_of(c)) % 8] for c in top.index[::-1]], height=0.65)
ax.set(xlabel="share of total split gain", title="Top 20 features (colour = feature group)")
handles = [plt.Rectangle((0, 0), 1, 1, color=V.SERIES[ORDER.index(g) % 8]) for g in ORDER if g in set(Fe.group_of(c) for c in top.index)]
ax.legend(handles, [g for g in ORDER if g in set(Fe.group_of(c) for c in top.index)], loc="lower right")
ax.grid(axis="y", visible=False)
V.savefig(fig, "04_feature_importance"); plt.show()


# %% [markdown]
# **Findings.** All 89 features are kept (no group met the removal rule). By split gain, the model
# relies on the coarse monthly sequence (30%), long-range change (17%), missingness (16%),
# variability (13%) and dependence (10%), with level only 6% because its information is also
# contained in the monthly means.

# %% [markdown]
# ## 7. Anatomy of the missingness signal
# Missingness alone reaches AP 0.40 with LightGBM, far above any single missing statistic used as
# a raw score (≤ 0.12 in notebook 01). Single-feature LightGBM models (which can use non-monotone
# relationships) show which missingness statistics carry it.

# %%
miss_cols = Fe.columns_for(F, ["missing"])
single = {}
for c in miss_cols:
    aps = []
    for tr_i, va_i in D.iter_folds(folds):
        mdl = T.make_lgbm(n_estimators=200).fit(F.iloc[tr_i][[c]], y[tr_i])
        aps.append(E.metric_dict(y[va_i], T.score(mdl, F.iloc[va_i][[c]]))["AP"])
    single[c] = np.mean(aps)
print(pd.Series(single).sort_values(ascending=False).round(4).to_string())
tmp = pd.DataFrame({"y": y, "pre": F["miss_share_pre2016"].to_numpy(), "s16": F["miss_share_2016"].to_numpy()})
tmp["pre_band"] = pd.cut(tmp.pre, [-0.01, 0, 0.1, 0.5, 0.9, 0.999, 1.0])
print("\ntheft rate by share of 2014-2015 days missing:")
print(tmp.groupby("pre_band", observed=True).y.agg(["size", "mean"]).round(3).to_string())
tmp["s16_band"] = pd.cut(tmp.s16, [-0.01, 0.0035, 0.01, 0.05, 1.0])
print("\ntheft rate by share of 2016 days missing (0.0035 ≈ the one system-wide missing day):")
print(tmp.groupby("s16_band", observed=True).y.agg(["size", "mean"]).round(3).to_string())

# %% [markdown]
# **Findings.** The missingness signal is mainly the **length of interior gaps** (single-feature AP
# 0.257, 3× prevalence) and how much of **2014-2015** is missing. The theft rate rises from 6.6% for
# customers missing at most 10% of 2014-2015 days to 14.4% for those missing 50-90%, and from 7.2%
# to 13.4% for customers with more than 5% of 2016 days missing.
#
# Two explanations fit, and the data cannot separate them:
# 1. **Behaviour**: tampered or bypassed meters stop reporting, so long gaps are part of the theft
#    itself. A utility would see the same signal in deployment.
# 2. **Data artefact**: records were removed or invalidated around inspections, so gaps partly
#    encode the label-generating process. That would not transfer to new customers.
#
# **Decision (D12):** missingness features stay in the main model because they are available at
# prediction time and explanation 1 is plausible. A **behaviour-only variant without the missing
# group** (CV AP 0.463) is carried to the final evaluation as a sensitivity analysis, and the
# dependence is documented as a key limitation. Sequence models see missingness through the mask
# channel; the no-mask ablation (DL_A2) measures how much they rely on it.


# %% [markdown]
# ## 8. Automatic features: tsfresh (D13)
# Engineered-feature gains plateaued, so tsfresh (`EfficientFCParameters`, 777 features on weekly
# log means, `experiments/tsfresh_features.py`) was compared on the same folds.

# %%
for n in ["F_tsfresh_only", "F_engineered_plus_tsfresh"]:
    print(f"{n:28s} AP {R.loc[n, 'AP_mean']:.4f} ± {R.loc[n, 'AP_std']:.4f}  features {int(R.loc[n, 'n_features'])}"
          f"  vs engineered: {paired(full, n)}")

# %% [markdown]
# **Findings.** tsfresh alone reaches AP 0.426, far below the engineered set (−0.115, 0/5 folds), and
# adding its 658 usable features to the engineered set does not help (−0.005, 1/5 folds). Its
# generic statistics on interpolated weekly series do not see the gap structure that the engineered
# missingness features encode. **tsfresh is not used.** Whether *learned* representations add to the
# engineered features is tested by the hybrid network in notebook 06.
