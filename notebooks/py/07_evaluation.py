# %% [markdown]
# # 07 · Locked test set: final evaluation, error analysis, interpretability
#
# The final pipeline (DECISIONS D21-D22) was frozen in commit `5be5350`; the evaluation script was
# committed before its first and only run (`bf0dda6`, `experiments/evaluate_test.py`). That script
# scored the 6,356 held-out customers once and stored the scores in `experiments/results/test/`; it
# refuses to run again. This notebook reads the stored scores. Raw test readings are loaded only to
# describe customers and to compute explanations, and nothing here feeds back into model choices.

# %%
import sys, pathlib, json, warnings
ROOT = pathlib.Path.cwd().parent
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from src import data as D, evaluate as E, features as Fe, viz as V
from src.pipeline import TheftRiskPipeline, FINAL_DIR
warnings.filterwarnings("ignore")
pd.set_option("display.width", 190, "display.max_columns", 30, "display.max_colwidth", 60)
TEST = ROOT / "experiments/results/test"
pred = pd.read_parquet(TEST / "predictions.parquet")
info = json.loads((TEST / "run_info.json").read_text())
y = pred.y.to_numpy()
final = TheftRiskPipeline.load(FINAL_DIR)
thr, thr_hi = final.threshold, final.meta["high_threshold"]
print(info)
print(f"test customers {len(y)}, thieves {y.sum()} ({y.mean():.2%}); threshold {thr:.3f}, high tier {thr_hi:.3f}")

# %% [markdown]
# ## 1. Headline: every model family on the test set, with bootstrap intervals
# 95% intervals from 2,000 stratified bootstrap resamples of test customers; CV figures are the
# 5-fold means on the training customers (notebooks 05-06).

# %%
rng = np.random.default_rng(2026)
pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
boots = [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(2000)]
def ap_ci(s):
    v = np.array([average_precision_score(y[b], s[b]) for b in boots])
    return np.percentile(v, [2.5, 97.5]), v

cv = E.load_results().set_index("experiment")
cv_name = {"final": "S_blend_M_lightgbm__DL_ENS_cnn_tuned_3seeds_w0.75", "cnn_tuned_3seeds": "DL_ENS_cnn_tuned_3seeds",
           "rule_level": "B1_rule_level", "lr_sequence": "B3_lr_raw_sequence_C0.01", "lr_features": "M_lr_C0.1",
           "random_forest": "M_random_forest", "xgboost": "M_xgboost", "lightgbm": "M_lightgbm",
           "lightgbm_no_missing": "F_drop_missing", "autoencoder": "DL_E1_ae_weekly", "lstm": "DL_R3_lstm_h128_l2_long",
           "gru": "DL_R2_gru_h64_long", "hybrid": "DL_D1_hybrid_both", "cnn_untuned": "DL_B3_cnn_kernel3",
           "cnn_tuned": "DL_T06_DL_B3_cnn_kernel3"}
met = pd.read_csv(TEST / "metrics.csv").set_index("model")
rows, dist = [], {}
for k, n in cv_name.items():
    ci, dist[k] = ap_ci(pred[k].to_numpy())
    rows.append({"model": met.loc[k, "label"], "key": k, "test AP": met.loc[k, "AP"], "95% CI": f"{ci[0]:.3f}-{ci[1]:.3f}",
                 "CV AP": cv.loc[n, "AP_mean"], "test - CV": met.loc[k, "AP"] - cv.loc[n, "AP_mean"],
                 "AUC": met.loc[k, "AUC"], "P@100": met.loc[k, "P@100"], "P@500": met.loc[k, "P@500"],
                 "R@500": met.loc[k, "R@500"]})
head = pd.DataFrame(rows).sort_values("test AP", ascending=False)
print(head.drop(columns="key").round(3).to_string(index=False))
head.drop(columns="key").round(4).to_csv(TEST / "headline_with_ci.csv", index=False)
for a, b in [("final", "lightgbm"), ("final", "cnn_tuned_3seeds"), ("cnn_tuned_3seeds", "lightgbm")]:
    d = dist[a] - dist[b]
    print(f"paired bootstrap  {a} - {b}: {np.mean(d):+.3f}  95% CI {np.percentile(d, 2.5):+.3f} to "
          f"{np.percentile(d, 97.5):+.3f}  (share of resamples > 0: {np.mean(d > 0):.3f})")

# %%
fig, ax = plt.subplots(figsize=(9, 5))
h = head.iloc[::-1].reset_index(drop=True)
for i, r in h.iterrows():
    lo, hi = map(float, r["95% CI"].split("-"))
    col = V.THEFT if r.key == "final" else V.NORMAL
    ax.plot([lo, hi], [i, i], color=col, lw=2, alpha=.5)
    ax.scatter(r["test AP"], i, color=col, s=55, zorder=3)
    ax.scatter(r["CV AP"], i, facecolor="white", edgecolor=V.TEXT2, s=40, zorder=4, lw=1.2)
    ax.text(0.83, i, f"{r['test AP']:.3f}", va="center", ha="right", fontsize=8.5)
ax.scatter([], [], color=V.NORMAL, label="test AP with 95% bootstrap interval")
ax.scatter([], [], facecolor="white", edgecolor=V.TEXT2, label="5-fold CV AP (training customers)")
ax.axvline(y.mean(), color=V.TEXT2, ls=":", lw=1)
ax.set_yticks(range(len(h)), h.model); ax.set_xlim(0, 0.84)
ax.set(xlabel="average precision", title="Test results reproduce the cross-validated ranking")
ax.legend(loc="upper left", fontsize=8, framealpha=1); ax.grid(axis="y", visible=False)
V.savefig(fig, "07_test_models"); plt.show()

# %% [markdown]
# **Findings.** The test set reproduces cross-validation: for every model except the LSTM, the CV
# mean lies inside the 95% bootstrap interval of its test AP (final model 0.679 vs 0.673 in CV;
# intervals about ±0.035). The many choices made on the same five folds did not inflate the estimates
# measurably. The final blend is
# better than its strongest component, the 3-seed CNN, by +0.023 (paired 95% interval +0.012 to
# +0.036) and better than LightGBM by +0.143 (+0.114 to +0.172). The recurrent nets score higher on
# test than in CV (GRU +0.036, LSTM +0.044, the latter just outside its interval); both were unstable
# across CV folds (SD 0.02-0.05), so their CV means are the less reliable estimates, and their rank is
# unchanged.

# %% [markdown]
# ## 2. Precision-recall curves and the operating point

# %%
fig, ax = plt.subplots(figsize=(10, 4.8))
for k, col, lab in [("final", V.THEFT, "Final blend"), ("cnn_tuned_3seeds", V.NORMAL, "CNN (3 seeds)"),
                    ("lightgbm", V.SERIES[2], "LightGBM"), ("lr_sequence", V.NEUTRAL, "Linear baseline (raw sequence)")]:
    p, r, _ = precision_recall_curve(y, pred[k])
    ax.plot(r, p, color=col, lw=2 if k == "final" else 1.5, label=f"{lab} (AP {average_precision_score(y, pred[k]):.3f})")
for t, mk, lab in [(thr, "o", f"inspect: score ≥ {thr:.3f}"), (thr_hi, "s", f"high priority: score ≥ {thr_hi:.3f}")]:
    f = pred.final >= t
    ax.scatter(y[f].sum() / y.sum(), y[f].mean(), marker=mk, s=70, color=V.TEXT, zorder=5, label=lab)
ax.axhline(y.mean(), color=V.TEXT2, ls=":", lw=1); ax.text(0.99, y.mean() + 0.015, "random", ha="right", fontsize=8, color=V.TEXT2)
ax.set(xlabel="recall (share of thieves found)", ylabel="precision (share of inspections that find theft)",
       xlim=(0, 1), ylim=(0, 1.02), title="Precision stays above 90% for the first fifth of thieves")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
V.savefig(fig, "07_pr_curves"); plt.show()

# %% [markdown]
# **Findings.** The final model keeps precision above 0.9 up to about a fifth of all thieves and
# dominates both components at almost every recall level.

# %% [markdown]
# ## 3. The decision rule on the test set

# %%
def at(t, s=pred.final):
    f = s >= t
    tp, fp = int((f & (y == 1)).sum()), int((f & (y == 0)).sum())
    fn, tn = int((~f & (y == 1)).sum()), int((~f & (y == 0)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / y.sum()
    return {"threshold": round(t, 4), "flagged": tp + fp, "flagged share": round((tp + fp) / len(y), 4), "TP": tp, "FP": fp,
            "FN": fn, "TN": tn, "precision": round(prec, 3), "recall": round(rec, 3),
            "F1": round(2 * prec * rec / max(prec + rec, 1e-9), 3)}
op = pd.DataFrame([{"rule": "inspect (D22, fixed before test)", **at(thr)},
                   {"rule": "high priority (D22, fixed before test)", **at(thr_hi)}])
print(op.to_string(index=False))
print(f"\ntarget share from OOF: {final.meta['budget_share']:.3f}; OOF precision {final.meta['oof_precision']:.3f}, "
      f"recall {final.meta['oof_recall']:.3f}")
cm = op.iloc[0]
print(f"\nconfusion matrix at score ≥ {thr:.3f}:\n"
      f"                  predicted theft   predicted normal\n"
      f"  actual theft    {cm.TP:>14d}   {cm.FN:>16d}\n  actual normal   {cm.FP:>14d}   {cm.TN:>16d}")
# for information only (not used): the F1-optimal threshold computed on the test set itself
p_, r_, t_ = precision_recall_curve(y, pred.final)
f1_ = 2 * p_ * r_ / np.clip(p_ + r_, 1e-9, None)
print(f"\n(information only) F1-optimal threshold on test would be {t_[np.argmax(f1_[:-1])]:.3f} with F1 {f1_[:-1].max():.3f}"
      f" - the pre-set threshold gives F1 {cm.F1:.3f}")

# %% [markdown]
# **Findings.** The pre-set threshold (0.209, chosen on out-of-fold predictions) flags 413 of 6,356
# customers (6.5%, against a 7.7% target): the model refitted on all training customers is slightly
# more conservative than the fold models. Precision is higher than expected (0.72 vs 0.66) and recall
# lower (0.55 vs 0.59); F1 (0.624) is essentially the best achievable on this test set (0.627 at
# threshold 0.126), so the threshold transferred well. The high-priority tier behaves exactly as
# planned: 123 customers flagged, 94.3% of them thieves (OOF: 94.3%). 244 of 542 thieves (45%) are
# missed at this budget.

# %% [markdown]
# ## 4. Business translation: what an inspection budget buys

# %%
order = np.argsort(-pred.final.to_numpy(), kind="stable")
rows = []
for b in [100, 250, 500, 750, 1000, 1500, 2000]:
    tp = int(y[order[:b]].sum())
    rows.append({"inspections": b, "share of customers": round(b / len(y), 3), "thieves found": tp,
                 "precision": round(tp / b, 3), "recall": round(tp / y.sum(), 3), "thieves missed": int(y.sum() - tp),
                 "random inspection finds": round(b * y.mean(), 1), "lift": round(tp / (b * y.mean()), 1),
                 "LightGBM finds": int(y[np.argsort(-pred.lightgbm.to_numpy(), kind="stable")[:b]].sum())})
biz = pd.DataFrame(rows)
print(biz.to_string(index=False))
biz.to_csv(TEST / "business_table.csv", index=False)

fig, ax = plt.subplots(figsize=(7.5, 4))
k = np.arange(1, len(y) + 1)
for s, col, lab in [(pred.final, V.THEFT, "Final blend"), (pred.lightgbm, V.SERIES[2], "LightGBM")]:
    o = np.argsort(-s.to_numpy(), kind="stable")
    ax.plot(k, np.cumsum(y[o]), color=col, lw=2, label=lab)
ax.plot(k, k * y.mean(), color=V.NEUTRAL, ls="--", lw=1.5, label="random inspection")
ax.plot(k, np.minimum(k, y.sum()), color=V.TEXT2, ls=":", lw=1, label="perfect ranking")
ax.axvline(500, color=V.TEXT2, lw=1); ax.text(520, 40, "500 inspections", fontsize=8, color=V.TEXT2)
ax.set(xlim=(0, 2500), ylim=(0, y.sum() * 1.02), xlabel="customers inspected, highest score first",
       ylabel="thieves found", title=f"500 inspections find {biz.loc[biz.inspections == 500, 'thieves found'].item()} thieves "
       f"instead of {500 * y.mean():.0f}")
ax.legend(fontsize=8, loc="lower right")
V.savefig(fig, "07_gain_curve"); plt.show()

# %% [markdown]
# **Findings.** With 500 inspections (7.9% of customers) the model finds 321 thieves, 7.5 times as
# many as random inspection (43) and 50 more than LightGBM alone (271); 100 inspections find 95. The
# returns diminish: going from 500 to 1,000 inspections finds only 111 more thieves (precision of the
# extra 500: 22%).

# %% [markdown]
# ## 5. Are the scores probabilities? (calibration)

# %%
bins = [0, .02, .05, .1, .2, .3, .5, .7, .9, 1.0001]
cal = pd.DataFrame({"s": pred.final, "y": y}).assign(bin=lambda d: pd.cut(d.s, bins, right=False))
cal = cal.groupby("bin", observed=True).agg(n=("y", "size"), mean_score=("s", "mean"), theft_rate=("y", "mean")).reset_index()
print(cal.round(3).to_string(index=False))
print(f"Brier score {np.mean((pred.final - y) ** 2):.4f} (constant prevalence predictor: {y.mean() * (1 - y.mean()):.4f})")

# %% [markdown]
# **Findings.** The scores rank well but are **not calibrated probabilities**: in the middle range
# they understate the observed theft rate by about half (customers scored 0.2-0.3 were thieves 48% of
# the time, 0.3-0.5 → 66%). Averaging four models pulls probabilities towards the middle, and none of
# the components was calibrated. The app therefore calls it a *risk score* and bases decisions on the
# validated thresholds, not on the raw value. (A calibrator fitted on out-of-fold scores would be the
# fix if probabilities were needed.)

# %% [markdown]
# ## 6. Where does the model work well? Segments of the test population

# %%
data = D.load_data()
te = D.load_test(data, i_am_doing_final_evaluation=True)
assert (te.ids == pred.CONS_NO.to_numpy()).all()
F = Fe.build_features(te.X, te.dates)
miss = np.isnan(te.X).mean(1)
seg = pd.DataFrame({"y": y, "s": pred.final.to_numpy(), "flag": pred.final.to_numpy() >= thr,
                    "missing": pd.cut(miss, [-0.001, 0.0, 0.05, 0.25, 0.5, 1.0],
                                      labels=["none", "≤5%", "5-25%", "25-50%", ">50%"]),
                    "level": pd.qcut(F.lvl_mean.fillna(0).rank(method="first"), 4,
                                     labels=["lowest 25% use", "2nd quartile", "3rd quartile", "highest 25% use"]),
                    "trivial": np.where(np.nan_to_num(te.X).max(1) == 0, "all readings 0 or missing", "has consumption")})
def seg_table(col):
    rows = []
    for g, d in seg.groupby(col, observed=True):
        rows.append({col: g, "customers": len(d), "theft rate": round(d.y.mean(), 3),
                     "AP": round(average_precision_score(d.y, d.s), 3) if 0 < d.y.sum() < len(d) else np.nan,
                     "flagged": int(d.flag.sum()), "precision": round(d.y[d.flag].mean(), 3) if d.flag.any() else np.nan,
                     "recall": round(d.flag[d.y == 1].mean(), 3) if d.y.sum() else np.nan})
    return pd.DataFrame(rows)
for c in ["missing", "level", "trivial"]:
    print(seg_table(c).to_string(index=False), "\n")

# %% [markdown]
# **Findings.** Performance rises with consumption level (AP 0.32 in the lowest-use quarter, where
# only 2.5% are thieves, to 0.79 in the highest-use quarter, 15.2% thieves), a direct consequence of
# thieves using more electricity (D7). Customers with no usable readings (all zero or missing; 5% of
# customers) are almost never flagged. By missingness, the best ranking is for moderately incomplete
# histories (5-50% missing, AP 0.77-0.83), where gap structure is most informative; nearly complete
# (≤5%) and mostly missing (>50%) histories are harder (AP ≈ 0.6). Precision at the threshold is
# stable across all missingness segments (0.70-0.75), so the flags are equally trustworthy in each.

# %% [markdown]
# ## 7. How much does the model rely on missing readings?
# The behaviour-only LightGBM (no missingness features, D12) was refitted and scored like every
# other candidate. For the final model, customers with almost complete histories are the cleanest
# test of what it learns from consumption alone.

# %%
low = miss <= 0.05
rows = []
for k in ["final", "cnn_tuned_3seeds", "lightgbm", "lightgbm_no_missing"]:
    rows.append({"model": met.loc[k, "label"], "AP all customers": round(average_precision_score(y, pred[k]), 3),
                 f"AP ≤5% missing (n={low.sum()}, theft {y[low].mean():.1%})": round(average_precision_score(y[low], pred[k][low]), 3),
                 f"AP >5% missing (n={(~low).sum()}, theft {y[~low].mean():.1%})": round(average_precision_score(y[~low], pred[k][~low]), 3)})
print(pd.DataFrame(rows).to_string(index=False))

# %% [markdown]
# **Findings.** Removing the missingness features costs LightGBM 0.069 AP on the test set (0.536 →
# 0.467; −0.078 in CV), so gaps in the record carry real weight. But the final model still ranks
# customers with almost complete histories (≤5% missing) well: AP 0.617 at a 5.7% theft rate, 11x
# random and far above the full LightGBM on the same customers (0.403). The sequence networks extract
# far more from consumption patterns alone than the hand-made features do. Whether missingness
# reflects tampering or the way records were kept around inspections cannot be decided from this
# data (D12); either way, a model deployed on a utility with different meter-data practices would
# need re-validation.

# %% [markdown]
# ## 8. Error analysis
# Groups at the inspection threshold: true positives (TP), false positives (FP: normal customers the
# model would send inspectors to), false negatives (FN: missed thieves), true negatives (TN).

# %%
grp = np.select([seg.flag & (seg.y == 1), seg.flag & (seg.y == 0), ~seg.flag & (seg.y == 1)], ["TP", "FP", "FN"], "TN")
show = {"lvl_mean": "mean kWh/day", "lvl_mean_2016": "mean kWh/day in 2016", "chg_2016_vs_pre": "log change 2016 vs before",
        "chg_break_shift": "largest level shift (log)", "miss_share": "share missing", "miss_longest_gap": "longest gap (days)",
        "miss_share_pre2016": "share missing before 2016", "zero_share_obs": "share of zero readings",
        "dep_acf1": "day-to-day autocorrelation"}
prof = F[list(show)].assign(group=grp).groupby("group").median().T.rename(index=show)[["TP", "FP", "FN", "TN"]]
prof.loc["customers"] = pd.Series(grp).value_counts()[["TP", "FP", "FN", "TN"]].to_numpy()
print(prof.round(3).to_string())

# %%
s_ = pred.final.to_numpy()
tp_top = np.argsort(-np.where(grp == "TP", s_, -1))[:3]
fp_top = np.argsort(-np.where(grp == "FP", s_, -1))[:3]
fn_low = np.argsort(np.where(grp == "FN", s_, 9))[:3]
fig, axes = plt.subplots(3, 3, figsize=(13, 7), sharex=True)
for row, (idxs, lab, col) in enumerate([(tp_top, "flagged thieves (TP)", V.THEFT),
                                        (fp_top, "flagged normal customers (FP)", V.NORMAL),
                                        (fn_low, "missed thieves (FN)", V.THEFT)]):
    for j, i in enumerate(idxs):
        a = axes[row, j]
        a.plot(te.dates, te.X[i], color=col, lw=.6, alpha=.7)
        a.plot(te.dates, pd.Series(te.X[i]).rolling(30, min_periods=10).mean(), color=V.TEXT, lw=1.3)
        m = np.isnan(te.X[i])
        if m.any():
            a.fill_between(te.dates, 0, np.nanmax(np.r_[te.X[i][~m], 1]), where=m, color=V.NEUTRAL, alpha=.2, step="mid")
        a.set_title(f"score {s_[i]:.2f}", fontsize=9, loc="right")
        a.xaxis.set_major_locator(mdates.YearLocator()); a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[row, 0].set_ylabel(f"{lab}\nkWh/day")
fig.suptitle("Top-scored thieves and normal customers share one pattern: a long gap, then higher use",
             y=1.0, fontsize=11)
V.savefig(fig, "07_error_examples"); plt.show()

# %% [markdown]
# **Findings.** Flagged thieves (TP) and flagged normal customers (FP) look alike: both use more
# electricity than average (median 11.5 and 9.7 kWh/day vs 5.2 for TN), rose sharply in 2016
# (log change +0.48 / +0.22), and have long gaps (median longest gap 16 / 8 days). Many of the
# highest-scored customers in both groups share one shape: a long gap in 2014-2015 followed by
# clearly higher consumption. This is the pattern the EDA flagged as a possible *consequence* of an
# inspection (meter replaced, consumption no longer under-recorded); for normal-labelled customers it
# may also mean undetected theft or a meter replaced for other reasons. False positives are therefore
# plausibly worth inspecting, but they also show that part of what the model learned may be
# "post-inspection" behaviour, which would not exist before an inspection in live use (label-timing
# caveat, README).
#
# Missed thieves (FN) look like ordinary customers: lower and steadier consumption (6.4 kWh/day),
# little change over time (+0.13), short gaps (median 2 days). From these readings alone they are
# indistinguishable from normal customers, which is the practical ceiling of this data set.

# %% [markdown]
# ## 9. Interpretability
# **These explanations describe the model, not the customers.** They show which inputs moved a score,
# not why anyone behaved a certain way, and correlated inputs can share or swap credit.
#
# ### 9a. LightGBM component: TreeSHAP (exact, via LightGBM's `pred_contrib`)

# %%
lg = final.components[0]
C = lg.contributions(te.X, te.dates, F)
base = C.pop("_base")
imp = C.abs().mean().sort_values(ascending=False)
grp_of = {c: Fe.group_of(c) for c in C.columns}
by_group = imp.groupby(grp_of).sum().sort_values(ascending=False)
print("share of mean |SHAP| by feature group:\n", (by_group / by_group.sum()).round(3).to_string())
top = imp.head(15)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
axes[0].barh(range(len(top))[::-1], top.values, color=V.NORMAL, height=.6)
axes[0].set_yticks(range(len(top))[::-1], top.index)
axes[0].set(xlabel="mean |SHAP| (log-odds)", title="Most influential features (test customers)")
for c, col in zip(["miss_n_gaps", "miss_longest_gap", "lvl_max", "chg_break_shift"], V.SERIES):
    q = pd.qcut(F[c].rank(method="first"), 10, labels=False)
    t = pd.DataFrame({"v": F[c], "shap": C[c], "q": q}).groupby("q").agg(v=("v", "median"), shap=("shap", "mean"))
    axes[1].plot(t.index + 1, t.shap, marker="o", color=col, lw=1.8, label=c)
axes[1].axhline(0, color=V.TEXT2, lw=.8)
axes[1].set(xlabel="feature decile (1 = lowest value)", ylabel="mean SHAP (log-odds)", xticks=range(1, 11),
            title="Direction is not monotonic for the missingness features")
axes[1].legend(fontsize=8)
V.savefig(fig, "07_shap_lightgbm"); plt.show()
for c in ["miss_n_gaps", "miss_longest_gap", "lvl_max", "chg_break_shift"]:
    q = pd.qcut(F[c].rank(method="first"), 10, labels=False)
    t = pd.DataFrame({"v": F[c], "shap": C[c], "q": q}).groupby("q").agg(v=("v", "median"), shap=("shap", "mean"))
    print(f"{c:18s}", " | ".join(f"{a:.3g}:{b:+.2f}" for a, b in t.itertuples(index=False)))

# %% [markdown]
# ### 9b. CNN components: when in the 34 months do the networks look?
# Integrated gradients (64 steps, baseline = all-zero input, i.e. a customer at the training-mean
# level with no missing readings), gradient saliency and occlusion (each 30-day window replaced by
# ordinary, fully observed consumption at the training-mean level, the same reference), averaged over
# the three CNNs and over test customers.

# %%
from src.deep_learning.evaluation import integrated_gradients, saliency, occlusion
cnns = final.components[1:]
sel_t = rng.choice(np.flatnonzero(y == 1), 300, replace=False)
sel_n = rng.choice(np.flatnonzero(y == 0), 300, replace=False)
def attr(idx):
    ig_v, ig_m, sal, occ = [], [], [], []
    for c in cnns:
        A, Fm = c.tensors(te.X[idx], te.dates)
        g = integrated_gradients(c.model, A, Fm)
        ig_v.append(g[:, 0]); ig_m.append(g[:, 1]); sal.append(saliency(c.model, A, Fm))
        centres, o = occlusion(c.model, A, Fm, window=30, stride=15); occ.append(o)
    return np.mean(ig_v, 0), np.mean(ig_m, 0), np.mean(sal, 0), centres, np.mean(occ, 0)
igv_t, igm_t, sal_t, cen, occ_t = attr(sel_t)
igv_n, igm_n, sal_n, _, occ_n = attr(sel_n)

def smooth(a, w=30):
    return pd.Series(a).rolling(w, center=True, min_periods=5).mean().to_numpy()
fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
for a, (t, n, lab) in zip(axes[:2], [(igv_t, igv_n, "consumption channel"), (igm_t, igm_n, "missing-reading channel")]):
    a.plot(te.dates, smooth(t.mean(0)), color=V.THEFT, lw=1.8, label="thieves (300)")
    a.plot(te.dates, smooth(n.mean(0)), color=V.NORMAL, lw=1.8, label="normal customers (300)")
    a.axhline(0, color=V.TEXT2, lw=.8); a.set_ylabel("IG attribution\n(30-day mean)"); a.set_title(f"Integrated gradients, {lab}", fontsize=10)
axes[0].legend(fontsize=8)
od = [te.dates[c] for c in cen]
axes[2].plot(od, occ_t.mean(0), color=V.THEFT, lw=1.8, label="thieves")
axes[2].plot(od, occ_n.mean(0), color=V.NORMAL, lw=1.8, label="normal customers")
axes[2].axhline(0, color=V.TEXT2, lw=.8)
axes[2].set(ylabel="score drop when 30 days\nare made ordinary")
axes[2].set_title("Occlusion", fontsize=10)
axes[2].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
for a in axes:
    a.axvline(pd.Timestamp("2016-01-01"), color=V.TEXT2, ls=":", lw=1)
fig.suptitle("CNN attributions over time (positive = pushes towards 'theft')", y=1.0, fontsize=11)
V.savefig(fig, "07_cnn_attributions"); plt.show()
tot_t = np.abs(igv_t).sum(1).mean(), np.abs(igm_t).sum(1).mean()
print(f"thieves: mean total |IG| consumption channel {tot_t[0]:.2f}, missing-reading channel {tot_t[1]:.2f}")
yrs = te.dates.year
print("share of |IG| (both channels) by year, thieves:",
      {int(yy): round(float((np.abs(igv_t) + np.abs(igm_t))[:, yrs == yy].sum() / (np.abs(igv_t) + np.abs(igm_t)).sum()), 3)
       for yy in [2014, 2015, 2016]}, "| days per year:", {int(yy): int((yrs == yy).sum()) for yy in [2014, 2015, 2016]})

# %% [markdown]
# ### 9c. One customer, both explanations

# %%
i = int(tp_top[1])
A, Fm = cnns[0].tensors(te.X[[i]], te.dates)
g = np.mean([integrated_gradients(c.model, *c.tensors(te.X[[i]], te.dates))[0] for c in cnns], 0)
fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(te.dates, te.X[i], color=V.NORMAL, lw=.8)
axes[0].plot(te.dates, pd.Series(te.X[i]).rolling(30, min_periods=10).mean(), color=V.TEXT, lw=1.6)
m = np.isnan(te.X[i])
axes[0].fill_between(te.dates, 0, np.nanmax(te.X[i]), where=m, color=V.NEUTRAL, alpha=.2, step="mid", label="no reading")
axes[0].set(ylabel="kWh/day", title=f"Test customer with score {pred.final[i]:.2f} (labelled theft)"); axes[0].legend(fontsize=8)
tot = g.sum(0)
axes[1].bar(te.dates, tot, width=1.0, color=np.where(tot > 0, V.THEFT, V.NORMAL))
axes[1].set(ylabel="IG (both channels)")
axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
V.savefig(fig, "07_single_customer"); plt.show()
ci = C.iloc[i]
print("TreeSHAP top factors (log-odds) for this customer:")
print(ci.reindex(ci.abs().sort_values(ascending=False).index).head(8).round(3).to_string())

# %% [markdown]
# **Findings (interpretability).** LightGBM's TreeSHAP attributions spread over monthly levels (26%
# of total |SHAP|), missingness (25%), change (15%) and variability (12%). The effects are often
# non-monotonic: one to four separate gaps raise the score and five or more scattered gaps lower it (they are
# typical of the pre-2016 recording regime); gaps of one week to a few months raise it, while very
# long leading gaps (late starters) are neutral; high peak readings and a large upward level shift
# raise it. The CNNs put about two thirds of their integrated-gradient mass on the consumption channel
# and one third on the missing-reading channel. Their attributions for thieves separate from those for
# normal customers mainly in 2016, especially the final months, i.e. high recent consumption relative
# to earlier years pushes towards "theft"; occlusion agrees (making a 2016 month ordinary lowers
# thieves' scores). In the example customer, both explanations point to the same thing: a gap of about
# two years followed by consumption several times higher than before.
#
# These are explanations of the model. They identify which inputs moved a score, are averaged over
# correlated inputs, and say nothing causal about customers.

# %% [markdown]
# ## 10. Summary and disclosure
# * **Test performance of the final model:** AP 0.679 (95% CI 0.646-0.716), AUC 0.920, P@100 0.95,
#   P@500 0.642 (321 thieves in 500 inspections vs 43 at random), R@500 0.592.
# * **Pre-set decision rule:** 413 customers flagged (6.5%), precision 0.72, recall 0.55, F1 0.62;
#   high-priority tier precision 0.94.
# * **Ranking of model families** is the same as in cross-validation: sequence CNN > hybrid >
#   gradient boosting on engineered features > recurrent nets ≈ random forest > linear models >
#   autoencoder ≈ simple rule.
# * **Main limitations:** scores are not calibrated probabilities; part of the signal is missingness
#   and possibly post-inspection behaviour; thieves with steady, ordinary-looking consumption are not
#   detectable from these readings.
# * **Disclosure:** no model, feature, threshold or preprocessing choice was changed after the test
#   set was scored. After the evaluation, only figures and explanations were revised: the occlusion
#   reference was changed from "missing" to "ordinary observed consumption" (a change in how an
#   explanation is computed, not in any prediction), and plots were redrawn for legibility.
