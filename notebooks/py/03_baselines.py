# %% [markdown]
# # 03 · Evaluation setup and baselines
#
# **Validation.** 5 stratified folds over the 36,016 training customers (fixed in
# `data/splits/split.csv`). Each validation fold has ≈7,203 customers and ≈615 thieves, close to the
# locked test set (6,356 / 542), so per-fold numbers are on the same scale as the final ones.
# Every model in the project is scored on these identical folds, which allows paired comparisons.
#
# **Metrics.** Accuracy is meaningless at 8.5% prevalence: predicting "normal" for everyone is 91.5%
# accurate. The metrics are:
# * **AP (average precision / PR-AUC)**, the primary metric: threshold-free and focused on the
#   positive class.
# * **P@K / R@K**: precision and recall when the top-K ranked customers are inspected
#   (K = 100 and 500), the operational view of an inspection budget.
# * **F1@500**: F1 when the top 500 are flagged.
# * **ROC-AUC and MAP@100**: reported for comparability with Zheng et al. (2018); not used for decisions.
# * **train_AP**: the same AP on the training folds, to expose overfitting.

# %%
import sys, pathlib, warnings
ROOT = pathlib.Path.cwd().parent
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import data as D, features as Fe, train as T, evaluate as E, viz as V
warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 160, "display.max_columns", 20)

tr, folds = D.load_train()
y = tr.y
F = Fe.cached_features(tr)
print("training customers:", len(y), "| features available:", F.shape[1])
print("prevalence:", round(y.mean(), 4))

# %% [markdown]
# ## Baselines
# * **B0 majority class**: a constant score. AP equals prevalence and P@K equals the theft rate.
# * **B1 level rule**: rank customers by mean daily consumption, the strongest EDA finding (D7). No fitting.
# * **B2 level + trend-break rule**: average percentile rank of mean consumption and upward level
#   shift, the top two EDA findings combined by hand. No fitting.
# * **B3 logistic regression on the raw daily sequence**: log1p readings (1,035 inputs), per-day
#   median imputation and standardisation fitted inside each training fold.
# * **B4 logistic regression on level features**: the 10 level statistics, quantile-normalised inside each fold.

# %%
res = {}
res["B0_majority"] = T.cv_run("B0_majority", T.ConstantScore, F, y, folds, meta={"stage": 3, "model": "constant", "features": "-"}, verbose=False)
res["B1_rule_level"] = T.cv_run("B1_rule_level", lambda: T.RuleScore(["lvl_mean"]), F, y, folds,
                                meta={"stage": 3, "model": "rule", "features": "lvl_mean"}, verbose=False)
res["B2_rule_level_break"] = T.cv_run("B2_rule_level_break", lambda: T.RuleScore(["lvl_mean", "chg_break_shift"]), F, y, folds,
                                      meta={"stage": 3, "model": "rule", "features": "lvl_mean+chg_break_shift"}, verbose=False)

# %% [markdown]
# ### B3: choosing the regularisation strength of the sequence LR
# With 1,035 correlated inputs, the L2 strength matters. Three values are compared on the same folds.
# This is light tuning of a *baseline*, reported in full so the chosen value is not cherry-picked.

# %%
Xseq = tr.X.astype(np.float64)
for C in [0.001, 0.01, 0.1]:
    T.cv_run(f"B3_lr_raw_sequence_C{C}", lambda C=C: T.make_lr_sequence(C=C), Xseq, y, folds,
             meta={"stage": 3, "model": "logreg", "features": "raw daily log1p (1035)", "C": C}, verbose=False)
print(E.table([f"B3_lr_raw_sequence_C{C}" for C in [0.001, 0.01, 0.1]], extra=()).to_string(index=False))

# %%
level_cols = Fe.columns_for(F, ["level"])
_ = T.cv_run("B4_lr_level", lambda: T.make_lr(C=1.0), F[level_cols], y, folds,
         meta={"stage": 3, "model": "logreg", "features": "level (10)"}, verbose=False)

# %%
names = ["B0_majority", "B1_rule_level", "B2_rule_level_break", "B3_lr_raw_sequence_C0.01", "B4_lr_level"]
best_b3 = E.load_results().query("experiment.str.startswith('B3')").sort_values("AP_mean", ascending=False).experiment.iloc[0]
names[3] = best_b3
tab = E.table(names, cols=("AP", "AUC", "P@100", "P@500", "R@500", "F1@500", "train_AP"))
print(tab.to_string(index=False))

# %%
res_df = E.load_results().set_index("experiment").loc[names]
fig, ax = plt.subplots(figsize=(8, 3.6))
labels = ["Majority", "Rule: level", "Rule: level + break", "LR: raw sequence", "LR: level features"]
for i, n in enumerate(names):
    f = E.load_folds(n)
    ax.scatter(f["AP"], [i] * len(f), color=V.NEUTRAL, s=18, zorder=2)
    ax.scatter(res_df.loc[n, "AP_mean"], i, color=V.NORMAL, s=70, zorder=3)
ax.set_yticks(range(len(names)), labels)
ax.axvline(y.mean(), color=V.TEXT2, lw=1, ls="--")
ax.set(xlabel="average precision (blue = mean of 5 folds, grey = each fold)", title="Baselines on identical CV folds")
ax.grid(axis="y", visible=False)
V.savefig(fig, "03_baselines"); plt.show()

# %%
for b in names[1:]:
    print(E.compare(names[1], b))

# %% [markdown]
# ## Findings
# * **Majority (B0)** gives AP = prevalence (0.085), the floor every model must clear.
# * **Hand-made rules work.** Ranking by mean consumption alone (B1) gives AP 0.192 and P@100 0.44.
#   Adding the upward trend break (B2) raises AP to 0.212 on all 5 folds (+0.019), which confirms H3
#   and gives first support for H4.
# * **LR on level features (B4)** reaches AP 0.222, only slightly above the hand rule B2: the level
#   relationship is mostly monotone, so a fitted linear model adds little over ranking.
# * **LR on the raw daily sequence (B3)** is the strongest baseline: AP 0.293 ± 0.011, P@100 0.61,
#   P@500 0.36, +0.10 AP over the level rule on all 5 folds. Linear weights over days can express
#   "recent consumption high relative to early consumption" (the level-shift pattern from the EDA),
#   and the per-day median imputation lets them pick up missingness too. It is also the first model
#   with a clear generalisation gap (train AP 0.40 vs 0.29), expected with 1,035 correlated inputs.
#   C = 0.01 was the best of the three strengths tried.
#
# **Noise level.** The fold-to-fold standard deviation of AP is about 0.01. Mean differences
# smaller than that are only taken seriously when they are consistent across folds (paired deltas,
# wins out of 5).
#
# **Bar for later stages:** engineered-feature models and neural networks must beat
# **B3 = AP 0.293** on the same folds.

