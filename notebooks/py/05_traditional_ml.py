# %% [markdown]
# # 05 · Traditional machine learning: model families, imbalance, tuning
#
# All models receive the 89 engineered features selected in notebook 04 and are scored on the same
# 5 folds. Runs: `experiments/traditional_ml.py` (models, curves, imbalance, tune).

# %%
import sys, pathlib, json, warnings
ROOT = pathlib.Path.cwd().parent
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import evaluate as E, viz as V
warnings.filterwarnings("ignore")
pd.set_option("display.width", 170, "display.max_columns", 20)
R = E.load_results().set_index("experiment")

def paired(a, b):
    c = E.compare(a, b)
    return f"{c['mean_delta']:+.4f} ({c['wins_b']}/5)"

# %% [markdown]
# ## 1. Model families (untuned, no imbalance correction)

# %%
fam = {"M_lr_C0.1": "Logistic regression", "M_extra_trees": "Extra trees", "M_random_forest": "Random forest",
       "M_hist_gb": "HistGradientBoosting", "M_xgboost": "XGBoost", "M_lightgbm": "LightGBM"}
rows = []
for n, lab in fam.items():
    r = R.loc[n]
    rows.append({"model": lab, "AP": f"{r.AP_mean:.4f} ± {r.AP_std:.4f}", "P@100": round(r["P@100_mean"], 3),
                 "P@500": round(r["P@500_mean"], 3), "R@500": round(r["R@500_mean"], 3),
                 "train AP": round(r.train_AP_mean, 3), "gap": round(r.train_AP_mean - r.AP_mean, 3),
                 "fit s/fold": round(r.fit_s_mean, 1), "predict ms /1k": round(r.pred_ms_per_1k_mean, 1),
                 "vs LightGBM": paired("M_lightgbm", n) if n != "M_lightgbm" else "-"})
print(pd.DataFrame(rows).to_string(index=False))
print("\nLR regularisation:", {c: round(R.loc[f'M_lr_C{c}', 'AP_mean'], 4) for c in (0.01, 0.1, 1.0)})

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
for i, (n, lab) in enumerate(fam.items()):
    f = E.load_folds(n)
    ax.scatter(f["AP"], [i] * 5, color=V.NEUTRAL, s=16, zorder=2)
    ax.scatter(f["train_AP"].mean(), i, marker="|", s=160, color=V.THEFT, zorder=3)
    ax.scatter(f["AP"].mean(), i, color=V.NORMAL, s=60, zorder=3)
ax.set_yticks(range(len(fam)), list(fam.values()))
ax.scatter([], [], color=V.NORMAL, label="validation AP (mean)"); ax.scatter([], [], marker="|", s=160, color=V.THEFT, label="training AP (mean)")
ax.scatter([], [], color=V.NEUTRAL, s=16, label="validation AP, each fold")
ax.legend(loc="lower right", fontsize=8)
ax.set(xlabel="average precision", title="Boosting dominates; every tree model overfits the training folds")
ax.grid(axis="y", visible=False)
V.savefig(fig, "05_model_families"); plt.show()

# %% [markdown]
# **Findings.** LightGBM is the strongest family (AP 0.541 ± 0.019, P@100 0.90) and also among the
# cheapest: about 5 s to fit a fold and 5 ms to score 1,000 customers. XGBoost (−0.011, 0/5 folds) and
# HistGradientBoosting (−0.015) are close but consistently behind. Bagged trees (random forest, extra
# trees) trail by 0.1 AP: averaging deep, de-correlated trees ranks well in the very top but has poor
# precision further down. Logistic regression on the same features plateaus at 0.345 whatever the
# regularisation, which shows the signal is non-linear (interactions between level, change and
# missingness). All tree models overfit the training folds heavily (training AP 0.91–0.96), yet validation
# AP is stable across folds, so the gap means memorisation of individual customers rather than unstable
# rankings.

# %% [markdown]
# ## 2. Class imbalance (training folds only; resamplers sit inside the fold pipeline)

# %%
imb = ["none", "class_weight", "sqrt_weight", "random_over", "smote", "undersample"]
rows = []
for model, prefix in [("LightGBM", "I_lgbm_"), ("Logistic regression", "I_lr_")]:
    for t in imb:
        n = prefix + t
        if n not in R.index:
            continue
        r = R.loc[n]
        rows.append({"model": model, "treatment": t, "AP": f"{r.AP_mean:.4f} ± {r.AP_std:.4f}",
                     "P@100": round(r["P@100_mean"], 3), "P@500": round(r["P@500_mean"], 3),
                     "vs none": paired(prefix + "none", n) if t != "none" else "-"})
print(pd.DataFrame(rows).to_string(index=False))

# %% [markdown]
# **Findings.** No correction helps. For LightGBM every treatment is worse than none on all 5 folds:
# class weights −0.017, square-root weights −0.007, random oversampling −0.011, SMOTE −0.044,
# undersampling −0.076. With 8.5% positives (about 2,460 thieves per training fold) the minority class
# is not tiny, and AP and P@K depend only on the *ranking*, which re-weighting does not improve.
# Re-weighting mainly shifts and distorts the probability scale. SMOTE invents customers by
# interpolating features of neighbouring thieves (for example averaging two missingness patterns),
# which creates unrealistic profiles; undersampling discards 90% of normal customers. The same holds
# for logistic regression (class weights −0.017, SMOTE −0.070). **Decision: no imbalance correction;
# the operating threshold is set explicitly instead (stage 6).**

# %% [markdown]
# ## 3. Learning curves (finalists)

# %%
lc = pd.read_csv(ROOT / "experiments/results/learning_curves.csv")
g = lc.groupby(["model", "frac"]).agg(n=("n_train", "mean"), train=("train_AP", "mean"), val=("val_AP", "mean"),
                                       val_sd=("val_AP", "std")).reset_index()
print(g.round(4).to_string(index=False))
fig, ax = plt.subplots(figsize=(8, 3.8))
for (m, d), col in zip(g.groupby("model"), [V.NORMAL, V.SERIES[2], V.SERIES[3]]):
    lab = {"M_lightgbm": "LightGBM", "M_lr_C0.1": "Logistic regression"}.get(m, m)
    ax.plot(d.n, d.val, marker="o", color=col, label=f"{lab}: validation")
    ax.plot(d.n, d.train, ls="--", color=col, lw=1.5, label=f"{lab}: training")
ticks = sorted(g.n.unique())
ax.set_xscale("log"); ax.set_xticks(ticks, [f"{t:,.0f}" for t in ticks]); ax.minorticks_off()
ax.set(xlabel="training customers (log scale)", ylabel="average precision",
       title="Validation AP still rising at full size: more data would help")
ax.legend(fontsize=8, loc="center right")
V.savefig(fig, "05_learning_curves"); plt.show()

# %% [markdown]
# **Findings.** LightGBM's validation AP climbs steadily with training size (0.39 at 2,900 customers,
# 0.44 at 7,200, 0.49 at 14,400, 0.52 at 21,600, 0.54 at 28,800) and has not flattened: more labelled
# customers would still help, and the model is variance-limited (training AP near 1 at small sizes).
# Logistic regression is bias-limited: training and validation AP converge at about 0.35 and more data
# barely moves it. This also tells us that the *flexibility* of the model, not the amount of data, is
# what separates the two, which motivates testing higher-capacity sequence models (notebook 06).

# %% [markdown]
# ## 4. Hyper-parameter tuning (LightGBM, random search)
# 40 random configurations, each scored by mean AP on the same 5 folds. The selected configuration's
# CV score is optimistically biased (it was chosen on these folds), which is one reason the locked
# test set exists.

# %%
tu = pd.read_csv(ROOT / "experiments/results/tuning_lightgbm.csv").sort_values("AP_mean", ascending=False)
print(f"trials: {len(tu)}; best AP {tu.AP_mean.iloc[0]:.4f}; median trial {tu.AP_mean.median():.4f}; "
      f"default config {R.loc['M_lightgbm', 'AP_mean']:.4f}")
print(tu.head(5).drop(columns=[c for c in tu.columns if c.startswith("AP_f")]).round(4).to_string(index=False))
best = json.loads((ROOT / "experiments/results/best_lightgbm_params.json").read_text())
print("\nselected:", best)
print("tuned vs default:", paired("M_lightgbm", "M_lightgbm_tuned"),
      "| tuned train AP:", round(R.loc["M_lightgbm_tuned", "train_AP_mean"], 3))
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.scatter(tu.num_leaves, tu.AP_mean, c=V.NORMAL, s=24)
ax.axhline(R.loc["M_lightgbm", "AP_mean"], color=V.TEXT2, ls="--", lw=1)
ax.text(tu.num_leaves.max(), R.loc["M_lightgbm", "AP_mean"] + 0.002, "default config", ha="right", fontsize=8, color=V.TEXT2)
ax.set(xlabel="num_leaves", ylabel="CV AP", title="Random-search trials")
V.savefig(fig, "05_tuning_trials"); plt.show()

# %% [markdown]
# **Findings.** The best of 40 random configurations (slow learning rate 0.011, 1,395 trees, 99 leaves,
# half the features per tree) scores AP 0.545 against 0.541 for the hand-set default: +0.004, better on
# only 3 of 5 folds, with a fold-to-fold standard deviation of the difference (0.005) larger than the
# gain. Because it was selected as the maximum of 40 noisy estimates on these same folds, even this
# small gain is optimistic. It is also 4.5x slower to fit and 5x slower to score. **Decision: keep the
# default LightGBM configuration** (D14); the search shows the default already sits on the plateau of
# good configurations (the median trial is below it).
