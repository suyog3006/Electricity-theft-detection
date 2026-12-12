# %% [markdown]
# # 06 · Deep learning: representations, architectures, hybrid, anomaly detection
#
# All networks are trained with PyTorch on the laptop GPU (RTX 4050) using
# `experiments/dl_experiments.py`, on the **same 5 customer-level folds** as the traditional models.
# Per fold, the sequence scaler (and the feature transformer, for hybrids) is fitted on the training
# customers only, and early stopping / LR scheduling use a stratified 10% *inner* split of those
# customers. The validation fold is touched only to score the best checkpoint.
#
# Inputs differ by design: traditional models receive the 89 engineered features; sequence models
# receive the raw daily series as two channels (scaled log1p value + missingness mask); the hybrid
# receives both.

# %%
import sys, pathlib, json, warnings
ROOT = pathlib.Path.cwd().parent
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import evaluate as E, viz as V
warnings.filterwarnings("ignore")
pd.set_option("display.width", 180, "display.max_columns", 20, "display.max_colwidth", 40)
R = E.load_results().set_index("experiment")

def paired(a, b):
    c = E.compare(a, b)
    return f"{c['mean_delta']:+.4f} ({c['wins_b']}/5)"

def block(names, ref, labels=None):
    rows = []
    for n in names:
        if n not in R.index:
            continue
        r = R.loc[n]
        rows.append({"run": (labels or {}).get(n, n), "AP": f"{r.AP_mean:.4f} ± {r.AP_std:.4f}",
                     "P@100": round(r["P@100_mean"], 3), "P@500": round(r["P@500_mean"], 3),
                     "train AP": round(r.train_AP_mean, 3),
                     "params": int(r.n_params) if not pd.isna(r.get("n_params", np.nan)) else "-",
                     "fit s/fold": round(r.fit_s_mean, 0),
                     f"Δ vs {ref}": paired(ref, n) if n != ref else "-"})
    return pd.DataFrame(rows)

print("reference points: LightGBM (engineered) AP", round(R.loc["M_lightgbm", "AP_mean"], 4),
      "| LR raw sequence AP", round(R.loc["B3_lr_raw_sequence_C0.01", "AP_mean"], 4))

# %% [markdown]
# ## 1. Input representation (base 1-D CNN held fixed)
# Base CNN: 3 conv blocks (32/64/128 channels, kernel 7, two convs + max-pool 4 per block),
# segment head (adaptive average pooling to 8 time segments, then a small MLP), BCE loss,
# AdamW (lr 1e-3, wd 1e-4), batch 256, early stopping (patience 6) on inner-split AP.

# %%
A = ["DL_A1_cnn_base", "DL_A2_cnn_nomask", "DL_A3_cnn_customer_scale", "DL_A4_cnn_localmedian",
     "DL_A5_cnn_zerofill", "DL_A10_cnn_meanfill", "DL_A6_cnn_cap_robust", "DL_A7_cnn_time_shuffled",
     "DL_A8_cnn_global_head", "DL_A9_cnn_weekly"]
labA = {"DL_A1_cnn_base": "base: linear interp + mask, global scale", "DL_A2_cnn_nomask": "no mask channel",
        "DL_A3_cnn_customer_scale": "per-customer scaling", "DL_A4_cnn_localmedian": "local-median imputation",
        "DL_A5_cnn_zerofill": "zero fill + mask (contrast)", "DL_A10_cnn_meanfill": "constant (mean) fill + mask",
        "DL_A6_cnn_cap_robust": "robust spike cap", "DL_A7_cnn_time_shuffled": "days shuffled (control)",
        "DL_A8_cnn_global_head": "position-free (global) head", "DL_A9_cnn_weekly": "weekly means input"}
print(block(A, "DL_A1_cnn_base", labA).to_string(index=False))

# %% [markdown]
# After phase B showed that kernel 3 is clearly better, the imputation choice was re-checked with that
# kernel (phase G):

# %%
G = ["DL_B3_cnn_kernel3", "DL_G3_cnn_k3_localmedian", "DL_G2_cnn_k3_meanfill", "DL_G1_cnn_k3_zerofill"]
labG = {"DL_B3_cnn_kernel3": "kernel 3 + linear interp + mask", "DL_G3_cnn_k3_localmedian": "kernel 3 + local median + mask",
        "DL_G2_cnn_k3_meanfill": "kernel 3 + constant fill + mask", "DL_G1_cnn_k3_zerofill": "kernel 3 + zero fill + mask (contrast)"}
print(block(G, "DL_B3_cnn_kernel3", labG).to_string(index=False))

# %% [markdown]
# **Findings (D16).** Shuffling each customer's days destroys most of the signal (AP 0.27, below the
# linear baseline): the CNN learns *temporal* patterns. The missingness mask is worth about 0.10 AP;
# global scaling beats per-customer scaling by 0.045 (absolute level matters); daily input beats weekly
# means by 0.05; spike capping does not help. Linear interpolation and the 31-day local median are
# equivalent, a constant fill is worse and less stable. Zero fill scores highest, but only by 0.007 on
# 3 of 5 folds with kernel 3, and it would encode missing days as zero consumption, which this project
# rules out, so it is reported as a contrast only. **Chosen: linear interpolation + mask, global log1p
# scaling, daily resolution.**

# %% [markdown]
# ## 2. CNN architecture

# %%
REP_BEST = "DL_A1_cnn_base"
B = ["DL_A1_cnn_base", "DL_B1_cnn_shallow", "DL_B2_cnn_deep", "DL_B3_cnn_kernel3", "DL_B4_cnn_kernel15",
     "DL_B5_cnn_avgpool", "DL_B6_cnn_wide"]
labB = {"DL_A1_cnn_base": "base (3 blocks, k7, 32-64-128)", "DL_B1_cnn_shallow": "2 blocks", "DL_B2_cnn_deep": "4 blocks",
        "DL_B3_cnn_kernel3": "kernel 3", "DL_B4_cnn_kernel15": "kernel 15", "DL_B5_cnn_avgpool": "average pooling",
        "DL_B6_cnn_wide": "2x channels (64-128-256)"}
print(block(B, "DL_A1_cnn_base", labB).to_string(index=False))

# %% [markdown]
# **Findings (D17).** The only change that helps is a *shorter* kernel (3: +0.025, 5/5 folds, with fewer
# parameters); long kernels (15) and average pooling smooth away the sharp local events that matter.
# Depth and width add parameters and instability, not accuracy. Keeping position information
# (segment head) beats a position-free head by 0.026: *when* a change happens matters.

# %% [markdown]
# ## 3. Recurrent networks: LSTM vs GRU
# Weekly means (148 steps, value + missing-fraction channels) by default, because 1,035-step
# recurrences are slow and long-range gradients are hard to learn; two daily runs test that choice.

# %%
C = ["DL_C1_lstm_h64", "DL_C2_gru_h64", "DL_C3_lstm_h128_l2", "DL_C4_gru_h128_l2", "DL_C5_gru_h64_bidir",
     "DL_C6_gru_h64_daily", "DL_C7_lstm_h64_daily"]
labC = {"DL_C1_lstm_h64": "LSTM 64, weekly", "DL_C2_gru_h64": "GRU 64, weekly", "DL_C3_lstm_h128_l2": "LSTM 128x2, weekly",
        "DL_C4_gru_h128_l2": "GRU 128x2, weekly", "DL_C5_gru_h64_bidir": "bi-GRU 64, weekly",
        "DL_C6_gru_h64_daily": "GRU 64, daily", "DL_C7_lstm_h64_daily": "LSTM 64, daily"}
print(block(C, "DL_C1_lstm_h64", labC).to_string(index=False))
# %% [markdown]
# The first LSTM stopped improving only at the 40-epoch limit with training AP ≈ validation AP ≈ 0.33,
# i.e. it was under-fitted. The recurrent nets were therefore re-run with a 5x larger budget
# (200 epochs, lr 3e-3, patience 20), with the same early-stopping rule:

# %%
Rr = ["DL_R1_lstm_h64_long", "DL_R2_gru_h64_long", "DL_R3_lstm_h128_l2_long", "DL_R4_gru_h128_l2_long",
      "DL_R5_gru_h64_daily_long"]
labR = {"DL_R1_lstm_h64_long": "LSTM 64, weekly, long", "DL_R2_gru_h64_long": "GRU 64, weekly, long",
        "DL_R3_lstm_h128_l2_long": "LSTM 128x2, weekly, long", "DL_R4_gru_h128_l2_long": "GRU 128x2, weekly, long",
        "DL_R5_gru_h64_daily_long": "GRU 64, daily, long"}
print(block(Rr, "DL_R1_lstm_h64_long", labR).to_string(index=False))
labC.update(labR)
for a, b in [("DL_C1_lstm_h64", "DL_C2_gru_h64"), ("DL_C3_lstm_h128_l2", "DL_C4_gru_h128_l2"),
             ("DL_C7_lstm_h64_daily", "DL_C6_gru_h64_daily"), ("DL_R1_lstm_h64_long", "DL_R2_gru_h64_long"),
             ("DL_R3_lstm_h128_l2_long", "DL_R4_gru_h128_l2_long")]:
    if a in R.index and b in R.index:
        print(f"GRU vs LSTM ({labC[b]} vs {labC[a]}): {paired(a, b)};  fit time ratio GRU/LSTM "
              f"{R.loc[b, 'fit_s_mean'] / R.loc[a, 'fit_s_mean']:.2f}")

# %% [markdown]
# **Findings (D17b).** With the CNN's budget the recurrent nets were under-fitted; a 5x budget adds
# +0.07 AP for the LSTM and +0.03 for the GRU. GRU beats LSTM in every pairing (+0.05 on all folds
# for one layer). But the best recurrent model (AP ≈ 0.44) stays 0.16 below the CNN on every fold:
# the signal consists of local events at known calendar positions, which convolution + max pooling +
# a positional head capture directly. Bidirectional and daily-step variants add instability, not
# accuracy.

# %% [markdown]
# ## 4. Hybrid wide-and-deep: is the information complementary?

# %%
D_ = ["DL_D3_hybrid_sequence_only", "DL_D2_hybrid_features_only", "DL_D1_hybrid_both"]
labD = {"DL_D3_hybrid_sequence_only": "CNN branch only", "DL_D2_hybrid_features_only": "engineered-feature MLP only",
        "DL_D1_hybrid_both": "both branches (wide & deep)"}
print(block(D_, "DL_D3_hybrid_sequence_only", labD).to_string(index=False))
print("hybrid (both) vs CNN alone:", paired("DL_B3_cnn_kernel3", "DL_D1_hybrid_both"))
print("feature MLP vs LightGBM on the same 89 features:", paired("M_lightgbm", "DL_D2_hybrid_features_only"))

# %% [markdown]
# **Late fusion instead of joint training.** Out-of-fold probabilities of LightGBM (engineered
# features) and the CNN (raw sequence) are averaged; same folds, so deltas stay paired.

# %%
bl = [n for n in R.index if n.startswith("S_blend_M_lightgbm__DL_B3_cnn_kernel3_w")]
rows = [{"weight on CNN": float(n.rsplit("_w", 1)[1]), "AP": f"{R.loc[n, 'AP_mean']:.4f} ± {R.loc[n, 'AP_std']:.4f}",
         "P@100": round(R.loc[n, "P@100_mean"], 3), "P@500": round(R.loc[n, "P@500_mean"], 3),
         "vs LightGBM": paired("M_lightgbm", n), "vs CNN": paired("DL_B3_cnn_kernel3", n)} for n in bl]
print(pd.DataFrame(rows).sort_values("weight on CNN").to_string(index=False))

# %% [markdown]
# **Findings (D18).** The two sources are complementary, but only late fusion exploits it. Inside one
# network the feature branch is weak (MLP 0.42 vs LightGBM 0.54 on the same features) and the joint
# model equals the CNN alone. Averaging LightGBM and the CNN gains +0.031 over the CNN and +0.086 over
# LightGBM, on every fold. Weights 0.5 and 0.6 are within 0.001, so equal weights are used.

# %% [markdown]
# ## 5. Autoencoder anomaly detection
# Trained on normal training-fold customers only; the anomaly score is the masked reconstruction
# error. Theft labels are used only to evaluate the ranking.

# %%
E_ = ["DL_E1_ae_weekly", "DL_E2_ae_daily", "DL_E3_ae_weekly_custscale"]
labE = {"DL_E1_ae_weekly": "AE weekly, global scale", "DL_E2_ae_daily": "AE daily, global scale",
        "DL_E3_ae_weekly_custscale": "AE weekly, per-customer scale"}
print(block(E_, "DL_E1_ae_weekly", labE).to_string(index=False))

# %% [markdown]
# **Findings (D19).** The best autoencoder (weekly, AP 0.19) is no better than ranking by mean
# consumption and far below every supervised model: many normal customers are unusual and many
# thieves look ordinary. Per-customer scaling, which removes the level, leaves almost nothing.

# %% [markdown]
# ## 6. Class imbalance for the CNN (training folds only)

# %%
Fr = ["DL_D3_hybrid_sequence_only"] + [f"DL_F_DL_D3_hybrid_sequence_only_{t}" for t in ["wbce", "wbce_sqrt", "focal", "oversample"]]
labF = {Fr[0]: "BCE (CNN B3)", Fr[1]: "weighted BCE (10.7)", Fr[2]: "weighted BCE (sqrt, 3.3)", Fr[3]: "focal loss (γ=2)",
        Fr[4]: "class-balanced oversampling"}
print(block(Fr, Fr[0], labF).to_string(index=False))

# %% [markdown]
# **Findings (D20).** Re-weighting and oversampling lower AP; focal loss is indistinguishable from
# BCE (+0.002, 3/5 folds, SD of fold differences 0.023). Plain BCE is kept.

# %% [markdown]
# ## 7. Random search around the chosen CNN
# 12 random configurations (learning rate, weight decay, batch size, dropout, head dropout, kernel 3/5,
# channel widths, number of head segments), each on the same 5 folds.

# %%
T_ = sorted(n for n in R.index if n.startswith("DL_T") and n.endswith("DL_B3_cnn_kernel3"))
if T_:
    tt = pd.DataFrame([{"trial": n[4:6], **json.loads(R.loc[n, "tuning"]), "AP": round(R.loc[n, "AP_mean"], 4),
                        "AP sd": round(R.loc[n, "AP_std"], 4), "vs B3": paired("DL_B3_cnn_kernel3", n)} for n in T_])
    print(tt.sort_values("AP", ascending=False).to_string(index=False))

# %% [markdown]
# **Seed check.** The best trial is the maximum of 12 noisy estimates, so it and the untuned CNN were
# re-trained with two more seeds (initialisation, batch order and inner split all change).

# %%
seeds = {"untuned CNN (B3)": ["DL_B3_cnn_kernel3", "DL_S_DL_B3_cnn_kernel3_seed43", "DL_S_DL_B3_cnn_kernel3_seed44"],
         "tuned CNN (T06)": ["DL_T06_DL_B3_cnn_kernel3", "DL_S_DL_T06_DL_B3_cnn_kernel3_seed43",
                             "DL_S_DL_T06_DL_B3_cnn_kernel3_seed44"]}
print(pd.DataFrame({k: [round(R.loc[n, "AP_mean"], 4) for n in v] + [round(np.mean([R.loc[n, "AP_mean"] for n in v]), 4)]
                    for k, v in seeds.items()}, index=["seed 42", "seed 43", "seed 44", "mean"]).T.to_string())
for a, b in zip(*seeds.values()):
    print(f"{b[-6:] if 'seed' in b else 'seed42'}: tuned vs untuned {paired(a, b)}")
print("mean of the 3 tuned seeds' predictions:", f"AP {R.loc['DL_ENS_cnn_tuned_3seeds', 'AP_mean']:.4f}",
      "| vs single tuned CNN", paired("DL_T06_DL_B3_cnn_kernel3", "DL_ENS_cnn_tuned_3seeds"))

# %% [markdown]
# **Findings (D17c).** Ten of 12 random configurations are worse than the hand-set CNN; the winner
# (finer 16-segment positional head, wider channels, smaller batches and learning rate) keeps its
# +0.03 advantage with new seeds (14 of 15 seed × fold pairs), while one configuration's mean AP varies
# by only ≈ 0.003 between seeds. Averaging three seeds' predictions adds another +0.035 on every fold:
# individual networks carry a lot of variance.

# %% [markdown]
# ## 8. Final model: LightGBM + three tuned CNNs (D21)

# %%
fb = sorted(n for n in R.index if n.startswith("S_blend_M_lightgbm__DL_ENS_cnn_tuned_3seeds_w"))
print(pd.DataFrame([{"weight on CNN average": float(n.rsplit("_w", 1)[1]), "AP": round(R.loc[n, "AP_mean"], 4),
                     "AP sd": round(R.loc[n, "AP_std"], 4), "P@100": round(R.loc[n, "P@100_mean"], 3),
                     "P@500": round(R.loc[n, "P@500_mean"], 3), "vs CNN average": paired("DL_ENS_cnn_tuned_3seeds", n)}
                    for n in fb]).sort_values("weight on CNN average").to_string(index=False))

# %% [markdown]
# The pre-specified rule "equal weight per model" (LightGBM and each CNN 0.25, i.e. 0.75 on the CNN
# average) lies on the flat optimum (0.70–0.80 all within 0.0004), so no weight is fitted to the folds.
# The final blend beats the CNN average on all five folds (+0.013) and LightGBM alone by +0.13.

# %% [markdown]
# ## 9. Training dynamics of the tuned CNN

# %%
h = json.loads((ROOT / "experiments/results/histories/DL_T06_DL_B3_cnn_kernel3.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for k, hist in enumerate(h):
    d = pd.DataFrame(hist)
    axes[0].plot(d.epoch, d.train_loss, color=V.NORMAL, alpha=.6, lw=1.3, label="training loss" if k == 0 else None)
    axes[0].plot(d.epoch, d.inner_loss, color=V.THEFT, alpha=.6, lw=1.3, label="inner-validation loss" if k == 0 else None)
    axes[1].plot(d.epoch, d.inner_AP, color=V.NORMAL, alpha=.6, lw=1.3)
    axes[1].scatter(d.epoch[d.inner_AP.idxmax()], d.inner_AP.max(), color=V.THEFT, s=20, zorder=3)
axes[0].set(xlabel="epoch", ylabel="BCE loss", title="Loss (5 folds)"); axes[0].legend()
axes[1].set(xlabel="epoch", ylabel="inner-validation AP", title="Early stopping picks the best epoch (orange)")
V.savefig(fig, "06_cnn_training_curves"); plt.show()

# %% [markdown]
# ## 10. Fair comparison across all model families
# Same 5 folds and metrics for every row. Fit time is per fold (training on ~28,800 customers; neural
# networks on an RTX 4050, tree models on 16 CPU threads), prediction time per 1,000 customers.

# %%
fams = [("Rule: mean consumption", "B1_rule_level"), ("Logistic regression, raw sequence", "B3_lr_raw_sequence_C0.01"),
        ("Logistic regression, features", "M_lr_C0.1"), ("Random forest, features", "M_random_forest"),
        ("XGBoost, features", "M_xgboost"), ("LightGBM, features", "M_lightgbm"),
        ("Autoencoder (unsupervised)", "DL_E1_ae_weekly"), ("LSTM (2x128, weekly)", "DL_R3_lstm_h128_l2_long"),
        ("GRU (64, weekly)", "DL_R2_gru_h64_long"), ("Hybrid wide-and-deep (joint)", "DL_D1_hybrid_both"),
        ("1-D CNN (untuned)", "DL_B3_cnn_kernel3"), ("1-D CNN (tuned)", "DL_T06_DL_B3_cnn_kernel3"),
        ("1-D CNN (tuned, 3 seeds)", "DL_ENS_cnn_tuned_3seeds"),
        ("Final: LightGBM + 3 tuned CNNs", "S_blend_M_lightgbm__DL_ENS_cnn_tuned_3seeds_w0.75")]
rows = []
for lab, n in fams:
    r = R.loc[n]
    rows.append({"model": lab, "run": n, "AP": round(r.AP_mean, 4), "AP sd": round(r.AP_std, 4),
                 "AUC": round(r.AUC_mean, 3), "P@100": round(r["P@100_mean"], 3), "P@500": round(r["P@500_mean"], 3),
                 "R@500": round(r["R@500_mean"], 3), "train AP": round(r.train_AP_mean, 3) if pd.notna(r.train_AP_mean) else None,
                 "params": int(r.n_params) if pd.notna(r.get("n_params")) else None,
                 "fit s/fold": round(r.fit_s_mean, 1) if pd.notna(r.fit_s_mean) else None,
                 "predict ms/1k": round(r.pred_ms_per_1k_mean, 1) if pd.notna(r.get("pred_ms_per_1k_mean")) else None})
cmp_ = pd.DataFrame(rows)
cmp_.to_csv(ROOT / "experiments/results/model_comparison_cv.csv", index=False)
print(cmp_.drop(columns="run").to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 4.6))
order = cmp_.sort_values("AP")
for i, (_, r) in enumerate(order.iterrows()):
    f = E.load_folds(r.run)["AP"]
    ax.scatter(f, [i] * len(f), color=V.NEUTRAL, s=14, zorder=2)
    ax.scatter(r.AP, i, color=V.THEFT if r.run.startswith("S_blend") else V.NORMAL, s=60, zorder=3)
    ax.text(0.785, i, f"{r.AP:.3f}", va="center", ha="right", fontsize=8.5, color=V.TEXT)
ax.axvline(0.0853, color=V.TEXT2, ls=":", lw=1); ax.text(0.09, -0.6, "random (0.085)", fontsize=8, color=V.TEXT2)
ax.set_yticks(range(len(order)), order.model)
ax.text(0.785, len(order) - 0.4, "mean AP", ha="right", fontsize=8, color=V.TEXT2)
ax.set(xlabel="average precision (5-fold CV; grey = individual folds)", xlim=(0, 0.79),
       title="Raw-sequence CNN beats engineered features; the blend of both is best")
ax.grid(axis="y", visible=False)
V.savefig(fig, "06_model_comparison"); plt.show()

# %% [markdown]
# **Reading the table.** Fit times are per fold (about 28,800 customers): LightGBM trains in ~5 s on
# the CPU, the tuned CNN in ~90 s on the GPU; the final blend therefore costs about 5 minutes to retrain
# and still scores 1,000 customers in a fraction of a second. The GRU shown is the stable weekly
# long-budget model (AP 0.436 ± 0.023); a daily variant scored 0.440 but with twice the fold spread and
# a degenerate refit on the full training set (best epoch 3), so it is not used as the representative.
# Prediction times of the averaged/blended rows are the sums of their parts and are not measured
# separately. CV figures for the last three rows are optimistic, because their configuration was chosen
# on these folds; the locked test set gives the unbiased comparison (notebook 07).
