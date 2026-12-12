# Decision log

Every important modelling decision, the evidence behind it and the alternatives that lost.
Numbers come from the notebooks and `experiments/results/`; nothing here was written before
the corresponding experiment ran. "CV" always means the same 5 stratified folds of the 36,016
training customers; the 6,356-customer test set stays locked until stage 7.

---

## D0 · Dataset source and acquisition

**Question.** Where does the SGCC data come from, and how is it obtained reproducibly?

**Evidence.** The paper's authors (Zheng et al., *IEEE TII* 14(4), 2018) published the data at
`github.com/henryRDlab/ElectricityTheftDetection` as a three-part split ZIP (`data.z01`, `data.z02`,
`data.zip`, 52.5 MB). Kaggle copies exist, but they are third-party re-uploads.

**Decision.** Use the original release, pinned to commit `8db682e`, with SHA-256 checksums recorded in
`scripts/download_data.py`. Windows cannot unzip split archives natively, so the script reassembles the
parts and inflates the single member (`data.csv`, 175,194,613 bytes) with the standard library and checks
its CRC-32. Raw data stays out of Git.

---

## D1 · Structural repairs: column order and calendar

**Question.** Is the raw daily matrix usable as a time series as-is?

**Evidence (notebook 01, §1).** Date columns are in string order (`2014/1/1, 2014/1/10, …`).
Only 1,034 date columns exist for the 1,035-day period: **2016-09-18 is absent**. Rows are sorted by
label (the first 3,615 rows are all thieves).

**Decision.** Re-order columns chronologically and insert 2016-09-18 as an all-missing day (1,035-day
regular grid). Build splits from alphabetically sorted IDs so the label-sorted row order cannot leak.
`CONS_NO` is an identifier only and is never a feature.

---

## D2 · Duplicates, degenerate customers, removal policy

**Question.** Should any customers be removed (duplicates, empty histories, unusual readings)?

**Evidence (notebook 01, §2).** 1,014 rows share an identical history with another row, but 1,010 of
them are "trivial" customers whose readings are all zero or missing; the remaining two pairs are
near-zero normal customers with agreeing labels. 2,114 customers are trivial (theft share 1.7% vs 8.5%
overall); 5 are entirely missing (3 theft).

**Approaches considered.** (a) Drop trivial/all-missing customers; (b) keep everyone.

**Decision.** Keep everyone. There are no true duplicated customers, so there is no cross-split
leakage, and trivial customers carry information (they are rarely thieves). Dropping them would also
make the evaluation easier than real deployment, where such accounts exist.

---

## D3 · Locked test split and validation folds

**Decision.** Stratified 15% test split (6,356 customers, 542 theft) and 5 stratified folds on the
36,016 training customers (≈7,203 per fold, ≈615 theft each), seed 42, from IDs sorted alphabetically.
The test set is reachable only through `load_test(..., i_am_doing_final_evaluation=True)`.
Test-ID SHA-256 prefix: `74a1101a2ded8ab1`.

**Why 5 folds.** Each validation fold then has roughly the same size and number of positives as the
test set (≈615 vs 542 thieves), so per-fold precision@K is directly comparable to the final test
numbers, and 5 trainings per configuration keeps deep-learning comparisons affordable on one GPU.

---

## D4 · Missing values: meaning and representation

**Question.** What does missingness mean here, does it carry signal, and how should it be filled?

**Evidence (notebook 01, §3-4, §7; training customers only).**
- 25.7% of readings are missing. 72% of missing readings are *leading* (the series starts late),
  27.5% are interior gaps and 0.4% are trailing.
- **Regime change:** on 1 Jan 2016 the share of customers missing a day drops from roughly 40% to about 2%.
  Before then, theft-labelled customers are missing more often (about 54% vs 42% by Dec 2015).
- Theft-labelled customers: median 21% vs 9% of days missing; mean longest interior gap 102 vs 58 days.
- As a raw score, the longest interior gap reaches AP 0.122 vs prevalence 0.085.
- Imputation benchmark (real interior gap masks transplanted onto 11,249 near-complete customers,
  1.52 M hidden readings), log1p-MAE: local median (31 d) 0.315, linear 0.322, customer median 0.367,
  forward fill 0.386, Zheng et al. rule 1.591, zero fill 1.604. Linear is best for 1-7 day gaps;
  the local median is slightly better on gaps over 30 days.

**Approaches considered.** Zero fill, Zheng et al.'s neighbour rule, forward fill, linear interpolation,
customer median, local rolling median, model-native NaN handling, explicit masks.

**Decision.**
- Missing readings are never read as zero consumption.
- Feature-based models compute statistics on observed readings and keep NaN (LightGBM/XGBoost handle
  it natively; other models get median imputation inside the CV pipeline).
- Sequence models: linear interpolation of interior gaps plus a **binary mask channel**, so
  "imputed" is always distinguishable from "measured". The local median stays as the alternative to
  compare in the deep-learning representation experiments.
- Missingness features are a candidate group (H1). Because missingness partly reflects the
  2014-2015 data-collection process, its contribution is quantified separately in the ablation.

---

## D5 · Extreme readings

**Evidence (notebook 01, §6).** Median reading 4.6 kWh/day; 99.99th percentile about 2,026. Isolated single-day
spikes of 640,000-800,003 kWh occur for customers whose median is 0-4 kWh (meter or recording errors),
while some customers are genuinely large (median 14,880 kWh/day). 38 training customers have a
reading above 10,000 kWh/day.

**Decision.** Keep all readings at this stage. All models work on log1p scale. Whether per-customer
spike capping helps is a cross-validated experiment (stage 4/5), not an assumption.

---

## D6 · Zero readings (hypothesis only, tested in stage 4)

**Evidence (notebook 01, §5).** Theft-labelled customers have *fewer* zero readings on average; all-zero
customers are mostly normal. The theft rate is non-monotonic in zero share: 7.5% with 0-5% zeros,
11-12% with 5-50% zeros, 1.7% for customers who are (almost) always zero.

**Hypothesis H2.** Intermittent zero spells inside active consumption are informative, while overall
zero share is not. Zero readings are kept as real observations.

---

## D7 · What the EDA says about where the signal is (notebook 02)

**Question.** Is the class difference mainly statistical/behavioural, local-temporal, long-range
sequential, or a combination? Which hypotheses should stages 4-5 test?

**Evidence (training customers, univariate average precision; prevalence 0.085).**

| Family | Best single statistic | AP | Direction |
|---|---|---|---|
| Level | customer mean kWh/day | 0.191 | higher = theft |
| Long-range change | level shift at best monthly change point | 0.162 | upward shift = theft |
| Dependence | autocorrelation lag 1 | 0.140 | higher = theft (non-stationarity) |
| Missingness | longest interior gap | 0.122 | longer = theft |
| Year-on-year | log(2016 / 2015 Jan-Oct mean) | 0.116 | increase = theft |
| Zeros | any zero statistic | ≤ 0.093 | none |
| Weekly / seasonal | day-of-week or month amplitude | ≤ 0.091 | none |

- Theft-labelled customers consume more (median 8.8 vs 5.5 kWh/day).
- Relative to their own mean, theft-labelled consumption *rises* over 2014 → 2016 (0.82 → 0.92 → 1.19;
  normal customers 1.00 → 0.93 → 1.05).
- Weekly periodicity is weak in both classes; zero spells (inside, before or after active use) are
  uninformative on their own.

**Interpretation and caveat.** The strongest temporal signal is an *upward* level shift. One plausible
mechanism is label timing (metering corrected after an inspection), which would make part of the
signal a consequence of detection. Inspection dates are not available, so this is reported as a
limitation and not "fixed".

**Hypotheses carried into stages 4-5.** H1 missingness features help · H2 zero-spell features help
only via interactions (expected no) · H3 level is the strongest feature family · H4 change/trend-break
features add signal beyond level · H5 sequence models prefer global (level-preserving) scaling over
per-customer scaling · H6 sequence models need a monthly-scale receptive field.

---

## D8 · Skewness treatment

**Evidence.** Pooled raw skewness ≈ 2,400; after log1p, 0.20; median per-customer log1p skewness 0.01.

**Decision.** log1p(kWh) is the base scale for every model input. Tree models are unaffected; for
linear models and neural networks, the scaling choice (global vs per-customer, spike capping) is an
experiment in stages 3-5 rather than an assumption.

---

## D9 · Evaluation protocol and metrics

**Question.** How should models be compared, given 8.5% prevalence and an inspection-driven use case?

**Decision.**
- **Primary metric: average precision (PR-AUC).** Threshold-free and focused on the positive class.
  Accuracy is not used: an all-"normal" predictor is 91.5% accurate.
- **Operational metrics:** precision and recall in the top K = 100 / 500 ranked customers, and F1 when
  the top 500 are flagged. Validation folds (≈7,203 customers) are within 13% of the test size
  (6,356), so these K values mean nearly the same thing in CV and on the test set.
- ROC-AUC and MAP@100 are reported for comparison with Zheng et al. (2018) but not used for decisions.
- Training-fold AP is logged for every model to expose overfitting.
- All models use the same 5 folds. Comparisons are **paired** (per-fold delta, wins out of 5),
  because the fold-to-fold AP standard deviation (≈0.01) is larger than many model differences.
- Every run is logged to `experiments/results/cv_results.csv` (plus per-fold JSON).

---

## D10 · Baselines (notebook 03)

| Baseline | AP (mean ± sd, 5 folds) | P@100 | P@500 | train AP |
|---|---|---|---|---|
| B0 majority (constant) | 0.085 ± 0.000 | 0.10 | 0.07 | 0.085 |
| B1 rule: mean consumption | 0.192 ± 0.014 | 0.44 | 0.25 | - |
| B2 rule: mean + upward break (rank average) | 0.212 ± 0.007 | 0.42 | 0.29 | - |
| B3 logistic regression, raw daily log1p (C = 0.01) | **0.293 ± 0.011** | 0.61 | 0.36 | 0.404 |
| B4 logistic regression, 10 level features | 0.222 ± 0.010 | 0.39 | 0.30 | 0.222 |

B3's regularisation was chosen from C ∈ {0.001, 0.01, 0.1} (AP 0.286 / 0.293 / 0.267).
**B3 is the bar** that engineered-feature models and neural networks must beat.

---

## D11 · Engineered feature set (notebook 04)

**Question.** Which EDA-motivated feature groups improve cross-validated performance, and which are
redundant?

**Experiments.** LightGBM with fixed untuned defaults as the probe; incremental addition in EDA order,
each group alone, leave-one-group-out, redundancy pruning, spike capping, and a 2016-only variant
(`experiments/feature_ablation.py`).

**Results (CV AP, mean of 5 folds; paired Δ with folds improved).**

| Step | AP | Δ |
|---|---|---|
| level (10) | 0.305 | - |
| + change (11) | 0.366 | +0.061 (5/5) |
| + dependence (6) | 0.402 | +0.036 (5/5) |
| + missing (9) | 0.527 | +0.125 (5/5) |
| + variability (8) | 0.532 | +0.005 (4/5) |
| + seasonal (4) | 0.528 | −0.004 (1/5) |
| + zeros (7) | 0.536 | +0.008 (4/5) |
| + monthly means (34) | **0.541 ± 0.019** | +0.005 (4/5) |

- Leave-one-group-out: every removal lowers mean AP. Missing −0.078 is the only large loss; the others
  cost 0.0025-0.007 (information overlaps, e.g. monthly means contain level and change).
- Groups alone: monthly 0.405, missing 0.404, level 0.305, change 0.302, variability 0.287.
- Pruning 10 features with |ρ| > 0.95: −0.016 (0/5) → redundant-looking features are kept.
- Linear model on engineered features: 0.342-0.345 (vs 0.293 on the raw sequence) → non-linearity matters.
- 2016-only features: 0.349 (−0.19) → the model needs a multi-year history.

**Decision.** Keep all 89 features (pre-defined rule: remove a group only if dropping it does not lower
mean AP and improves at least 3/5 folds; none qualified). Hypotheses: H1 and H4 supported; H2 only a
small late gain via interactions; H3 holds for single statistics only.

**tsfresh.** See D13.

## D5 (resolved) · Spike capping → none

Zheng et al.'s mean+2σ cap rewrites 3.9% of readings across 94% of customers and costs −0.0085 AP (0/5
folds). A robust cap (10× the customer's 95th percentile; 0.012% of readings) is neutral (−0.002, 2/5).
No capping is applied. Spikes are harmless on log scale and for tree splits.

## D12 · Reliance on missingness

**Evidence.** Missingness alone: AP 0.404; removing it from the full set: −0.078. Single-feature
LightGBM: longest interior gap 0.257, interior share 0.187, pre-2016 missing share 0.183. The theft
rate rises from 6.6% (≤10% of 2014-15 days missing) to 14.4% (50-90% missing).

**Interpretation.** Either tampered meters stop reporting (behavioural, transferable) or records were
removed around inspections (artefact, not transferable). The data cannot distinguish them.

**Decision.** Keep missingness features (they are available at prediction time). Carry a
**behaviour-only variant** (no missing group; CV AP 0.463) to the final evaluation as a sensitivity
analysis, and document the dependence as a key limitation.

---

## D13 · Automatic feature extraction (tsfresh)

**Question.** Engineered-feature gains plateaued (the last four groups added ≤ 0.008 AP each). Do automatically
extracted time-series features add information?

**Experiment.** tsfresh 0.21 `EfficientFCParameters` on weekly means of log1p consumption (148 weeks,
interior gaps interpolated): 777 features per customer, 658 kept after dropping mostly-empty/constant
columns, no supervised tsfresh selection (it would leak unless re-run inside each fold). Extraction: 7 min
on 12 cores. Same LightGBM probe and folds (`experiments/tsfresh_features.py`).

**Results.** tsfresh alone: AP 0.426 (−0.115 vs the 89 engineered features, 0/5 folds better).
Engineered + tsfresh (747 features): −0.005 (1/5 folds better).

**Decision.** Do not use tsfresh. It is worse alone (its weekly inputs carry no explicit missingness
pattern) and adds nothing on top of the engineered set while multiplying feature count by 8. The question
"do automatically learned representations add to engineered features?" is answered instead by the
sequence networks and the hybrid model (D18).

---

## D14 · Traditional model family and tuning

**Question.** Which traditional learner should represent "engineered features + classical ML", and
does tuning change the answer?

**Experiments.** Six families on the 89 selected features, untuned, same folds
(`experiments/traditional_ml.py models`), then learning curves (10–100% of each training fold) and a
40-trial random search for LightGBM (`curves`, `tune`). Notebook 05.

| model | AP | P@100 | P@500 | train AP | fit s/fold | predict ms/1k | vs LightGBM |
|---|---|---|---|---|---|---|---|
| LightGBM | **0.5413 ± 0.019** | 0.902 | 0.570 | 0.949 | 4.6 | 5.2 | - |
| XGBoost | 0.5306 ± 0.015 | 0.876 | 0.561 | 0.925 | 5.3 | 3.2 | −0.011 (0/5) |
| HistGradientBoosting | 0.5264 ± 0.014 | 0.866 | 0.556 | 0.945 | 8.8 | 17.3 | −0.015 (0/5) |
| Random forest | 0.4355 ± 0.016 | 0.768 | 0.482 | 0.963 | 13.0 | 26.5 | −0.106 (0/5) |
| Extra trees | 0.4197 ± 0.016 | 0.736 | 0.475 | 0.912 | 2.2 | 27.7 | −0.122 (0/5) |
| Logistic regression (C=0.1) | 0.3447 ± 0.014 | 0.604 | 0.425 | 0.357 | 1.4 | 20.3 | −0.197 (0/5) |

Logistic regression is insensitive to C (0.342 / 0.345 / 0.346 for C = 0.01 / 0.1 / 1).

Learning curves (mean validation AP at 10 / 25 / 50 / 75 / 100% of a training fold):
LightGBM 0.389 / 0.441 / 0.487 / 0.521 / 0.541 (still rising, training AP ≈ 0.95–1.0: variance-limited);
logistic regression 0.304 / 0.324 / 0.336 / 0.342 / 0.345 (train ≈ validation: bias-limited).

Tuning: best of 40 trials AP 0.5450 vs default 0.5413 → +0.0037, better on 3/5 folds, SD of the
fold difference 0.005; median trial 0.5286. The tuned model (1,395 trees, 99 leaves) fits 4.5x and
scores 5x slower.

**Decision.** LightGBM with the default configuration is the traditional representative. The tuning
gain is within noise and selection-biased (maximum of 40 estimates on the same folds), so the simpler,
faster configuration is kept. The learning curve says more labelled data would help more than tuning.

## D15 · Class imbalance (traditional models)

**Question.** Does correcting the 8.5% / 91.5% imbalance improve ranking quality?

**Experiments.** All corrections applied to training folds only (resamplers inside an imblearn
pipeline; validation folds never resampled), same folds, AP and P@K (`traditional_ml.py imbalance`).

| treatment | LightGBM AP | vs none | Logistic regression AP | vs none |
|---|---|---|---|---|
| none | **0.5413** | - | **0.3447** | - |
| class weights (balanced) | 0.5245 | −0.017 (0/5) | 0.3282 | −0.017 (0/5) |
| sqrt(n_neg/n_pos) weight | 0.5342 | −0.007 (0/5) | - | - |
| random oversampling | 0.5306 | −0.011 (0/5) | - | - |
| SMOTE | 0.4978 | −0.044 (0/5) | 0.2747 | −0.070 (0/5) |
| random undersampling | 0.4653 | −0.076 (0/5) | 0.3206 | −0.024 (0/5) |

**Decision.** No imbalance correction. Every treatment lowers AP on every fold. With ~2,460 thieves per
training fold the minority class is not scarce; ranking metrics are invariant to the prior shift that
re-weighting induces, while SMOTE synthesises implausible customers (interpolated missingness and level
patterns) and undersampling throws away 90% of the normal customers. The imbalance is handled where it
matters for the business, in the explicit choice of an inspection threshold (stage 6).

---

## D16 · Sequence representation for neural networks

**Question.** How should the raw daily series be presented to a network: imputation of gaps, mask,
normalisation, spike capping, resolution? Does order in time matter at all?

**Set-up.** Base 1-D CNN held fixed (3 blocks of two conv-BN-ReLU layers, 32/64/128 channels, kernel 7,
max-pool 4, segment head pooling to 8 time segments; BCE; AdamW 1e-3; early stopping on the AP of a 10%
inner split of the training fold). Scalers fitted on training-fold customers only.
`experiments/dl_experiments.py` phases A and G, notebook 06. Paired deltas vs the base (A1) or vs the
kernel-3 CNN (B3) for G runs.

| run | representation | AP | Δ (folds better) |
|---|---|---|---|
| A1 | log1p, linear interpolation of interior gaps, edge gaps = training mean, **missing mask**, global scaling | 0.5715 ± 0.014 | - |
| A2 | same, **no mask** | 0.4730 | −0.099 (0/5) |
| A3 | **per-customer** scaling | 0.5265 | −0.045 (0/5) |
| A4 | local-median (31 days) imputation | 0.5673 | −0.004 (2/5) |
| A10 | constant fill (training mean) + mask | 0.5663 ± 0.028 | −0.005 (2/5) |
| A5 | zero fill + mask (contrast) | 0.5884 | +0.017 (5/5) |
| A6 | robust spike cap (10 × q95) | 0.5676 | −0.004 (2/5) |
| A9 | weekly means (148 steps) | 0.5203 | −0.051 (0/5) |
| A7 | days randomly shuffled per customer (control) | 0.2738 | −0.298 (0/5) |
| G3 | kernel 3 + local median | 0.5951 | −0.001 (2/5) vs B3 |
| G2 | kernel 3 + constant fill | 0.5805 ± 0.026 | −0.016 (0/5) vs B3 |
| G1 | kernel 3 + zero fill (contrast) | 0.6029 | +0.007 (3/5) vs B3 |

**Findings.** (1) Order in time carries most of the signal: shuffling the days removes 0.30 AP,
leaving less than the linear baseline, so the CNN learns temporal patterns, not a distribution.
(2) The missingness mask is worth 0.10 AP (consistent with D12). (3) Global scaling beats per-customer
scaling by 0.045: the absolute level is informative (H5 confirmed for networks). (4) Daily resolution
beats weekly by 0.05. (5) Capping does not help (consistent with D5). (6) Among imputations, linear
and local-median are equivalent; a constant fill is worse and less stable. Zero fill is the best
single variant (+0.017 with kernel 7, +0.007 / 3 of 5 folds with kernel 3): it turns every gap into a
sharp step down to 0 kWh in the value channel, which emphasises the gap boundaries that the mask already
encodes.

**Decision.** Linear interpolation + missing mask + global log1p scaling at daily resolution, no capping.
Zero fill is **not** used although it scores slightly higher: the project rule is that missing readings
are never treated as zero consumption, and with kernel 3 its advantage is small and inconsistent
(3/5 folds). The cost of the rule is therefore at most ~0.007 AP in CV.

## D17 · CNN architecture

**Experiments.** One change at a time from the base (phase B), same representation and folds.

| run | change | params | AP | Δ vs base |
|---|---|---|---|---|
| A1 | base: 3 blocks, kernel 7, 32-64-128, max pool, segment head | 290k | 0.5715 | - |
| B1 | 2 blocks | 84k | 0.5450 | −0.027 (0/5) |
| B2 | 4 blocks | 520k | 0.5492 ± 0.034 | −0.022 (0/5) |
| B3 | **kernel 3** | 163k | **0.5963 ± 0.012** | **+0.025 (5/5)** |
| B4 | kernel 15 | 544k | 0.5388 | −0.033 (0/5) |
| B5 | average pooling | 290k | 0.5502 | −0.021 (0/5) |
| B6 | 2x channels | 1.0M | 0.5702 | −0.001 (2/5) |
| A8 | position-free head (global avg + max pool) | 241k | 0.5455 | −0.026 (0/5) |

**Findings.** Short kernels and max pooling, i.e. detectors of sharp local events (steps, gap edges,
spikes), work best; long kernels smooth them away. The segment head, which keeps *where* in the
34 months a pattern occurs, beats a position-free head by 0.026: timing matters (the 2016 regime change,
late level shifts). Depth and width beyond the base add parameters and instability, not accuracy.

**Decision.** CNN with kernel 3 (B3; 163k parameters, ~50 s per fold on an RTX 4050).

## D17b · Recurrent networks (LSTM vs GRU)

**Experiments.** One- and two-layer LSTM/GRU (last output concatenated with the mean of all outputs,
then an MLP head). Weekly means (148 steps; value + missing-fraction channels) by default, because
1,035 recurrent steps are slow and hard to train; daily variants as a check. Phase C used the CNN's
training budget (40 epochs); the first LSTM was still improving at epoch 35-39 with training AP ≈
validation AP ≈ 0.33 (under-fitted), so phase R repeated the main configurations with 200 epochs,
lr 3e-3 and patience 20.

| model | steps | budget | params | AP | P@100 | fit s/fold |
|---|---|---|---|---|---|---|
| LSTM 64 | weekly | 40 ep | 26k | 0.3199 | 0.62 | 34 |
| GRU 64 | weekly | 40 ep | 22k | 0.4101 | 0.74 | 32 |
| LSTM 128 x2 | weekly | 40 ep | 216k | 0.3710 | 0.70 | 42 |
| GRU 128 x2 | weekly | 40 ep | 166k | 0.4389 | 0.81 | 34 |
| bi-GRU 64 | weekly | 40 ep | 43k | 0.3959 ± 0.044 | 0.73 | 36 |
| GRU 64 | daily | 40 ep | 22k | 0.3693 | 0.69 | 60 |
| LSTM 64 | daily | 40 ep | 26k | 0.2982 | 0.52 | 51 |
| LSTM 64 | weekly | long | 26k | 0.3861 | 0.74 | 64 |
| GRU 64 | weekly | long | 22k | 0.4358 | 0.81 | 42 |
| LSTM 128 x2 | weekly | long | 216k | 0.3975 ± 0.050 | 0.74 | 49 |
| GRU 128 x2 | weekly | long | 166k | 0.4334 | 0.82 | 49 |
| GRU 64 | daily | long | 22k | 0.4403 ± 0.052 | 0.81 | 77 |

Paired: GRU beats LSTM by +0.050 (5/5 folds, 1 layer, long budget) and +0.036 (3/5, 2 layers); the
longer budget adds +0.066 (5/5) for the LSTM and +0.026 (4/5) for the GRU; daily vs weekly GRU (long)
+0.005 (3/5) with twice the fold spread. The CNN (B3) beats the best recurrent model by +0.156 (5/5).

**Findings.** GRUs train faster and reach better optima than LSTMs here (fewer gates, easier
optimisation on short noisy series). Even with a 5x budget, recurrent models plateau at AP ≈ 0.44,
far below the CNN. The likely reason: the signal is made of local events (gap edges, abrupt steps,
spikes) at known positions in a fixed calendar, which convolution + max pooling + a positional head
capture directly, while a recurrent state has to carry them across hundreds of steps.

**Decision.** Recurrent networks are not used in the final model. GRU is the better recurrent cell.

## D18 · Hybrid wide-and-deep model

**Question.** Is the information in the raw sequence complementary to the 89 engineered features?

**Experiments.** Phase D: CNN branch of B3 (same representation) + MLP on the 89 features
(median-imputed, quantile→normal, fitted per training fold), concatenated before a joint head; ablations
with one branch switched off. Late fusion: probability average of separately trained LightGBM and CNN
out-of-fold predictions (`experiments/select_final.py blend`).

| model | AP | vs CNN (B3) |
|---|---|---|
| D3 sequence branch only | 0.5963 | 0.000 (identical to B3, sanity check) |
| D2 feature branch only (MLP) | 0.4201 | −0.176 (0/5) |
| D1 both branches, trained jointly | 0.5948 | −0.001 (3/5) |
| LightGBM on the features (M_lightgbm) | 0.5413 | −0.055 |
| **0.5 × LightGBM + 0.5 × CNN (late fusion)** | **0.6274 ± 0.015** | **+0.031 (5/5)**; +0.086 (5/5) vs LightGBM |

Other blend weights on the CNN: 0.25 → 0.6025, 0.4 → 0.6216, 0.6 → 0.6282, 0.75 → 0.6233.

**Findings.** The information *is* complementary, but joint training does not exploit it: inside one
network the feature MLP is weak (0.42 vs 0.54 for LightGBM on the same features) and the CNN dominates
the shared head. Averaging two strong, differently built models gains 0.03–0.09 AP on every fold. Weights
0.5 and 0.6 are within 0.001; equal weights are kept rather than a weight fitted to these folds.

**Decision.** The jointly trained hybrid is not used. The late-fusion blend is the leading candidate
for the final model (confirmed in D21).

## D19 · Autoencoder anomaly detection

**Experiments.** Convolutional autoencoder (stride-2 encoder, transposed-conv decoder) trained on the
normal customers of each training fold only, masked reconstruction MSE (missing days excluded from the
loss); anomaly score = reconstruction error. Labels used only for evaluation.

| run | input | AP | P@100 |
|---|---|---|---|
| E1 | weekly, global scaling | 0.1891 ± 0.013 | 0.41 |
| E2 | daily, global scaling | 0.1646 | 0.38 |
| E3 | weekly, per-customer scaling | 0.1120 | 0.18 |

**Findings.** Unsupervised scores are 2.2x better than random (prevalence 0.085) but no better than the
single "mean consumption" rule (0.192) and far below any supervised model. Many normal customers have
unusual profiles and many thieves look ordinary, so "unusual" is a weak proxy for "theft" here. Removing
the level (per-customer scaling) makes the score almost useless, again showing the level is the main
thing an unsupervised model notices.

**Decision.** Not used in the final model. Useful only where labels are unavailable.

## D20 · Class imbalance for neural networks

**Experiments.** Best CNN (B3 ≡ D3) with plain BCE vs weighted BCE (n_neg/n_pos ≈ 10.7), square-root
weight (3.3), focal loss (γ = 2, α = 0.5) and a class-balanced sampler (oversampling); training folds
only.

| loss / sampling | AP | Δ vs BCE (folds better) |
|---|---|---|
| BCE | **0.5963** | - |
| weighted BCE | 0.5723 | −0.024 (1/5) |
| square-root weighted BCE | 0.5857 | −0.011 (2/5) |
| focal loss | 0.5986 | +0.002 (3/5) |
| oversampling | 0.5715 | −0.025 (1/5) |

**Findings.** Re-weighting and oversampling hurt, as for the traditional models (D15). Focal loss is
indistinguishable from BCE: the SD of its per-fold differences from BCE (0.023)
is ten times the mean gain.

**Decision.** Plain BCE.

## D17c · CNN tuning and seed robustness

**Experiments.** Random search, 12 configurations around the kernel-3 CNN (learning rate, weight decay,
batch size, dropout, head dropout, kernel 3/5, channel widths, number of head segments), same folds
(phase T). A first search drew kernels from {5, 7, 11}, which excluded the kernel phase B had just
shown to be best; it was stopped after 6 trials and discarded. Because the winner is the maximum of 12
noisy estimates, the best configuration and the untuned CNN were both re-trained with two further seeds
(weight initialisation, batch order and inner early-stopping split all change; phase S).

**Results.** Ten of 12 trials were worse than the untuned CNN (0.495–0.568 for most). Best trial T06
(lr 5e-4, weight decay 1e-5, batch 128, dropout 0.2, head dropout 0.5, kernel 3, channels 48-96-192,
16 head segments; 413k parameters): AP 0.6241 vs 0.5963, +0.028 (4/5 folds). Seed check:

| config | seed 42 | seed 43 | seed 44 | mean |
|---|---|---|---|---|
| untuned CNN (B3) | 0.5963 | 0.5968 | 0.5903 | 0.5944 |
| tuned CNN (T06) | 0.6241 | 0.6281 | 0.6213 | **0.6245** |

T06 beats B3 in 14 of 15 seed × fold pairs (+0.030 on average); seed-to-seed spread of a configuration's
mean AP is ≈ 0.003. The two good trials share a finer positional head (16 segments; every 4-segment trial
was poor), consistent with D17's finding that *when* a pattern occurs matters.

**Decision.** Use the T06 configuration. Averaging the three seeds' predictions adds a further
+0.035 (AP 0.6594, 5/5 folds), i.e. single networks carry substantial variance.

## D21 · Final model

**Candidates (5-fold CV on the 36,016 training customers):**

| model | AP | AUC | P@100 | P@500 | R@500 |
|---|---|---|---|---|---|
| LightGBM, 89 engineered features | 0.5413 ± 0.019 | 0.867 | 0.902 | 0.570 | 0.463 |
| CNN, raw sequence (untuned, 1 seed) | 0.5963 ± 0.012 | 0.884 | 0.932 | 0.616 | 0.501 |
| CNN tuned, 1 seed | 0.6241 ± 0.018 | 0.892 | 0.944 | 0.647 | 0.527 |
| CNN tuned, mean of 3 seeds | 0.6594 ± 0.018 | 0.907 | 0.964 | 0.681 | 0.554 |
| 0.5 LightGBM + 0.5 CNN (untuned) | 0.6274 ± 0.015 | 0.898 | 0.950 | 0.646 | 0.526 |
| **equal-weight mean of LightGBM + 3 tuned CNNs** | **0.6727 ± 0.019** | **0.914** | **0.976** | **0.688** | **0.559** |

Blend weight on the CNN average: 0.5 → 0.6609, 0.6 → 0.6687, 0.7 → 0.6724, 0.75 → 0.6727, 0.8 → 0.6723.
The pre-specified rule "equal weight per model" (0.25 each) sits on this flat optimum, so no weight is fitted
to the folds. The final blend beats the CNN ensemble alone by +0.013 on all 5 folds (SD 0.003) and
LightGBM alone by +0.131.

**Decision.** Final model = equal-weight mean of the probabilities of LightGBM (default configuration,
D14) and three seeds of the tuned CNN (D17c), each refitted on all training customers
(`experiments/final_models.py`, CNNs with early stopping on a 10% inner split), assembled with
`experiments/assemble_final.py` into `models/final/` (7.1 MB: LightGBM text model, three PyTorch state
dicts, `pipeline.json` with sequence-scaler statistics, feature list, weights and thresholds; no pickles).

The extra complexity is justified: the simplest strong model (LightGBM) is 0.13 AP worse, and the
blend scores 1,000 customers in well under a second on a CPU. The two halves are also complementary in a
way that matters for explanation: LightGBM gives per-feature TreeSHAP reasons, the CNN gives
time-localised attributions.

**Caveats.** Many choices (representation, architecture, tuning, seed averaging, blending) were made on
the same five folds, so the CV estimate of the final model is optimistic. The locked test set measures
it once (stage 7).

## D22 · Operating threshold (inspection budget)

**Question.** Above which score should a customer be recommended for inspection?

**Evidence.** Pooled out-of-fold scores of the final blend (36,016 training customers, 8.53% thieves;
`experiments/results/operating_points_S_blend_M_lightgbm__DL_ENS_cnn_tuned_3seeds_w0.75.csv`):

| inspect top | threshold | precision | recall | thieves per 500 inspections (random: 43) |
|---|---|---|---|---|
| 1% | 0.844 | 0.989 | 0.116 | 494 |
| 2% | 0.697 | 0.943 | 0.221 | 472 |
| 5% | 0.353 | 0.785 | 0.460 | 392 |
| 7.7% (F1-optimal) | **0.209** | 0.656 | 0.591 | 328 |
| 10% | 0.145 | 0.561 | 0.658 | 281 |
| 20% | 0.055 | 0.346 | 0.812 | 173 |

The F1-optimal point is stable across folds: budget 6.9–8.1%, threshold 0.18–0.24, F1 0.61–0.65.

**Decision.** Recommend inspection when score ≥ **0.209** (≈ 7.7% of customers, about 490 inspections
per 6,356 customers, OOF precision 0.66 / recall 0.59). Customers with score ≥ **0.697** (the top 2%,
OOF precision 0.94) are flagged as *high priority*. Without real inspection costs and recovery values,
F1 is a neutral trade-off between wasted inspections and missed thieves; the table above lets a utility
choose another budget. The OOF scores come from fold models while the final model is refitted on all
training data, so the flagged share on the test set is checked against the 7.7% target in stage 7.

## D23 · Locked test evaluation (single run)

**Procedure.** The final pipeline was frozen in commit `5be5350` and the evaluation script in
`bf0dda6` before its only run (2026-12-12 21:33). `experiments/evaluate_test.py` scored the 6,356
held-out customers (542 thieves) with the final pipeline and each family's representative refitted on
all training customers, stored scores and metrics in `experiments/results/test/`, and refuses to run
again. Notebook 07 reads the stored scores. The saved pipeline reproduces the mean of its separately
saved components to 1e-16.

**Results (test set).**

| model | test AP (95% bootstrap CI) | CV AP | AUC | P@100 | P@500 | R@500 |
|---|---|---|---|---|---|---|
| **Final: LightGBM + 3 tuned CNNs** | **0.679 (0.646-0.716)** | 0.673 | 0.920 | 0.95 | 0.642 | 0.592 |
| CNN tuned, 3 seeds | 0.656 (0.620-0.694) | 0.659 | 0.910 | 0.93 | 0.644 | 0.594 |
| CNN tuned, 1 seed | 0.612 (0.576-0.652) | 0.624 | 0.889 | 0.90 | 0.618 | 0.570 |
| Hybrid wide-and-deep | 0.607 (0.569-0.647) | 0.595 | 0.889 | 0.91 | 0.598 | 0.552 |
| CNN untuned | 0.595 (0.558-0.634) | 0.596 | 0.880 | 0.93 | 0.592 | 0.546 |
| LightGBM | 0.536 (0.498-0.577) | 0.541 | 0.868 | 0.85 | 0.542 | 0.500 |
| XGBoost | 0.526 (0.489-0.566) | 0.531 | 0.863 | 0.85 | 0.540 | 0.498 |
| GRU | 0.472 (0.434-0.513) | 0.436 | 0.831 | 0.79 | 0.492 | 0.454 |
| LightGBM, behaviour-only | 0.467 (0.430-0.510) | 0.463 | 0.844 | 0.75 | 0.496 | 0.458 |
| LSTM | 0.442 (0.407-0.484) | 0.397 | 0.803 | 0.84 | 0.460 | 0.424 |
| Random forest | 0.440 (0.404-0.484) | 0.435 | 0.835 | 0.73 | 0.454 | 0.419 |
| Logistic regression, features | 0.350 (0.315-0.392) | 0.345 | 0.796 | 0.66 | 0.390 | 0.360 |
| Logistic regression, raw sequence | 0.312 (0.276-0.352) | 0.293 | 0.749 | 0.59 | 0.364 | 0.336 |
| Autoencoder | 0.193 (0.170-0.223) | 0.189 | 0.682 | 0.42 | 0.244 | 0.225 |
| Rule: mean consumption | 0.190 (0.166-0.220) | 0.192 | 0.670 | 0.35 | 0.242 | 0.223 |

Paired bootstrap: final − CNN ensemble +0.023 (+0.012 to +0.036); final − LightGBM +0.143
(+0.114 to +0.172).

Decision rule fixed in D22: score ≥ 0.209 flags 413 customers (6.5%; OOF target 7.7%), TP 298, FP 115,
FN 244, TN 5,699 → precision 0.72, recall 0.55, F1 0.624 (best possible F1 on test: 0.627).
High-priority tier (≥ 0.697): 123 flagged, precision 0.943. 500 inspections find 321 thieves (random
43, LightGBM 271).

**Findings beyond the headline.** (1) CV estimates held: no measurable optimism from selecting on the
same folds. (2) Scores rank well but are not calibrated (mid-range scores understate the theft rate by
about half), so the app shows a risk score and threshold-based decisions. (3) Missingness: dropping it
costs LightGBM 0.069 AP, but the final model still reaches AP 0.617 on customers with ≤ 5% missing
days. (4) Top-scored thieves and top-scored normal customers share a "long gap, then higher use"
shape consistent with post-inspection meter replacement; missed thieves have steady, ordinary-looking
consumption. (5) Explanations: TreeSHAP mass is spread over monthly levels, missingness and change,
with non-monotonic missingness effects; CNN attributions concentrate on 2016 consumption.

**Disclosure.** Nothing that affects predictions was changed after the test run. Afterwards only the
occlusion reference used for explanations ("missing" → "ordinary observed consumption") and figure
layouts were revised.

## D24 · Deployment

**Question.** How should the selected model be served, and what may the demo show?

**Decisions.**
- **App = the saved pipeline.** `app/streamlit_app.py` loads `models/final/` through `src/pipeline.py`;
  it has no preprocessing or prediction code of its own. Uploaded CSVs pass through
  `read_customer_table`, which keeps only date columns, so an SGCC-style `FLAG` column can never reach
  the model. A test runs the whole app (`streamlit.testing`) and checks that the displayed score equals
  the pipeline's score.
- **Risk classes from D22:** *High priority* (≥ 0.697, top 2%), *Inspect* (≥ 0.209, about 7.7%), *Low*.
  The value is called a risk score, not a probability, because the test set showed it is not calibrated
  (D23).
- **Explanations:** TreeSHAP for the LightGBM component; for the CNN component, occlusion averaged over
  the three seeds (30-day windows replaced by ordinary observed consumption).
- **Demo data:** 300 held-out test customers (theft over-represented at 30% so both classes can be
  explored), drawn only after the single test run (`scripts/make_demo.py`); the app states that scores
  are retrospective, not real-time monitoring. It is the only customer data in the repository (1.5 MB,
  a subset of the public SGCC release).
- **Platform: Streamlit Community Cloud** (`app/requirements.txt`, CPU-only PyTorch). The pipeline is
  7 MB and needs no GPU. Hugging Face Spaces (Streamlit SDK) is the fallback if memory limits are hit.
