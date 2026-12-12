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
