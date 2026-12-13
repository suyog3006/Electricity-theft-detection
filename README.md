# Electricity Theft Detection from Smart-Meter Data

Ranking 42,372 State Grid Corporation of China (SGCC) customers by theft risk from 34 months of daily
meter readings. The work compares engineered features with classical ML, sequence networks and hybrid
models under one cross-validation protocol, then measures the selected model once on a locked test set.

**Result on the locked test set (6,356 customers, 542 theft-labelled):** average precision **0.679**
(95% CI 0.646–0.716), ROC-AUC 0.920. Inspecting the 500 highest-scored customers finds **321 thieves,
compared with about 43 for random inspection (7.5×)** and 271 for the best traditional model.

![Thieves found by inspection budget](reports/figures/07_gain_curve.png)

| | |
|---|---|
| **Final model** | Equal-weight average of LightGBM on 89 engineered features and three seeds of a tuned 1-D CNN on the raw daily sequence |
| **Decision rule** | Inspect if the score is at least 0.209 (about 7.7% of customers). High priority from 0.697 (top 2%). Both were set on training data before the test |
| **Test, at the rule** | 413 flagged · precision 0.72 · recall 0.55 · F1 0.62 · high-priority precision 0.94 |
| **Live app** | **[electricity-theft-detection-j7a5yxpjefzpaslhrwtqjg.streamlit.app](https://electricity-theft-detection-j7a5yxpjefzpaslhrwtqjg.streamlit.app)** (Streamlit Community Cloud). Locally: `streamlit run app/streamlit_app.py` |
| **Decision log** | [DECISIONS.md](DECISIONS.md): every choice, with its question, evidence, alternatives and result |

---

## Contents
1. [Problem statement](#problem-statement)
2. [Dataset](#dataset)
3. [Project architecture](#project-architecture)
4. [Methodology](#methodology)
5. [EDA findings](#eda-findings)
6. [Feature engineering and ablations](#feature-engineering-and-ablations)
7. [Traditional ML comparison](#traditional-ml-comparison)
8. [Deep learning: representation and architectures](#deep-learning-representation-and-architectures)
9. [Model comparison](#model-comparison)
10. [Why this final model](#why-this-final-model)
11. [Test-set results](#test-set-results)
12. [Interpretability](#interpretability)
13. [Decision highlights](#decision-highlights)
14. [Limitations](#limitations)
15. [Running the project](#running-the-project)
16. [Deployment](#deployment)
17. [Post-test changes (disclosure)](#post-test-changes-disclosure)
18. [Portfolio summary](#portfolio-summary)

---

## Problem statement

Non-technical losses, mainly electricity theft through meter tampering or bypassing, cost utilities a
large share of their revenue. Inspections are expensive, so the practical question is:
***given a fixed inspection budget, which customers should be inspected first?***

That question makes this a **ranking problem under class imbalance** (8.5% of customers are labelled as
thieves). The metrics follow from it. The primary metric is average precision (area under the
precision–recall curve). The operational metrics are precision and recall among the top *K* customers.
Accuracy is not used, because predicting "normal" for everyone is already 91.5% accurate. The model's
output is a **risk score to prioritise inspections**, not proof of theft.

## Dataset

**SGCC electricity theft dataset** (Zheng et al., "Wide and Deep Convolutional Neural Networks for
Electricity-Theft Detection to Secure Smart Grids", *IEEE Trans. Industrial Informatics* 14(4), 2018).
It is downloaded from the authors' original release,
[henryRDlab/ElectricityTheftDetection](https://github.com/henryRDlab/ElectricityTheftDetection), pinned to
commit `8db682e` with SHA-256 checksums (`scripts/download_data.py`). The raw data is not stored in Git.

| | |
|---|---|
| Customers | 42,372 (3,615 theft-labelled, 8.53%) |
| Readings | daily kWh, 2014-01-01 to 2016-10-31 (1,035 days; 2016-09-18 is absent from the file and added as missing) |
| Labels | `FLAG` = 1 if an inspection found theft. Customers who were never caught are labelled 0 |
| Identifier | `CONS_NO`. Used only for splitting and display, **never as a feature** |
| Missing | 25.7% of readings (72% before the first reading, 27.5% interior gaps) |

**Split.** A stratified 15% **test set (6,356 customers, 542 thieves)** was locked before any
exploration. It can only be loaded through an explicit flag, and it was scored once. The 36,016 training
customers are divided into 5 fixed stratified folds. All model choices were made on these folds.

## Project architecture

```
├── data/                     raw + derived data (git-ignored; created by scripts/download_data.py)
├── notebooks/                01_cleaning · 02_eda · 03_baselines · 04_features · 05_traditional_ml
│   └── py/                   · 06_deep_learning · 07_evaluation  (sources: notebooks/py/*.py)
├── src/
│   ├── data.py               loading, calendar repair, locked split, folds
│   ├── preprocessing.py      shared cleaning helpers
│   ├── features.py           89 engineered features (level, change, dependence, missingness, ...)
│   ├── train.py, evaluate.py CV runner, paired comparisons, metrics (AP, P@K, R@K)
│   ├── pipeline.py           deployable pipeline: LightGBM + CNN components, threshold, save/load
│   ├── viz.py                chart style
│   └── deep_learning/
│       ├── datasets.py       sequence representation (mask, imputation, scaling) and feature transformer
│       ├── models.py         1-D CNN, LSTM/GRU, hybrid wide-and-deep, autoencoder
│       ├── training.py       training loop, inner-split early stopping, CV for networks
│       └── evaluation.py     integrated gradients, saliency, occlusion
├── experiments/              reproducible experiment scripts + results/ (CV logs, OOF summaries, test outputs)
├── models/final/             the deployed pipeline (LightGBM text model, 3 PyTorch state dicts, pipeline.json)
├── app/                      Streamlit app, demo customers, model card, app requirements
├── reports/figures/          all figures used in notebooks and this README
├── tests/                    51 tests (pytest)
└── DECISIONS.md              decision log
```

```mermaid
flowchart LR
    A[daily kWh<br/>1,035 days, NaN = missing] --> B[89 engineered features]
    A --> C[log1p value + missing-mask channels<br/>linear interpolation of gaps, global scaling]
    B --> D[LightGBM]
    C --> E[1-D CNN × 3 seeds]
    D --> F[mean of 4 probabilities]
    E --> F
    F --> G{score ≥ 0.209?}
    G -->|yes| H[inspect<br/>≥ 0.697: high priority]
    G -->|no| I[no action]
```

All preprocessing lives in the saved pipeline (`src/pipeline.py`). The app and the tests call that
code and nothing else. Model files contain no pickles: a LightGBM text model, PyTorch `state_dict`s loaded
with `weights_only=True`, and JSON for scaler statistics, feature lists, weights and thresholds.

## Methodology

- **Leakage control.** The test split was locked before the EDA. Learned preprocessing (scalers,
  imputers, quantile transforms, resampling) is fitted inside training folds only. Networks stop early on
  a 10% inner split of the training fold, never on the validation fold. Validation and test data are
  never resampled.
- **Paired comparisons.** Every model uses the same 5 folds. A change is judged by its mean per-fold
  difference and the number of folds it improves (for example "+0.025, 5/5"). This matters because the
  fold-to-fold SD of AP (0.01–0.02) is larger than many of the effects being tested.
- **Missing readings are never read as zero consumption.** Tree models keep NaN. Networks receive
  interpolated values plus an explicit mask. Zero fill was tested only as a contrast and was rejected on
  principle (D16).
- **One-at-a-time experiments.** For representation, architecture, imbalance and tuning, each run
  changes one factor relative to a fixed base. Random seeds are recorded, and the best tuned CNN was
  re-trained with two further seeds to separate a real gain from a lucky draw.
- **Compute.** Traditional models were trained on a 12-core laptop CPU and networks on a laptop RTX 4050
  (6 GB). A CNN configuration takes 4–8 minutes for 5 folds. Recurrent nets on 1,035 daily steps were slow
  and hard to train, so weekly inputs were the default for them, with daily runs as a check (D17b).

## EDA findings

Training customers only, notebooks 01–02.

![Missing-data regime change](reports/figures/01_missing_by_date.png)

- **Missingness is structured, not random.** Coverage jumps on 1 Jan 2016: about 40% of customers miss
  a given day before that date and about 2% after it. Before 2016, theft-labelled customers miss more days
  (median 21% vs 9% of days). The longest interior gap alone ranks thieves better than chance (AP 0.12 vs
  a prevalence of 0.085).
- **Thieves consume more, not less.** Their median is 8.8 kWh/day vs 5.5 kWh/day. Mean consumption is
  the strongest single statistic (AP 0.19).
- **Their consumption rises over time.** Relative to their own mean, theft-labelled consumption goes
  0.82 → 0.92 → 1.19 from 2014 to 2016; for normal customers it goes 1.00 → 0.93 → 1.05. Upward level
  shifts are the strongest temporal signal. One plausible reason is **label timing**: after an inspection
  the meter is fixed and recorded consumption goes up. Inspection dates are not available, so this
  remains a caveat and is not corrected for (see [Limitations](#limitations)).
- **Weekly patterns and zero readings carry almost no signal on their own.** Extreme spikes (up to
  800,000 kWh/day) are recording errors. On the log scale they are harmless, and capping them did not help
  (D5).

![Consumption shape over time](reports/figures/02_shape_over_time.png)

## Feature engineering and ablations

Eight EDA-motivated groups make **89 features**: level (10), change and trend breaks (11), dependence /
autocorrelation (6), missingness (9), variability (8), seasonality (4), zeros (7) and monthly means
(34). All are computed on observed readings only. The probe model was untuned LightGBM on the same folds
(D11).

| step | CV AP | paired Δ |
|---|---|---|
| level | 0.305 | – |
| + change | 0.366 | +0.061 (5/5) |
| + dependence | 0.402 | +0.036 (5/5) |
| + **missingness** | 0.527 | **+0.125 (5/5)** |
| + variability, seasonal, zeros, monthly | **0.541** | +0.014 together |

- **Leave-one-group-out:** every removal lowers AP. Missingness is the only large loss (−0.078). The
  other groups overlap.
- **Linear model on the same features:** 0.345. The interactions matter, and the trees capture them.
- **Using 2016 features only:** 0.349 (−0.19). The model needs the multi-year history.
- **Automatic features (tsfresh, 658 features):** 0.426 alone, and −0.005 when added to the engineered
  set. Not used (D13).
- **Behaviour-only variant** (no missingness group): 0.463. It is carried to the test set as a
  sensitivity check (D12).

## Traditional ML comparison

Untuned, on the 89 features, same folds (D14–D15, notebook 05).

| model | CV AP | P@100 | P@500 | train AP | fit s/fold |
|---|---|---|---|---|---|
| **LightGBM** | **0.541 ± 0.019** | 0.90 | 0.57 | 0.95 | 4.6 |
| XGBoost | 0.531 | 0.88 | 0.56 | 0.93 | 5.3 |
| HistGradientBoosting | 0.526 | 0.87 | 0.56 | 0.95 | 8.8 |
| Random forest | 0.436 | 0.77 | 0.48 | 0.96 | 13.0 |
| Extra trees | 0.420 | 0.74 | 0.48 | 0.91 | 2.2 |
| Logistic regression | 0.345 | 0.60 | 0.43 | 0.36 | 1.4 |
| *Baseline: logistic regression on raw daily values* | *0.293* | *0.61* | *0.36* | | |
| *Baseline: mean-consumption rule* | *0.192* | *0.44* | *0.25* | | |

- **Tuning.** A 40-trial random search for LightGBM gained +0.004 (3/5 folds). That is within noise and
  selection-biased, so the default configuration is kept. Learning curves are still rising: more
  labelled data would help more than tuning.
- **Imbalance.** Class weights, square-root weights, random oversampling, SMOTE and undersampling all
  lowered AP **on every fold** (−0.007 to −0.076). Ranking metrics do not benefit from re-weighting, and
  SMOTE creates implausible customers. Imbalance is handled instead through the choice of inspection
  threshold.

## Deep learning: representation and architectures

Notebook 06 and `experiments/dl_experiments.py`. A base 1-D CNN was held fixed while one input or
architecture choice changed at a time.

**Input representation (D16).** The final representation is log1p(kWh) with linear interpolation of
interior gaps, edge gaps set to the training mean, a **binary missing-reading mask as a second channel**,
global (training-fold) scaling, daily resolution and no capping.

| change from base (AP 0.572) | Δ AP |
|---|---|
| remove the mask channel | **−0.099 (0/5)** |
| per-customer instead of global scaling | −0.045 (0/5) |
| weekly instead of daily | −0.051 (0/5) |
| shuffle the days (control) | **−0.298** (0.274: worse than linear regression) |
| local-median imputation / constant fill / spike cap | −0.004 / −0.005 / −0.004 |
| zero fill (contrast only) | +0.017 with kernel 7, +0.007 (3/5) with kernel 3. **Rejected**: missing ≠ zero |

So the order in time carries most of the signal, the missingness pattern is worth about 0.10 AP, and
absolute level matters.

**Architectures investigated.**

| family | best variant | CV AP | finding |
|---|---|---|---|
| **1-D CNN** | kernel 3, max pooling, 16-segment positional head, tuned | **0.624** (3 seeds averaged: **0.659**) | short kernels detect sharp local events (steps, gap edges); *where* in the calendar they occur matters (positional head beats global pooling by +0.026) |
| GRU | 64 units, weekly, long budget | 0.436 | better than LSTM by +0.05 (5/5). Even with a 5× budget, recurrent nets plateau about 0.16 below the CNN |
| LSTM | 2×128, weekly, long budget | 0.398 | under-fitted on the standard budget; still unstable across folds |
| Hybrid wide-and-deep | CNN branch + MLP on the 89 features, trained jointly | 0.595 | no gain over the CNN alone: the feature MLP (0.42) is much weaker than LightGBM on the same features (0.54) |
| Late fusion | average of separately trained LightGBM and CNN | 0.627 | the information *is* complementary, but only fusing two strong models exploits it |
| Autoencoder | trained on normal customers, reconstruction error | 0.189 | "unusual" ≠ "theft" here; no better than the mean-consumption rule |

**Imbalance for networks (D20).** Weighted BCE −0.024, oversampling −0.025, focal loss +0.002 (noise).
Plain BCE is used.

**Tuning (D17c).** A 12-trial random search over learning rate, weight decay, batch size, dropout, kernel,
widths and head segments was run. The best trial (+0.028) was checked with two more seeds and beat the
untuned CNN in 14 of 15 seed × fold pairs.

## Model comparison

All models, same 5 folds, training customers only. Saved in
`experiments/results/model_comparison_cv.csv`.

![Model comparison, cross-validation](reports/figures/06_model_comparison.png)

| model | CV AP | AUC | P@100 | P@500 | params | fit s/fold* |
|---|---|---|---|---|---|---|
| **LightGBM + 3 tuned CNNs (final)** | **0.673 ± 0.019** | **0.914** | **0.98** | **0.69** | 1.24 M + trees | 279 |
| CNN tuned, 3 seeds | 0.659 | 0.907 | 0.96 | 0.68 | 1.24 M | 274 |
| CNN tuned, 1 seed | 0.624 | 0.892 | 0.94 | 0.65 | 413 k | 92 |
| CNN untuned | 0.596 | 0.884 | 0.93 | 0.62 | 163 k | 52 |
| Hybrid wide-and-deep | 0.595 | 0.883 | 0.93 | 0.61 | 187 k | 52 |
| LightGBM | 0.541 | 0.867 | 0.90 | 0.57 | trees | 5 |
| XGBoost | 0.531 | 0.864 | 0.88 | 0.56 | trees | 5 |
| GRU | 0.436 | 0.812 | 0.81 | 0.49 | 22 k | 42 |
| Random forest | 0.436 | 0.835 | 0.77 | 0.48 | trees | 13 |
| LSTM | 0.398 | 0.795 | 0.74 | 0.46 | 216 k | 49 |
| Logistic regression (features) | 0.345 | 0.799 | 0.60 | 0.43 | 89 | 1 |
| Logistic regression (raw sequence) | 0.293 | 0.717 | 0.61 | 0.36 | 1,035 | 7 |
| Mean-consumption rule | 0.192 | 0.655 | 0.44 | 0.25 | 0 | 0 |
| Autoencoder | 0.189 | 0.663 | 0.41 | 0.25 | 38 k | 22 |

\*Networks on an RTX 4050, trees on CPU. Scoring 1,000 customers with the final model takes well under
a second on a CPU.

## Why this final model

The project's rule was to prefer the simpler model unless a more complex one gives a *meaningful and
consistent* improvement. The evidence for each step up in complexity:

1. **The CNN over LightGBM.** The untuned CNN beats LightGBM by +0.055 AP on the same customers, and it
   does so from the raw sequence. The shuffle control shows it learns temporal structure that the 89
   hand-made features summarise only partly.
2. **Tuning and three seeds.** Tuning added +0.030 (14/15 seed × fold pairs). Averaging three seeds
   added a further +0.035 (5/5): single networks carry real variance.
3. **Adding LightGBM to the CNNs.** Adding it lifts AP by +0.013 on **all 5 folds** (SD 0.003). On
   the test set the difference is +0.023 (paired 95% CI +0.012 to +0.036). It also brings per-feature
   TreeSHAP explanations, which the networks cannot give.
4. **No fitted weights.** Each of the 4 models gets an equal weight. That pre-specified rule sits on a flat
   optimum (CNN share 0.6–0.8 all within 0.004), so no weight was fitted to the folds.
5. **What was rejected and why.** The tuned LightGBM gain was within noise. The joint hybrid gave no
   gain. Recurrent nets were 0.16 AP below even the untuned CNN. The autoencoder was no better than a rule. tsfresh
   added nothing. Zero fill was rejected on principle.

The cost is 7 MB of model files and PyTorch as a dependency. It runs on a CPU, which fits Streamlit
Community Cloud. The simplest strong alternative, LightGBM alone, is **0.14 AP worse on the test set**
(321 vs 271 thieves in 500 inspections). That gap justifies the extra complexity.

## Test-set results

Single run, 2026-12-12, of the pipeline frozen in commit `5be5350`. The script (`experiments/evaluate_test.py`)
was committed before it ran, and it refuses to run a second time. Notebook 07 reads the stored scores.

![Test results vs CV](reports/figures/07_test_models.png)

| model | test AP (95% bootstrap CI) | CV AP | AUC | P@100 | P@500 | R@500 |
|---|---|---|---|---|---|---|
| **Final: LightGBM + 3 tuned CNNs** | **0.679 (0.646–0.716)** | 0.673 | 0.920 | 0.95 | 0.642 | 0.592 |
| CNN tuned, 3 seeds | 0.656 (0.620–0.694) | 0.659 | 0.910 | 0.93 | 0.644 | 0.594 |
| Hybrid wide-and-deep | 0.607 (0.569–0.647) | 0.595 | 0.889 | 0.91 | 0.598 | 0.552 |
| LightGBM | 0.536 (0.498–0.577) | 0.541 | 0.868 | 0.85 | 0.542 | 0.500 |
| LightGBM, behaviour-only | 0.467 (0.430–0.510) | 0.463 | 0.844 | 0.75 | 0.496 | 0.458 |
| GRU | 0.472 (0.434–0.513) | 0.436 | 0.831 | 0.79 | 0.492 | 0.454 |
| Random forest | 0.440 (0.404–0.484) | 0.435 | 0.835 | 0.73 | 0.454 | 0.419 |
| Logistic regression, features | 0.350 (0.315–0.392) | 0.345 | 0.796 | 0.66 | 0.390 | 0.360 |
| Mean-consumption rule | 0.190 (0.166–0.220) | 0.192 | 0.670 | 0.35 | 0.242 | 0.223 |

All 15 models are in `experiments/results/test/metrics.csv`. For every model except the LSTM, the CV
estimate lies inside the test interval, and the ranking of model families is unchanged. The many choices
made on the same folds did not measurably inflate the estimates.

**At the pre-set threshold (0.209).**

| | predicted theft | predicted normal |
|---|---|---|
| **theft-labelled** | 298 (TP) | 244 (FN) |
| **normal-labelled** | 115 (FP) | 5,699 (TN) |

Precision 0.72, recall 0.55, F1 0.624. The best F1 achievable on this test set is 0.627, so the
threshold transferred well. The rule flagged 6.5% of customers against a target of 7.7%. The refitted
model scores slightly more conservatively than the fold models. **High priority (≥ 0.697):**
123 flagged, of which 94.3% are thieves.

**In business terms.** These are test-set counts: 6,356 customers, 8.5% of them theft-labelled, so 500
inspections cover 7.9% of customers.

| inspections | thieves found (final) | LightGBM | random | share of all thieves |
|---|---|---|---|---|
| 100 | 95 | 85 | 9 | 18% |
| 500 | **321** | 271 | 43 | 59% |
| 1,000 | 432 | – | 85 | 80% |

At the decision rule, 72% of flagged customers are labelled thieves, and 244 of the 542 thieves (45%)
are missed.

**Where it works and where it doesn't** (notebook 07):
- **By consumption level.** AP is 0.32 in the lowest-use quarter, where only 2.5% are thieves, and 0.79
  in the highest-use quarter.
- **By missingness.** AP is 0.62 on almost complete histories (≤5% missing), 0.77–0.83 at 5–50% missing,
  and 0.60 above 50% missing. Precision at the threshold is 0.70–0.75 in every missingness segment.
- **Missingness reliance.** Removing the missingness features costs LightGBM 0.069 test AP. The final
  model still reaches 0.617 on near-complete histories, where LightGBM reaches 0.403. The sequence
  networks recover much of the signal from consumption patterns alone.
- **Calibration.** Scores rank well but are **not calibrated probabilities**. Mid-range scores understate
  the observed theft rate by about half: customers scored 0.2–0.3 were thieves 48% of the time. The app
  therefore shows a *risk score* and a threshold-based class, not a probability.

## Interpretability

These are explanations of *the model*. They show which inputs moved a score. They are not causal claims
about customers.

![SHAP for LightGBM](reports/figures/07_shap_lightgbm.png)

- **LightGBM (TreeSHAP).** Attribution is spread across monthly levels (26% of mean |SHAP|), missingness
  (25%), change (15%) and variability (12%). Effects are often **non-monotonic**:
  - one to four separate gaps raise the score, while five or more scattered gaps (typical of the
    pre-2016 recording regime) lower it;
  - gaps of a week to a few months raise the score;
  - high peak readings and large upward level shifts raise the score.
- **CNNs (integrated gradients, saliency, occlusion).** About two-thirds of the attribution mass is on
  the consumption channel and one-third on the missing-reading channel. Attributions for thieves separate
  from those for normal customers mainly in **2016**, especially the final months: high recent
  consumption relative to earlier years pushes towards "theft". Occlusion agrees. It replaces 30 days with
  ordinary, fully recorded consumption: doing this to 2016 periods lowers thieves' scores, while doing it
  to early-2014 periods raises them.

![CNN attributions over time](reports/figures/07_cnn_attributions.png)

- **Errors.** The highest-scored thieves and the highest-scored *normal* customers look alike. Many show
  a long gap in 2014–2015 followed by clearly higher consumption, a shape consistent with a meter being
  replaced after an inspection. Some false positives may be undetected thieves. Others show that part of
  the learned signal may be post-inspection behaviour. Missed thieves have steady, ordinary-looking
  consumption with few gaps: from these readings alone they cannot be told apart from normal customers.

![Example customers](reports/figures/07_error_examples.png)

## Decision highlights

From [DECISIONS.md](DECISIONS.md) (D0–D23):

| # | decision | evidence |
|---|---|---|
| D2 | Keep all customers, including the 2,114 all-zero or missing ones | no true duplicates across customers; removing them would make the evaluation easier than real use |
| D3 | Lock a 15% stratified test set before EDA; use 5 folds of about the same size | per-fold P@K is directly comparable to test P@K |
| D4 | Never read missing as zero; trees keep NaN, networks get interpolation plus a mask | imputation benchmark on 1.5 M transplanted gaps; zero fill was the worst imputer |
| D9 | AP plus P@K/R@K, paired per-fold comparisons; no accuracy | 91.5% accuracy for a constant predictor; fold SD larger than many effects |
| D11 | Keep all 89 features | the pre-registered removal rule was met by no group |
| D12 | Keep missingness features, but report a behaviour-only variant | worth 0.08 AP; tampering vs record-keeping cannot be separated |
| D13 | No tsfresh | worse alone, no gain on top |
| D14–15 | Untuned LightGBM, no imbalance correction | tuning gain within noise; every correction worse on every fold |
| D16 | Mask channel, global scaling, daily, no zero fill | mask +0.10, shuffle −0.30, zero fill rejected at a cost of ≤0.007 |
| D17 | Kernel-3 CNN with positional head; recurrent nets not used | +0.025 (5/5); GRU/LSTM plateau at 0.44 |
| D18 | Late fusion instead of the joint hybrid | joint +0.00, fused +0.031 (5/5) |
| D21 | Equal-weight LightGBM + 3 tuned CNN seeds | +0.013 over the CNN ensemble on all folds; +0.13 over LightGBM |
| D22 | Threshold 0.209 (F1-optimal, about 7.7% inspected) and 0.697 high priority | stable across folds (0.18–0.24) |
| D23 | Single test run; results and disclosure | see above |

## Limitations

- **Label timing.** Labels come from past inspections without dates. If metering was corrected after
  detection, part of what the model learned (a gap, then higher consumption) is a *consequence* of
  inspection. That signal would not exist before an inspection in live use, so live performance could be
  lower than the test-set numbers.
- **Missingness.** Gaps in the record carry about a quarter of the signal. They may reflect tampering, or
  the way this utility kept records in 2014–2015, including a regime change on 1 Jan 2016. Applying the
  model to another utility or period needs re-validation.
- **Noisy negatives.** "Normal" means "not caught". Some false positives may be real thieves, so measured
  precision is a lower bound in that respect.
- **Scores are not calibrated probabilities.** They are fit for ranking and thresholds, not for
  expected-loss calculations without recalibration.
- **No cost data.** The threshold uses F1 as a neutral trade-off. A utility with known inspection costs
  and recovery values should choose its own point from the operating-point table (D22).
- **Thieves with ordinary-looking consumption** (steady, no gaps) are largely undetectable from daily kWh
  alone.
- **Selection on shared folds.** Many choices were made on the same 5 folds. The test set shows little
  optimism, but it was used once and its CI is about ±0.035.
- **Historical demo.** The app scores past consumption (2014–2016). It is not real-time monitoring.

## Running the project

Python 3.11. Tested on Windows 11 with CUDA 12.6; the app and tests also run on CPU.

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt                       # install the PyTorch build for your platform first if needed
python scripts/download_data.py                       # SGCC data -> data/raw/data.csv (52 MB download)
python -m pytest -q                                   # 51 tests
streamlit run app/streamlit_app.py                    # the app (uses models/final + app/demo)
```

**Reproducing the analysis.** Each script documents its usage in its header. Results are appended to
`experiments/results/`.

| step | command |
|---|---|
| notebooks (execute from `notebooks/py/*.py`) | `python scripts/build_notebooks.py 01 02 ...` or `--all` |
| feature ablations (D11) | `python experiments/feature_ablation.py` |
| traditional ML, learning curves, imbalance, tuning (D14–15) | `python experiments/traditional_ml.py models curves imbalance tune` |
| tsfresh comparison (D13) | `python experiments/tsfresh_features.py` |
| deep learning phases A–G, R, S, T (D16–D20, D17c) | `python experiments/dl_experiments.py <phases> [--best RUN] [--runs RUN ...]` |
| blends, thresholds (D18, D21–22) | `python experiments/select_final.py blend/average/threshold ...` |
| refit the final components on all training customers | `python experiments/final_models.py <experiment> ...` |
| assemble `models/final/` | `python experiments/assemble_final.py` |
| locked test evaluation (runs once only) | `python experiments/evaluate_test.py` |
| demo sample and app model card | `python scripts/make_demo.py --n 300` · `python scripts/make_model_card.py` |

Seeds: split and folds 42. Networks use seed 42 + fold index, plus seeds 43 and 44 for the seed check
and the final ensemble. Exact results on GPU can differ in the last digits between runs because of
non-deterministic cuDNN kernels.

**Tests** (`tests/`) cover:
- data loading and the locked split;
- feature generation, including that missing values are not treated as zero;
- sequence construction (mask, imputation, scaling fitted on training folds);
- serialisation of the pipeline (LightGBM and CNN components, feature transformer);
- prediction consistency (batch vs single customer, reload);
- the final model being the mean of its components;
- CSV upload parsing;
- an end-to-end run of the Streamlit app with `streamlit.testing`.

## Deployment

The app (`app/streamlit_app.py`) loads the exact saved pipeline from `models/final/` and contains no
preprocessing or prediction logic of its own. It offers:
- a choice between 300 bundled held-out customers (theft cases over-represented for the demo) and a
  user-uploaded CSV, with a downloadable example file;
- the risk score and risk class (High priority / Inspect / Low);
- a consumption chart with gaps marked;
- consumption-behaviour indicators;
- the main reasons for the score: TreeSHAP for LightGBM, and occlusion averaged over the three CNNs;
- a plain-language explanation of what the score means, with the locked test results.

**Streamlit Community Cloud.** Create a new app from this repository, with branch `main`, main file
`app/streamlit_app.py` and Python 3.11. The platform installs `app/requirements.txt`, which pulls the
CPU-only PyTorch build. The model files (7 MB) and the demo sample (1.5 MB) are in the repository.
**Live app: [electricity-theft-detection-j7a5yxpjefzpaslhrwtqjg.streamlit.app](https://electricity-theft-detection-j7a5yxpjefzpaslhrwtqjg.streamlit.app)**, deployed from `main` with Python 3.11. It
redeploys automatically on every push. On the free tier the app sleeps after a period without visitors, and
the first visit afterwards takes about a minute to wake it.

The bundled demo file `app/demo/customers.parquet` holds 300 customers from the public SGCC dataset,
drawn from the test set after the final evaluation. It is the only customer data in the repository.

## Post-test changes (disclosure)

After the single test run, nothing that affects any prediction was changed: no model, feature,
preprocessing step, weight or threshold. The following changed afterwards:
- the **occlusion reference** used for CNN explanations. It now replaces a window with ordinary observed
  consumption at the training mean, instead of marking it missing. Marking it missing had mixed the
  explanation with the effect of a gap;
- figure layouts;
- the app (risk classes, test summary, CSV example);
- the README and notebook 07 text, including renaming the notebook to `07_evaluation`.

## Portfolio summary

**Electricity theft detection on 42,372 SGCC smart-meter customers (Python, LightGBM, PyTorch,
Streamlit).** I built a leakage-safe pipeline, locking a test set before EDA and fitting all learned
preprocessing inside CV folds. Under one paired 5-fold protocol I compared six classical learners on 89
engineered features with 1-D CNNs, GRU/LSTM, a wide-and-deep hybrid and an autoencoder.

Controlled ablations showed three things:
- the temporal order of readings carries most of the signal (shuffling the days costs 0.30 AP);
- an explicit missing-reading mask is worth 0.10 AP;
- a tuned 1-D CNN on raw daily data beats gradient boosting on engineered features by 0.08 AP.

The final model averages LightGBM with three CNN seeds. On a single locked test run it reached
**PR-AUC 0.68 (vs 0.54 for LightGBM)**: **321 thieves in 500 inspections versus 43 at random**, and 94%
precision in the high-priority tier. I added TreeSHAP and integrated-gradient/occlusion explanations, a
calibration and segment analysis, and a documented decision log. The work ships as a tested Streamlit
app that loads the exact serialised pipeline.

## References

- Zheng, Z., Yang, Y., Niu, X., Dai, H.-N., Zhou, Y. (2018). Wide and Deep Convolutional Neural Networks
  for Electricity-Theft Detection to Secure Smart Grids. *IEEE Transactions on Industrial Informatics*
  14(4), 1606–1615.
- Sundararajan, M., Taly, A., Yan, Q. (2017). Axiomatic Attribution for Deep Networks (integrated
  gradients). *ICML*.
- Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for
  trees (TreeSHAP). *Nature Machine Intelligence* 2, 56–67.
