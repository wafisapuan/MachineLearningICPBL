# Classification Results (Imran)

**Task:** Predict whether a robot episode will be classified as **success** or **fail**.

**Code and experiments:**
- `src/classify.py`
- `scripts/compare_classifiers.py`
- `scripts/train_models.py`
- `imran_classic_models.ipynb`
- `imran_augmentation.ipynb`
- `imran_sim_grasp_features.ipynb`

## 1. Real-data final model and evaluation

Nested cross-validation was performed on the **40 real development episodes** using the real-data feature set. The 8 real holdout episodes were not used for model selection or tuning.

- Outer loop: repeated stratified 5-fold cross-validation (6 repetitions).
- Inner loop: 5-fold cross-validation to select the number of features and model hyperparameters.
- Source: `results/classifier_comparison.csv`.

Nested cross-validation separates model selection from performance evaluation. This reduces the risk of reporting overly optimistic results from choosing and evaluating settings on the same data.

| Model | Accuracy | ROC AUC | Brier score (lower is better) |
|---|---:|---:|---:|
| Always predict success (baseline) | 0.575 | 0.50 | 0.244 |
| Logistic regression | 0.65 ± 0.14 | 0.71 | 0.235 |
| Random forest | 0.71 ± 0.13 | 0.75 | 0.207 |
| **SVM (RBF kernel)** | **0.75 ± 0.15** | **0.79** | **0.199** |

**Selected model: SVM with an RBF kernel.**

It achieved the best reported accuracy, ROC AUC, and Brier score among the compared models. Brier score is particularly relevant because the project also uses predicted success probabilities (`success_prob`).

The evaluated model pipeline consists of:

1. Median imputation for missing feature values.
2. Feature standardisation.
3. Feature selection using the selected number of features.
4. SVM classification with an RBF kernel.

The inner cross-validation selects:

- Number of features: \(k \in \{3, 5, 8, \text{all}\}\)
- Regularisation parameter: \(C \in \{0.3, 1, 3\}\)

The reported accuracy variation is relatively large because the real development dataset contains only 40 episodes. In an outer fold containing 8 episodes, one incorrect prediction changes that fold's accuracy by 12.5 percentage points.

These results are cross-validation estimates, not final holdout performance.

## 2. Domain-aware classification

The project now supports two different data domains:

- **Real:** bottle pick-and-place task using the left arm, recorded at approximately 30 FPS.
- **Simulation:** red-cube pick-and-place task using the right arm, recorded at approximately 9.31–9.43 FPS.

The two domains have different column names, robot configurations, recording frequencies, and feature availability. Therefore, the original real-data feature pipeline cannot be applied directly to simulation data.

The data loader and feature extraction pipeline have been updated to:

- Load real and simulation episodes separately.
- Preserve domain-prefixed episode IDs, such as `real_000003` and `sim_000003`.
- Identify each episode's domain.
- Extract domain-specific features.
- Combine the results into a shared feature table while retaining the domain information.

The combined development feature table contains **75 episodes**:

| Domain | Success | Fail | Total |
|---|---:|---:|---:|
| Real | 23 | 17 | 40 |
| Simulation | 13 | 22 | 35 |
| **Total** | **36** | **39** | **75** |

Some features are only available in one domain. These appear as expected domain-specific missing values in the combined feature table; they should not be interpreted as ordinary missing measurements.

**Important:** The real-data SVM results in Section 1 must not be presented as simulation classification performance. Simulation classification requires its own domain-appropriate evaluation.

## 3. What we learned from experiments

### 3.1 Feature importance

In the earlier 16-feature real-data experiment (`imran_classic_models.ipynb`), grasp and carry-related features were among the most informative:

- `grip_hold_mean`
- `sh_r_at_grasp`
- `carry_err_max`

Permutation importance suggested that these features helped distinguish successful and failed episodes. However, their apparent importance must be interpreted carefully because recording-order drift is present in the dataset.

### 3.2 Recording-order drift

The real dataset has a noticeable relationship between recording order and outcome:

- Early episodes have a lower success rate than later episodes.
- Episode number alone predicts the outcome with approximately 0.70 accuracy.
- After accounting for the time trend, grasp/carry features no longer separate the classes as clearly.

This suggests that the model may learn some recording-session changes rather than only the physical causes of failure. Consequently, the model's performance may not generalise to episodes recorded under different conditions or at a different time.

The simulation dataset also contains a setup change: the object colour changes from red to green around episode 25. This change occurs in both success and failure episodes, so it should be considered as a possible source of domain variation rather than a direct success/failure indicator.

### 3.3 Data augmentation

Experiments in `imran_augmentation.ipynb` tested whether realistic augmented copies could improve classification.

The augmented samples were relatively close to their original episodes in feature space:

- Median feature movement: approximately 0.11 standard deviations.
- Observed success/failure feature gap: approximately 0.63 standard deviations.

However, augmentation did not produce a reliable improvement:

- Logistic regression and SVM performance decreased.
- Random forest improved by approximately 0.02–0.04, within experimental noise.

**Conclusion:** The selected real-data SVM does not use augmentation.

### 3.4 Simulation grasp-quality experiments

Experiments in `imran_sim_grasp_features.ipynb` investigated simulation-specific grasp quality.

The features `thumb_hold` and `fingers_on_object` helped explain the bad-grasp failure type:

- A simple rule identified 5 of 6 observed bad-grasp episodes.
- It also identified 1 of 13 successful episodes.
- The observations were checked against episode videos.

These features provide useful explanations of grasp-related failures, but they did not improve overall simulation classification accuracy. They should therefore be treated as exploratory explanatory or scoring features, not as proven general-purpose classifier inputs.

### 3.5 Simulation finger action-state gap

A separate exploratory analysis examined the difference between commanded finger actions and observed finger states around visually identified release events.

The mean gap across four fingers showed an AUC of approximately 0.75, while the index-finger gap showed an AUC of approximately 0.81.

These findings suggest a possible relationship between finger control behaviour and release outcomes. However, the dataset is small, and the release-window analysis involved visual event selection and testing multiple feature variants. The results should be treated as exploratory rather than definitive evidence of generalisation.

### 3.6 Simulation classifier comparison

Experiments in `imran_sim_classifier.ipynb` tested which model and features give a usable simulation classifier. The phase-based release window here is detected automatically (`detect_phases(df, "sim")`), not visually selected; with it, the 4-finger gap has a single-feature AUC of 0.71 (p = 0.042).

The simulation model currently trained by `train_models.py` (the real-data SVM procedure applied to the 11 whole-episode simulation features) is **no better than guessing**, and its out-of-fold probabilities are worse than random.

Out-of-fold results on the 35 simulation development episodes (5-fold × 3, tuning inside the training folds). "Always fail": accuracy 0.63, balanced accuracy 0.50, AUC 0.50, Brier 0.233.

| Features | Model | Balanced acc | AUC | Brier |
|---|---|---:|---:|---:|
| Current 11 whole-episode | SVM (current) | 0.49 | 0.57 | 0.236 |
| Current 11 whole-episode | Logistic regression | 0.30 | 0.24 | 0.289 |
| **Finger gap at release** | **Logistic regression** | **0.70** | **0.68** | 0.231 |
| Finger gap at release | Random forest | 0.68 | 0.66 | 0.221 |
| Finger gap at release | SVM (current) | 0.51 | 0.44 | 0.240 |
| Finger gap + `thumb_hold` | Random forest | 0.55 | 0.68 | 0.210 |
| All 14 features | Logistic regression | 0.55 | 0.55 | 0.262 |

- **Selected simulation model (used by `classify.py` since Dec 7, `DOMAIN_MODELS`):** strongly regularised logistic regression (balanced class weights, C chosen by inner CV on Brier score) on `fingers_gap_release`, the 4-finger commanded − actual gap, ±0.5 s around release. Permutation test (300 label shuffles): p = 0.023. Random forest is similar but harder to explain.
- **More features hurt** every model (14 features vs about 28 training episodes per fold).
- **What it catches:** bad grasps 5/6, spin-at-release 7/13; 3/13 successes are wrongly flagged. Spin failures remain the main source of error.
- **Probabilities are only modestly informative** (Brier 0.231 vs 0.233 for a constant guess). The simulation score should not rely too heavily on `success_prob`, so its sim weight was lowered from 0.50 to **0.40** (`src/metric.py`; reasoning in `metric.md`, section 4.2).

**Final per-domain check** (`scripts/compare_classifiers.py`, same nested CV as Section 1: repeated stratified 5-fold × 6, tuning inside the folds, on the official sim feature table that now includes `fingers_gap_release` and `thumb_hold`):

| Simulation model (35 episodes) | Features | Accuracy | Balanced acc | ROC AUC | Brier |
|---|---:|---:|---:|---:|---:|
| Always predict fail (baseline) | 0 | 0.63 | 0.50 | 0.50 | 0.233 |
| Logistic regression, all features | 13 | 0.60 ± 0.09 | 0.48 | 0.62 | 0.250 |
| Random forest, all features | 13 | 0.48 ± 0.15 | 0.42 | 0.44 | 0.286 |
| SVM (RBF), all features (previous sim model) | 13 | 0.59 ± 0.11 | 0.48 | 0.48 | 0.249 |
| **Simple logistic regression on `fingers_gap_release` (final)** | **1** | **0.68 ± 0.17** | **0.71** | **0.71** | 0.235 |

The final sim model is the only one clearly above guessing on accuracy, balanced accuracy and AUC. Its Brier score is about the same as a constant guess, so its probabilities rank episodes sensibly but are not sharp.

The real-data model is unchanged (Section 1). The two domains use different models because they fail for different reasons and carry different amounts of signal.

## 4. Holdout evaluation and disclosure

The project reserves 16 episodes for holdout evaluation:

- 8 real episodes: 4 success and 4 fail.
- 8 simulation episodes: 4 success and 4 fail.

The holdout data must remain separate from feature selection, model selection, and hyperparameter tuning.

**Real holdout disclosure:** On December 4, `demo.py` was run once on the real holdout folder as an end-to-end pipeline sanity test. The model predicted **4 out of 8 episodes correctly (50%)**.

This result is disclosed because the holdout data was accessed. It was not used to tune the model or change the feature set. Any future final evaluation must clearly distinguish this earlier sanity check from a new, formally reported evaluation.

**Second, smaller exposure:** on December 5, a quick demo test on a hand-picked folder accidentally included two holdout files (real episode 14 and simulation episode 14). Their predictions were printed but not scored against the labels, and nothing was changed because of them.

**Third exposure:** also on December 5, while testing the domain-aware pipeline (#14) on a flat folder, the demo was run on all 16 holdout episodes in a test copy. Predictions were printed with the labels visible, but no accuracy was computed and nothing was changed because of them.

### How the final holdout check is run (December 12, once)

On the final `main`, after `python scripts/build_features.py` and `python scripts/train_models.py`:

```
python scripts/evaluate_holdout.py --final
```

- It evaluates `data/holdout` only, and refuses to run on that folder without `--final`, so the holdout cannot be evaluated by accident.
- It reports, **separately for real and simulation**: accuracy, balanced accuracy, ROC AUC, Brier score, and how many successes and fails were caught or missed. For simulation fails it also shows the failure type from the team's video review.
- It writes `results/holdout_predictions.csv` and `results/holdout_summary.csv` and prints a markdown table to paste below.
- With 8 episodes per domain, one prediction moves accuracy by 12.5 percentage points, so the holdout is a sanity check of the cross-validation estimates (Sections 1 and 3.6), not a more precise number.

### Final holdout results (December 12)

Run on the final `main` (after #32) with the models trained on the 75 development episodes. Outputs: `results/holdout_predictions.csv`, `results/holdout_summary.csv`.

| Domain | Episodes | Accuracy | Balanced acc | ROC AUC | Brier | Success caught / missed | Fail caught / missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real | 8 (4 success / 4 fail) | 0.50 | 0.50 | 0.62 | 0.27 | 2 / 2 | 2 / 2 |
| Simulation | 8 (4 success / 4 fail) | 0.75 | 0.75 | 0.88 | 0.16 | 4 / 0 | 2 / 2 |
| All | 16 (8 / 8) | 0.62 | 0.62 | 0.72 | 0.22 | 6 / 2 | 4 / 4 |

**Simulation fails by type** (team video review): bad grasp 2 / 2 caught; spin at release 0 / 2 caught.

**Wrong predictions (6):**

| Episode | True | Predicted | success_prob | Cluster | Score |
|---|---|---|---:|---|---:|
| real_000014 | success | fail | 0.274 | Medium-speed, compact attempt | 26.0 |
| real_000036 | success | fail | 0.346 | Medium-speed, compact attempt | 29.6 |
| real_000015 | fail | success | 0.689 | Fast attempt | 76.4 |
| real_000018 | fail | success | 0.699 | Medium-speed, compact attempt | 77.1 |
| sim_000017 | fail (spin) | success | 0.556 | Normal grip and release | 70.2 |
| sim_000035 | fail (spin) | success | 0.563 | Normal grip and release | 63.7 |

**Interpretation**

- **Simulation** (0.75 accuracy, AUC 0.88) is in line with, or above, the cross-validation estimate (balanced accuracy 0.71). The errors are exactly the known limitation: both bad grasps were caught, both spins at release were missed, because the finger gap detects only about half of the spins (Section 3.6).
- **Real** (0.50 accuracy, AUC 0.62) is below the cross-validation estimate (0.75). With 8 episodes the uncertainty is very large (one prediction = 12.5 points), so this does not by itself show the model is useless, but the errors follow a pattern: the two fails that were caught (3, 5) are slow attempts, while the two missed fails (15, 18) are fast or medium-speed attempts that still failed, and the two missed successes are medium-speed attempts. The real model leans on attempt speed, which follows the recording order (later recordings are faster and succeed more; see `metric.md`, recording-order drift). Random cross-validation mixes early and late recordings and cannot see this, which is the most likely reason the estimate was too optimistic.
- The holdout files were the original real recordings; their features are identical when converted to the 2nd-dataset column format (checked for all 8), so the column format is not the cause.
- **No model, feature or weight in the submitted code was changed because of these results.** They are reported as the test result of the models trained on the 75 development episodes.

**Final refit (after this evaluation).** The holdout's job is to measure, and that is done. The submitted **classifiers** were then refit on all 91 labeled episodes (48 real, 43 simulation) with the same procedure (same models and features; the inner search chose the same settings again) (`build_features.py --final-refit`, `train_models.py --final-refit`). Clustering and the quality-score reference stay on the 75 development episodes, so their documented numbers do not change. All results reported in this file come from the models trained on 75 episodes; the refit models have no unseen data left to be measured on, so the demo-day test data is their test.

## 5. Limitations

1. **Small dataset:** Only 40 real and 35 simulation development episodes are available.
2. **Recording-order drift:** Outcome patterns may partly reflect changes during data collection.
3. **Domain differences:** Real and simulation episodes use different objects, arms, schemas, and recording frequencies.
4. **Feature availability:** Some features are domain-specific and cannot be directly shared.
5. **Limited simulation evidence:** Exploratory simulation findings need further validation.
6. **Holdout exposure:** The real holdout was accessed once for a pipeline sanity check, so this must be disclosed in the final report.

The current results do not establish that one classifier generalises across both real and simulation environments.

## 6. Remaining work

- ~~Switch the simulation model in `classify.py`~~: done (Dec 7, Section 3.6). Per-domain numbers are in `results/classifier_comparison.csv`.
- Agree with the score owner on how much weight the simulation `success_prob` should get (Section 3.6).
- Confirm that each episode is routed to the correct domain-specific model in the demo pipeline.
- Keep holdout episodes separate from all training and tuning.
- Conduct and document the final evaluation during the practice demo on December 12.
- Report limitations and avoid overstating performance, particularly for the small simulation dataset.