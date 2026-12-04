# Classification results (Imran)

**Task:** predict **success / fail** for robot episodes the model has never seen.
**Code:** `src/classify.py` (final model), `scripts/compare_classifiers.py` (comparison), notebooks `imran_classic_models.ipynb`, `imran_augmentation.ipynb`, `imran_sim_grasp_features.ipynb`.

## 1. Final model and why

Nested cross-validation on the **40 real training episodes** (22 features; the 8 hold-out episodes are never used). Outer loop: repeated stratified 5-fold (×6); inner loop: 5-fold, choosing how many features to keep and the model's main setting. The inner loop keeps the reported score honest: choosing settings on the same data you score on would inflate it. Source: `results/classifier_comparison.csv`.

| Model | Accuracy | ROC AUC | Brier (lower = better) |
|---|---|---|---|
| Always "success" (baseline) | 0.575 | 0.50 | 0.244 |
| Logistic regression | 0.65 ± 0.14 | 0.71 | 0.235 |
| Random forest | 0.71 ± 0.13 | 0.75 | 0.207 |
| **SVM, RBF kernel (final)** | **0.75 ± 0.15** | **0.79** | **0.199** |

**Chosen: SVM (RBF).** Best on accuracy, ranking (AUC) **and** probability quality (Brier). The last one matters because the score metric uses `success_prob`.

The final model is the whole procedure that was scored: fill missing values with the median → standardise → keep the *k* most informative features → SVM, with *k* ∈ {3, 5, 8, all} and *C* ∈ {0.3, 1, 3} chosen by inner 5-fold CV when it is trained.

The ± is large because 40 episodes is very little data: one fold of 8 episodes moves accuracy by 12.5% per mistake.

## 2. Demo-day safety

- **Missing values** (e.g. an episode where the hand never closes) are filled inside the model. Before, one NaN crashed `predict()`, and `train_models.py` silently dropped incomplete episodes.
- **Missing feature columns** (a feature that only exists for one environment) are added as empty and filled, so `predict()` still runs.
- **One model per environment:** with a `domain` column (`real` / `sim`), a separate model is trained per domain and each episode is routed to its own. Unknown domains fall back to the largest model.
- **Version check:** the saved model records its scikit-learn version and warns on a mismatch. `classify.describe()` lists each saved model's training size, class balance, chosen settings and inner-CV accuracy.

## 3. What we learned along the way

**Features** (`imran_classic_models.ipynb`, earlier 16-feature version): the grasp/carry features (`grip_hold_mean`, `sh_r_at_grasp`, `carry_err_max`) were the 3 most important by permutation importance, and lifted logistic regression from 0.62 to 0.72.

**Caution: drift with recording order.** On the real data, early episodes fail far more often than late ones (42% vs 71% success). The **episode number alone** predicts the outcome with ~0.70 accuracy, and after removing the time trend the grasp/carry features no longer separate the classes clearly. Part of what any model learns here is therefore "early vs late in the recording session" rather than the physical cause of tipping. That would not transfer to data recorded at another time. The sim data shows a similar setup change (red cube in episodes 1–24, green from 25), in successes and fails alike.

**Augmentation** (`imran_augmentation.ipynb`): realistic augmented copies are label-safe (features move by a median 0.11 sd vs a 0.63 sd success/fail gap) but **do not improve accuracy** (logistic regression and SVM get worse, random forest +0.02–0.04 within noise). The copies are near-duplicates at the feature level. **The final model uses no augmentation.**

**Sim grasp quality** (`imran_sim_grasp_features.ipynb`): `thumb_hold` and `fingers_on_object` explain the sim **bad-grasp** failure type (a simple rule catches 5 of 6 bad grasps and 1 of 13 successes, confirmed in the videos), but do not raise overall sim accuracy. They are used for explanation and scoring, not as tuned classifier inputs.

## 4. Hold-out (test set)

The 8 real hold-out episodes are kept for the final check. **Disclosure:** during an end-to-end pipeline test on Dec 4, `demo.py` was run once on the hold-out folder with this model: **4 of 8 correct (50%)**. With 8 episodes that is within the uncertainty of the CV estimate (0.75 ± 0.15). Nothing was changed because of it, and it will not be used to tune anything.

## 5. Still to do

- **Sim model:** waiting for the sim-format loader (it adds the `domain` column). Then `python scripts/compare_classifiers.py` reports real and sim separately, and `train_models.py` trains both.
- **Final hold-out evaluation** at the practice demo (Dec 12), with the final feature set.
