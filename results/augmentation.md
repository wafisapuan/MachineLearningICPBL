# Data Augmentation: What We Tried and Why the Final Models Don't Use It

*Experiment: Imran (`src/augment.py`, `notebooks/imran_augmentation.ipynb`) · Summary: Wafi · Status: final (Dec 11)*

**Short answer:** we built and tested data augmentation carefully. The augmented copies are realistic and safe, but training on them **does not improve accuracy** on episodes the model has not seen. The final classifiers are therefore trained on the original episodes only. Augmentation is still used in the project, but for a different purpose: to check that the pipeline is **robust** to the other arm and to sensor noise (section 5).

The task description asks us to "augment, enhance, or reduce the dataset **as you need**". Augmentation is one option; the choice has to be justified by evidence. This document gives that evidence.

---

## 1. What we built

`src/augment.py` makes slightly changed copies of a raw episode (works for both the real and the sim column format):

| Method | What it changes | Why it is safe |
|---|---|---|
| `jitter` | Small smooth sensor noise on the measured (state) channels | Noise size matched to the sensors' own noise, measured from the data (~0.3% of each joint's range), smoothed over 0.25 s. Commanded (action) values stay clean |
| `speed_change` | Whole motion 10% faster or slower | Sampling rate unchanged; the order of the phases is kept |
| `time_shift` | Trims up to 0.5 s of idle time at the start/end | Never cuts into the grasp → release part |
| `magnitude_scale` | Arm motion ±5% around its mean | Hand channels untouched (how far the fingers close is a clue) |
| `augment()` | Random combination of the above | Every copy is checked: same columns, finite values, timestamps increasing |

Rules: augment **only the training part** of each cross-validation fold; never augment validation, hold-out or demo data; keep the original episode id with every copy.

---

## 2. Are the copies realistic and safe?

A copy must still look like its original: a fail must not start to look like a success. We measured how far each feature moves between an episode and its copy, in standard deviations (sd) of that feature across the 40 real training episodes.

| | Median feature shift | Largest feature shift |
|---|---:|---:|
| Combined augmentation | **0.11 sd** | 0.42 sd |
| Gap between success and fail (for comparison) | **0.63 sd** | 0.88 sd |

A copy stays much closer to its original than to the other class, so the copies are safe.

**Design lesson:** a first version added independent per-frame noise at 1% of the joint range. That made the arm look like it was shaking and inflated `path_length` by 6.5 sd, enough to turn one kind of episode into another. Matching the noise to the measured sensor noise and smoothing it fixed this. Realistic augmentation needs to be measured, not guessed.

---

## 3. Does it improve accuracy?

Repeated stratified 5-fold cross-validation (×4) on the 40 real training episodes. In each fold, `k` augmented copies of every **training** episode were added; the model was then tested on the **original** validation episodes. `k = 0` = no augmentation.

| Model | k = 0 (none) | k = 2 | k = 5 | k = 10 |
|---|---:|---:|---:|---:|
| Logistic regression | 0.60 | 0.58 | 0.56 | 0.57 |
| Random forest | 0.69 | 0.72 | 0.71 | 0.73 |
| **SVM (RBF), our final real model** | **0.76** | 0.73 | 0.69 | 0.67 |

- **SVM** (the model we use): gets **worse** as more copies are added (worse in 11–12 of 20 folds at k ≥ 5).
- **Logistic regression:** slightly worse.
- **Random forest:** slightly better (+0.02 to +0.04), which is within the noise of 40 episodes, and still below the SVM without augmentation.

---

## 4. Why it doesn't help here

1. **Copies add no new information.** Our models use summary features (durations, speeds, joint changes at the release). Small realistic changes barely move those features, so the copies are near-duplicates of episodes the model already has. What we lack is **new kinds of attempts and failures**, and augmentation cannot create those.
2. **Near-duplicates make the SVM overfit.** More points that look the same make it fit the training episodes more tightly, which hurts on new episodes.
3. **Labels can become wrong if we push harder.** Bigger changes (e.g. much faster motion, a later release) could change whether an attempt *should* count as a success, so the label would no longer be trustworthy.

Other ideas we considered:

| Idea | Why it would not help the model |
|---|---|
| Mirrored copies (left ↔ right arm) | The pipeline converts every episode to its active arm, so a mirrored copy gives **identical** features |
| SMOTE (synthetic samples to balance success/fail) | The sim model already balances the classes (`class_weight="balanced"`) and uses one feature |
| Mixing real and sim episodes | Different robots, objects and failure causes; the model would mostly learn "real vs sim" |
| Feature-space augmentation (noise on `features.csv` rows, SMOTE, mixup) | Acts mainly as extra regularisation, which our models already tune (C chosen by cross-validation). Synthetic rows are built from the same training episodes, so they inherit the same recording-order bias ("fast = success") and cannot fix the real model's main weakness |

The same pattern appears across the project: with 35–40 episodes per environment, **simpler models with a few strong features** generalise best (the sim model uses one feature; extra features made every sim model worse; see `classification.md`).

The experiment was run on the real data, where augmentation was implemented first. The sim classifier uses a single feature (`fingers_gap_release`), which the copies barely change, so we did not expect a different result there.

---

## 5. Where augmentation *is* useful: robustness

Augmented copies are a good way to test whether the pipeline gives the same answer when the input changes in a way that should not matter:

| Check | Augmentation used | Result |
|---|---|---|
| **Other arm** (TA notice, Dec 8: test data may come from either arm) | Mirrored copies: left ↔ right columns swapped, roll/yaw joints flipped (`tests/test_mirror_arm.py`, Imran) | Same domain, same features, and through `demo.py` the **same prediction, cluster and score** as the original |
| **Sensor noise** | Jitter at the measured sensor-noise level | Features move by a median 0.11 sd, far less than the success/fail gap (0.63 sd) |

So augmentation is used where it matters most for unseen test data: checking **generalisation**, not adding training data.

---

## 6. Decision

- The final classifiers (real SVM, sim logistic regression) are trained on the **original episodes only**.
- `src/augment.py` stays in the repository, tested and documented, together with the experiment notebook.
- Augmentation is used to **test robustness** (mirrored and noisy copies), as part of the test suite.

**In one sentence:** we tested realistic augmentation with proper cross-validation; it did not improve accuracy because copies of the same 40 episodes add no new information, so the final models use the original data, and augmentation is used instead to check that the pipeline is robust to the other arm and to sensor noise.
