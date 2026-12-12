# Quality Score: Design and Justification

*Owner: Wafi · Status: **final (v3, Dec 10)**, implemented in `src/metric.py`. Weights are **frozen**: they were set on the training data only, before the score is run on the hold-out set (Dec 12).*

---

## 1. What the score measures

The score answers: **"How well did the robot perform the pick-and-place, on a scale from 0 to 100?"**

A **good attempt** is one where:
1. the object ends up **placed correctly** (the task goal), and
2. it gets there in a **controlled, stable way**, with a grasp and release that don't disturb the object.

So the score combines **outcome** (will it succeed?) with **quality** (how cleanly was it done?). Two successful episodes can get different scores: a clean, calm placement scores higher than one that succeeded but was unstable.

---

## 2. Why the score depends on the environment

The video analysis and the data show that real and sim **fail for different reasons**:

| | Real (bottle, left arm) | Sim (cube, right arm) |
|---|---|---|
| How it fails | Bottle **tips over at landing** | Cube **spins or tilts at release** (~58%), **bad grasp** (~31%), hits the box (~12%) |
| Cause | **Arm still moving** when letting go | **Fingers lag behind the "open" command** and push the cube; cube **pinched at the fingertips** |
| Features that work (p < 0.05) | 12 of 22 arm/timing features | **0 of 22**; only finger features work |

A single formula would measure the wrong thing in one of the two environments. Therefore the score uses the **same structure** in both (outcome + quality), but **different measurements** that match how each environment fails. The program recognizes the environment from the data itself (frame rate and which hand closes), since test files don't say which one they are.

---

## 3. Design principles

| Principle | Why |
|---|---|
| **Outcome first** | Placing the object correctly is the task's goal, so the predicted success probability has the largest weight. |
| **Only evidence-based terms** | Every quality term must separate successes from failures in our data **or** match a failure mechanism we saw in the videos. No term is added just because it sounds reasonable. |
| **Scaled within each environment** | Each term is converted to a **percentile** of that environment's training episodes (0 = worst seen, 1 = best seen). A 20-second sim episode is normal for sim but would look "slow" next to real data. Percentiles also aren't distorted by a few extreme episodes. |
| **Interpretable** | Every part of the score can be explained in one sentence, and the program reports which part lost the most points. |
| **Stable** | The ranking of episodes should not change much if the weights change a little (checked in section 6). |

---

## 4. The formula

**General form (both environments):**

```
score = 100 × ( w_success · success_prob  +  Σ w_term · term_percentile )
```

- `success_prob`: probability of success from the classifier of that environment (Imran's models), 0–1
- `term_percentile`: the episode's percentile for that quality feature among the **training** episodes of the same environment, flipped where "lower is better", 0–1
- weights add up to 1 per environment, so the score is always between 0 and 100

### 4.1 Real environment

Evidence: 40 real training episodes (23 success / 17 fail). AUC = how well the term alone separates successes from failures (0.5 = no better than chance).

| Term | Feature | Better when | Weight | Why it's here | Evidence |
|---|---|---|---|---|---|
| Success probability | real classifier output (tuned SVM) | higher | **0.50** | The task goal | AUC 0.79 (out-of-fold) |
| Release stability | `shoulder_settle_last1s`: shoulder pitch change in the last 1 s before release | lower | **0.25** | Videos: the bottle tips at landing when the arm is still moving. Also the only feature robust to the recording-order drift. | AUC 0.71, p = 0.027 |
| Efficiency | `duration`: total episode time | lower | **0.15** | Failed attempts are slower and more hesitant | AUC 0.73, p = 0.015 |
| Grip quality | `thumb_carry_mean`: thumb closure while carrying | lower | **0.10** | More thumb closure = "pinching" grip seen in failures | AUC 0.73, p = 0.015 |

### 4.2 Sim environment

Evidence: 35 sim training episodes (13 success / 22 fail); the 8 sim hold-out episodes are excluded.

| Term | Feature | Better when | Weight | Why it's here | Evidence |
|---|---|---|---|---|---|
| Success probability | sim classifier output (logistic regression on `fingers_gap_release`) | higher | **0.40** | The task goal | AUC 0.66 (out-of-fold) |
| Release smoothness | `fingers_gap_release`: mean (commanded − actual) position of the 4 fingers, ±0.5 s around release | higher (less lag) | **0.30** | Videos: the cube spins when the fingers lag behind the "open" command. This matches the official sim fail rule and the most common sim failure (~58%). | AUC 0.71, p = 0.042 (index finger alone: 0.77, p = 0.008) |
| Grasp quality | `thumb_hold`: mean thumb closure while holding (Imran, `src/grasp_features.py`) | lower | **0.30** | Videos: in bad grasps (~31% of sim failures) the cube is pinched at the fingertips and the thumb closes; in 12 of 13 successes the thumb stays open. | bad grasp vs success: AUC 0.90; success vs **all** fails: AUC 0.63, p = 0.20 |
| ~~Efficiency~~ | `duration` | n/a | **0 (removed)** | In sim, duration does **not** separate success/fail and points the wrong way (successes are slightly longer). Including it would reward the wrong behavior. | AUC 0.43, p = 0.53 |

**Recording-order drift.** In real, `duration` (ρ = −0.67) and `thumb_carry_mean` (ρ = −0.62) strongly follow the recording order, while `shoulder_settle_last1s` does not (ρ = 0.08). Later episodes succeed more often, so the efficiency and grip terms may partly reward "recorded late in the session". This is another reason release stability gets the largest quality weight.

**Why these weights?** Real has three quality signals that each add information, so outcome gets 0.50 and quality 0.50 spread over three terms, ordered by evidence and by how directly they match the video failure.

In sim, the classifier (Imran, #23) uses **only** the finger gap, so `success_prob` and the release-smoothness term measure the same thing (correlation 0.98). With the earlier weights (0.50 / 0.30 / 0.20) the finger gap decided ~80% of the sim score and grasp quality, our only signal for bad grasps (~31% of sim failures), only 20%. We compared four options on the 35 sim training episodes:

| Sim weights (success / release / grasp) | Finger-gap share | Score AUC | Success vs spin | Success vs bad grasp | Stability (worst) |
|---|---|---|---|---|---|
| 0.50 / 0.30 / 0.20 (earlier) | 80% | 0.70 | 0.62 | 0.85 | 0.98 |
| 0.30 / 0.40 / 0.30 | 70% | 0.72 | 0.62 | 0.91 | 0.98 |
| 0.60 / 0 / 0.40 (drop the duplicate term) | 60% | 0.69 | 0.58 | 0.95 | 0.94 |
| **0.40 / 0.30 / 0.30 (chosen)** | **70%** | **0.71** | **0.60** | **0.91** | **0.96** |

The overall differences are small (within the uncertainty of 35 episodes), so we chose by reasoning, not by the best number: **0.40 / 0.30 / 0.30** keeps outcome as the largest single part (as in real), keeps the release term that explains the most common failure, and gives the two sim failure mechanisms (spin at release, bad grasp) a fairer share. Bad grasps are now separated much better (0.91 vs 0.85). Dropping the release term would make the score mostly the classifier's output and harder to explain.

---

## 5. How a new (test) episode is scored

```
CSV file (sim column format)
  1. detect the environment from the data (frame rate + active hand)
  2. compute features (src/features.py)
  3. success_prob  ← classifier of that environment
  4. each quality feature → percentile among that environment's TRAINING episodes
     (flip if "lower is better")
  5. score = 100 × weighted sum
  6. report the score + the part that lost the most points ("weakest")
```

In code:

| Function | Used by | What it does |
|---|---|---|
| `metric.fit_scaling(train_features)` | `scripts/train_models.py` | Saves each environment's training values to `models/metric_reference.json` |
| `metric.score(features, success_prob)` | `demo.py` | 0–100 per episode |
| `metric.breakdown(features, success_prob)` | demo / report | Points from each part, the score, and the weakest part |

The training values and weights are saved with the models, so the demo program never compares test episodes with each other.

**Missing-data rules** (so the demo never crashes or returns NaN because of one feature):

| Situation | What happens |
|---|---|
| No `domain` column | Every episode is treated as real |
| A feature column is missing when training | That term is left out for that environment and the other weights are rescaled to sum to 1 (with a warning) |
| One missing value (e.g. no release found) | That term counts as 0.5, an average episode |
| Unknown environment | Score = 100 × `success_prob` |

**How to read the score**

| Score | Meaning |
|---|---|
| 80–100 | Clean, controlled placement; very likely successful |
| 60–79 | Good attempt with minor instability |
| 40–59 | Uncertain: mixed signals (e.g. likely success but unstable release) |
| 0–39 | Poor attempt; likely failure, unstable release |

These bands are descriptive and will be checked against the final scores.

---

## 6. Validation (final)

Computed on **training episodes only** (40 real, 35 sim) with the official features (`src/features.py`), the final classifiers (`src/classify.py`) and `src/metric.py`. `success_prob` is **out-of-fold** (5-fold cross-validation, averaged over 5 repeats), so no episode is scored by a model that saw it during training.

| Check | Real | Sim |
|---|---|---|
| Mean score of successes vs fails | **62 vs 42** | **58 vs 44** |
| Score separates success/fail (AUC) | **0.84** (p = 0.0003) | **0.72** (p = 0.036) |
| `success_prob` alone (AUC) | 0.79 | 0.66 |
| Score range (min / median / max) | 24 / 54 / 83 | 12 / 52 / 77 |
| Ranking stability when all weights change by up to ±30% (Spearman: median / worst) | **1.00 / 0.98** | **1.00 / 0.97** |
| Weakest part of failed episodes (`breakdown()`) | success 13, release stability 4 | success 16, grasp quality 4, release smoothness 2 |

What this shows:
- Successful episodes score higher than failures in **both** environments.
- In both, the score separates better than the success probability alone: the quality terms add information.
- The ranking barely changes when the weights change, so the exact weights are not critical; the choice of **terms** is what matters.
- The "weakest part" points to different reasons for different failures, which is what the demo shows next to each score.

**History.** Draft v1 reported sim numbers on all 43 sim episodes, which included the 8 sim hold-out episodes; v2 recomputed everything without them. v2 also found that the first sim classifier (SVM) gave probabilities worse than chance; Imran replaced it with logistic regression on the finger gap (#23). v3 sets the final sim weights (section 4.2) and re-validates with the final pipeline.

### 6.1 Holdout check (December 12)

The frozen score on the 16 holdout episodes (`results/holdout_predictions.csv`), with the final models:

| | Real (8) | Simulation (8) |
|---|---|---|
| Mean score of successes vs fails | 43 vs 48 | **68 vs 50** |
| Score separates success/fail (AUC) | 0.50 | **0.75** |

- **Simulation:** the score separates successes from fails as in training. The two bad grasps get low scores (25, 40, "Tight grip, slow release" cluster); the two missed spins get high scores (64, 70), the same limitation as the classifier.
- **Real:** the score does not separate the 8 holdout episodes. Two fast or medium-speed fails (15, 18) scored highest (76, 77), because both their success probability and their quality terms look like successes; two successes (14, 36) scored low. This follows the classifier's errors (`classification.md`, final holdout results) and the recording-order drift. With 8 episodes this is a noisy check, and the weights were not changed after seeing it.

---

## 7. Alternatives considered and rejected

| Alternative | Why rejected |
|---|---|
| One formula for both environments | No feature works in both; 11 of 22 features point in opposite directions. |
| Min–max scaling | Sensitive to a single extreme episode; percentiles are more robust with ~40 episodes per environment. |
| Success probability only | Gives no credit for *how* the task was done, and two successful episodes would look identical. |
| Efficiency in sim | Not related to success in sim and slightly reversed (section 4.2). |
| "Total motion" versions of release features | No signal in real (AUC 0.53–0.56) compared with net-change versions (0.69–0.71). |
| Index finger alone for the sim release term | Separates slightly better (0.77 vs 0.71), but it was picked after looking at the results; the 4-finger mean was the planned feature and is less likely to be luck. |
| Many terms (e.g. all 22 features) | Hard to explain, and with ~40 episodes per environment more terms mostly add noise. |

---

## 8. Limitations and next steps

**Limitations**
- Small data: 40 real and 35 sim training episodes, so all numbers have a large uncertainty.
- Weights are chosen by reasoning (outcome first, then evidence strength and video mechanism), not optimized. This is intentional, to avoid overfitting, but it is a judgment call.
- The grasp-quality evidence rests on only 6 bad-grasp episodes.
- Some labels are ambiguous (the TA allows corrections); the score inherits any label noise.
- Sim episodes that hit the target box (~12% of sim failures) have no dedicated term.

**Next steps**
| Step | Who | Target |
|---|---|---|
| Holdout check with the frozen weights (section 6.1) | team | Done (Dec 12) |