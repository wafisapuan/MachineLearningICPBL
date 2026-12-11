# Clustering Results (Elisya)

*Owner: Elisya · Status: **final (Dec 11)**, implemented in `src/cluster.py`. Hold-out check on Dec 12.*

**Task:** group episodes into types of attempt beyond success/fail, name each type, and justify it with evidence.

**Code:** `src/cluster.py` (final model) · `notebooks/elisya_clustering.ipynb` (experiments and figures) · `tests/test_cluster.py`
**Data:** development episodes only (40 real, 35 sim). Hold-out episodes are not used.
**Sim** is clustered on the hand features added on Dec 6 (`fingers_gap_release`, `thumb_hold`); the earlier arm-based sim version is kept in section 3.3 for comparison.

---

## 1. Method

| Step | Choice | Why |
|---|---|---|
| Separate environments | One model for real, one for sim | Different arm, object, frame rate and failure causes. A joint model would mostly split "real" from "sim". |
| Features | **Real:** 7 arm features (time, speed, path, command-following, release). **Sim:** 4 hand features (finger gap at release, thumb closure while holding, finger lag, finger closure). | Every cluster must be explainable in plain words, and the features should describe what drives that environment: real failures happen in every arm style, sim failures are about the hand (section 3.3). |
| Preprocessing | Median fill for missing values, then standardise (mean 0, std 1) | k-means uses distances, so features must share one scale (Lecture 06). |
| Algorithm | k-means, k = 3 (Lecture 06) | Simple, explainable by its cluster centres, and it assigns new demo episodes directly. |
| Choosing k | Elbow + silhouette for k = 2–7, plus a direct k = 2 vs k = 3 comparison | Silhouette is highest at k = 2 (real 0.31 vs 0.24 at k = 3; sim 0.35 vs 0.34), but k = 2 only splits off one group. Real: slow (15) vs the rest (25); k = 3 splits those 25 into *fast* (82% success) and *medium-speed, compact* (67%). Sim: normal grip (25) vs all grip problems (10); k = 3 splits the grip problems into *tight grip* and *thumb pinch*. k ≥ 4 gives very small clusters (real: a 1-episode cluster) and a lower sim silhouette (0.24). We keep k = 3 for interpretability. |
| Robustness | Compared with Gaussian mixture (EM) and hierarchical (Ward) clustering | Agreement with hierarchical: ARI 0.66 (real), 0.77 (sim). With GMM: ARI 0.39 (real), 0.25 (sim). The main groups are not an artifact of one algorithm; GMM agrees less because it allows differently shaped clusters. |
| Stable naming | Clusters renumbered by one feature: real from slowest to fastest arm, sim from best to worst finger opening at release | Retraining always gives the same id → name mapping. |
| Either arm | All features come from the active arm/hand (`src/load.py`) | A mirrored episode (same motion, other arm) gets the same cluster; `tests/test_mirror_arm.py` checks this through `demo.py`. |
| Labels | Used **only after** clustering, to describe the clusters | Clustering is unsupervised. |

Silhouette scores are low (0.24 real, 0.34 sim at k = 3), so the episodes form a continuum rather than well-separated groups. The clusters are best read as **typical styles** along that continuum.

---

## 2. Real environment (bottle; left arm in the training data)

Values are averages in standard deviations from the average episode (+ above, − below). Figure: `figures/cluster_profiles.png`.

| Cluster | n | Success | Duration | Mean speed | Path | Tracking error | Release speed | Evidence for the name |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **0: Slow attempt** | 14 | 29% | +1.0 | −1.0 | +0.1 | −1.1 | −0.8 | Longest episodes and slowest arm; the arm follows its command closely because it moves slowly. Video: in episode 2 the slowness comes from trouble at the grasp (the hand pushes the bottle before grabbing it; reaching takes 9.7 s vs ~4–5 s). |
| **1: Medium-speed, compact attempt** | 15 | 67% | −0.4 | 0.0 | −0.5 | +0.1 | 0.0 | Average speed with the shortest arm path. |
| **2: Fast attempt** | 11 | 82% | −0.7 | +1.2 | +0.6 | +1.2 | +1.0 | Fastest arm and shortest in time; the arm lags its command more because it moves quickly. |

**Video check** (8 real episodes: one success and one fail per cluster, plus episode 48, recorded late but in the slow cluster, and episode 12, recorded early but in the medium-speed cluster):
- Names are kept **literal** (speed, path length), because the speed differences between clusters (mean speed 0.71 / 0.81 / 0.94) are real in the data but hard to see by eye. Words like "cautious" or "confident" were dropped because the videos do not show them.
- Episode 2 (slow, success) is slow because of **trouble at the grasp**, not careful movement.
- All 5 failures watched (6, 12, 25, 44, 48) show the **same failure pattern**: the bottle reaches the box but is **released from too high** and falls over. This happens in **every** cluster, so the clusters describe the arm's movement style, not the reason for failure. The release height/landing is covered by the quality metric (`metric.md`).

**Key finding: the real clusters partly reflect recording-order drift.** The *slow* cluster is mostly early recordings (median episode 9.5, vs 28 and 34 for the other two). Figure `figures/cluster_recording_order.png` shows that the three clusters line up with three recording periods: episodes 1–21 are mostly *slow*, 22–31 *fast*, 32–47 *medium-speed, compact*. The robot's movement style changed between sessions (for example the operator's speed or the controller settings) and stayed consistent within one session.

What we checked:
- k-means on all 23 real features also separates episodes 1–21.
- Keeping only low-drift features (|Spearman ρ| < 0.35 with episode number) weakens the session pattern, but the clusters then no longer differ in speed or timing, and success rates become similar.

**Conclusion:** in this dataset, style and session cannot be separated. The clusters describe real differences in how the arm moved, and the slow style has the lowest success rate (29%). However, we cannot claim that slowness *causes* failure: the early session may differ in other ways too. This matches the recording-order drift reported in `classification.md`.

---

## 3. Sim environment (cube; right arm in the training data)

### 3.1 Clusters (hand features)

| Cluster | n | Success | Finger gap at release | Thumb hold | Finger lag | Finger closure | Evidence for the name |
|---|---:|---:|---:|---:|---:|---:|---|
| **0: Normal grip and release** | 24 | 42% | +0.5 | −0.2 | −0.1 | −0.5 | Fingers follow the "open" command at release; thumb and fingers close normally. |
| **1: Tight grip, slow release** | 8 | 38% | −0.9 | −0.3 | −0.4 | +1.2 | Fingers more closed than average while holding, and slow to open at release. |
| **2: Thumb pinch, fingers lag at release** | 3 | 0% | −1.3 | +2.8 | +1.6 | +0.6 | Thumb closes far more than in any other episode, fingers lag their commands. Episodes 51, 53, 55, all failures. Matches the team's video note on bad grasps: "the cube is pinched at the fingertips and the thumb closes". |

Finger gap at release (`fingers_gap_release`): positive = fingers follow the "open" command, negative = fingers lag behind it.

### 3.2 Check against the sim failure types

Team video review (`sim_dataset_update.md`); development episodes only; table saved as `cluster_sim_failure_types.csv`.

| Cluster | Success | Spin at release | Bad grasp | Hits box | Total |
|---|---:|---:|---:|---:|---:|
| Normal grip and release | 10 | 11 | 1 | 2 | 24 |
| Tight grip, slow release | 3 | 2 | 3 | 0 | 8 |
| Thumb pinch, fingers lag at release | 0 | 0 | 2 | 1 | 3 |

- **Bad grasps are separated:** 5 of the 6 bad grasps leave the normal cluster.
- **Spins are not separated:** 11 of the 13 spins sit in the normal cluster with most successes. The finger gap at release is only slightly worse in spins than in successes (median −0.28 vs −0.22), too small for clustering to find without labels. The classifier (`classification.md`) can use this difference because it is trained with the labels.

### 3.3 Earlier version: sim clustered on arm features

Before the finger features were added, sim was clustered on arm features (duration, speed, path, tracking error + finger closure), like real:

| Arm-based cluster | n | Success | Evidence |
|---|---:|---:|---|
| Standard attempt | 23 | 35% | Close to the average on every feature. |
| Long attempt (re-grasp or extra reaching) | 3 | 67% | Episodes 3, 11, 52, checked in the videos: 3 and 11 grasp twice, in 52 the hand bumps the target box first. |
| Fast attempt with large command lag | 9 | 33% | Fastest arm, largest lag behind the command; does not look jerky in the video (episode 50). |

These clusters matched **none** of the failure types (every type was spread over all three), so they described arm motion but not *why* the sim fails. Because the sim fail rule (the cube rotates or tilts after release) and the video review both point at the hand, sim was switched to hand features (notebook section 4c). Real stays on arm features, because the real failures in the videos (bottle released too high) happen in every arm style.

---

## 4. Validation

### 4.1 Are the clusters stable?

Notebook section 3b. ARI compares each re-run with the final clusters (1 = same grouping, 0 = random).

| Check | Real | Sim |
|---|---:|---:|
| 50 single random starts: median ARI (worst) | 0.71 (0.34) | 0.80 (0.08) |
| 200 bootstrap samples of the episodes: median ARI (10th percentile) | 0.65 (0.45) | 0.76 (0.23) |

- **Random starts:** a single k-means start can land in a poor solution, so the final model uses 50 starts and keeps the best one. This removes most of the variation.
- **Bootstrap:** the main groups come back in most samples, but a few episodes near a boundary switch cluster. In sim, the *thumb pinch* group (3 episodes) disappears when a sample misses those episodes, which explains the low sim 10th percentile.
- **Conclusion:** the clusters are typical styles along a continuum, not fixed categories. This matches the low silhouette scores (section 1)


---

## 5. How the clusters connect to the classifier and the score

- **Real, recording order:** the real clusters line up with recording periods (section 2), the same drift that `classification.md` (section 3.2) reports for the classifier.
- **Real, release:** in the videos, real failures happen in every cluster, at the release (the bottle is released too high and falls). The quality score (`metric.md`) scores the release with *release stability* (shoulder still moving in the last second before release), the weakest part of failed real episodes after the success probability. So the clusters describe *how* the arm moved overall, and the score looks at the moment where real attempts fail.
- **Sim, hand:** the sim clusters use the same two features as the sim score (`fingers_gap_release`, `thumb_hold`). The clusters show that these features separate **bad grasps** without labels, but not **spins**; the classifier and score can still use the finger gap for spins because they are built with labels.

---

## 6. Alternatives considered and rejected

| Alternative | Why rejected |
|---|---|
| One model for real and sim together | Different objects, features and failure causes; a joint model would mostly split "real" from "sim". |
| All 23 real features | One cluster became almost exactly episodes 1–21: the clusters described the recording session, and the features could not be explained one by one. |
| Only low-drift real features (absolute Spearman ρ with episode number below 0.35) | The session pattern weakened, but the clusters no longer differed in speed or timing, and success rates became similar: no visible meaning. |
| k = 2 (highest silhouette) | Only splits off one group (real: slow vs the rest; sim: normal vs all grip problems); hides a difference that k = 3 shows (section 1). |
| k ≥ 4 | Very small clusters (real: 1 episode) and a lower sim silhouette (0.24). |
| Gaussian mixture (EM) as the final model | Agrees less with k-means and hierarchical (ARI 0.39 real, 0.25 sim); with 35–40 episodes its extra parameters (a shape per cluster) are poorly estimated. |
| Arm features for sim | Matched none of the sim failure types (section 3.3). |
| Interpretive names ("cautious", "confident", "jerky") | Not visible in the videos; replaced by literal names that only state what the numbers show (section 2). |

---

## 7. Figures

All in `results/figures/`, made by `notebooks/elisya_clustering.ipynb`.

| Figure | Shows |
|---|---|
| `cluster_choose_k.png` | Elbow (inertia) and silhouette for k = 2–7, both environments |
| `cluster_pca.png` | Every episode on a 2D PCA map, coloured by cluster, success vs fail marked |
| `cluster_profiles.png` | Average feature values per cluster (the evidence behind each name) |
| `cluster_recording_order.png` | Real episodes by recording order, coloured by cluster |

---

## 8. Limitations and next steps

**Limitations**
1. Small data (40 real, 35 sim) and low silhouette: cluster boundaries are soft, and episodes near a boundary can switch cluster (section 4.1).
2. Real clusters are confounded with the recording session (section 2): we cannot say whether a style *causes* failure.
3. Sim spins cannot be told apart from successes without labels (section 3.2); the *thumb pinch* cluster has only 3 episodes.

