# Clustering Results (Elisya)

**Task:** group episodes into types of attempt beyond success/fail, name each type, and justify it with evidence.

**Code:** `src/cluster.py` (final model) · `notebooks/elisya_clustering.py` (experiments and figures) · `tests/test_cluster.py`
**Data:** development episodes only (40 real, 35 sim). Hold-out episodes are not used.
**Status:** real = final draft. Sim = **provisional**: it will be re-run when the sim finger features (`fingers_gap_release`, `thumb_hold`, `fingers_on_object`) are added to `src/features.py` (planned Dec 7).

---

## 1. Method

| Step | Choice | Why |
|---|---|---|
| Separate environments | One model for real, one for sim | Different arm, object, frame rate and failure causes. A joint model would mostly split "real" from "sim". |
| Features | 7 per environment, each describing one visible part of the motion (time, speed, path, command-following, release) | Every cluster must be explainable in plain words. |
| Preprocessing | Median fill for missing values, then standardise (mean 0, std 1) | k-means uses distances, so features must share one scale (Lecture 06). |
| Algorithm | k-means, k = 3 (Lecture 06) | Simple, explainable by its cluster centres, and it assigns new demo episodes directly. |
| Choosing k | Elbow + silhouette for k = 2–7, plus a direct k = 2 vs k = 3 comparison | Silhouette is highest at k = 2 (0.31 real, 0.35 sim vs 0.24 at k = 3), but k = 2 only splits slow from everything else (real: 15 vs 25). k = 3 splits those 25 into *fast* (82% success) and *medium-speed, compact* (67%). k ≥ 4 creates clusters of 1–3 episodes. We keep k = 3 for interpretability. |
| Robustness | Compared with Gaussian mixture (EM) and hierarchical (Ward) clustering | Agreement with hierarchical: ARI 0.66 (real), 0.72 (sim). With GMM: ARI ≈ 0.4. The main groups are not an artifact of one algorithm. |
| Stable naming | Clusters renumbered from slowest to fastest arm | Retraining always gives the same id → name mapping. |
| Labels | Used **only after** clustering, to describe the clusters | Clustering is unsupervised. |

Silhouette scores are low (≈0.24 at k = 3), so the episodes form a continuum rather than well-separated groups. The clusters are best read as **typical styles** along that continuum.

---

## 2. Real environment (bottle, left arm)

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

**Key finding: the real clusters partly reflect recording-order drift.** The *slow* cluster is mostly early recordings (median episode 9.5, vs 28 and 34 for the other two). Figure `figures/cluster_recording_order.png` shows that the three clusters line up with three recording periods: episodes 1–21 are mostly *slow*, 22–31 *fast*, 32–47 *steady*. The robot's movement style changed between sessions (for example the operator's speed or the controller settings) and stayed consistent within one session.

What we checked:
- k-means on all 23 real features also separates episodes 1–21.
- Keeping only low-drift features (|Spearman ρ| < 0.35 with episode number) weakens the session pattern, but the clusters then no longer differ in speed or timing, and success rates become similar.

**Conclusion:** in this dataset, style and session cannot be separated. The clusters describe real differences in how the arm moved, and the slow style has the lowest success rate (29%). However, we cannot claim that slowness *causes* failure: the early session may differ in other ways too. This matches the recording-order drift reported in `classification.md`.

---

## 3. Sim environment (cube, right arm), provisional

| Cluster | n | Success | Duration | Mean speed | Path | Tracking error | Finger gap | Evidence for the name |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **0: Standard attempt** | 23 | 35% | −0.2 | −0.5 | −0.5 | −0.3 | −0.1 | Close to the average on every feature. |
| **1: Long attempt (re-grasp or extra reaching)** | 3 | 67% | +2.4 | 0.0 | +2.0 | −1.4 | −1.7 | Episodes 3, 11 and 52, all checked in the videos. 3 and 11: the first grasp fails and the robot grasps again. 52: the hand bumps the target box before grasping. Very small cluster (3 episodes, 2 successes): it describes extra motion before the grasp, not an outcome. |
| **2: Fast attempt with large command lag** | 9 | 33% | −0.3 | +1.2 | +0.5 | +1.2 | +0.7 | Fastest arm with the largest lag behind the command, and fingers lag their command more. Video (episode 50): the motion does not look jerky, so the name only states what the numbers show. |

**Check against the sim failure types** (team video review, `sim_dataset_update.md`; development episodes only; table saved as `cluster_sim_failure_types.csv`):

| Cluster | Success | Spin at release | Bad grasp | Hits box | Total |
|---|---:|---:|---:|---:|---:|
| Standard attempt | 8 | 9 | 4 | 2 | 23 |
| Long attempt (re-grasp or extra reaching) | 2 | 0 | 1 | 0 | 3 |
| Fast attempt with large command lag | 3 | 4 | 1 | 1 | 9 |

Every failure type is spread over the clusters. With the current whole-episode features, the sim clusters describe **arm motion**, not the failure mechanism. The failure types are about the **fingers** (uneven opening at release, fingertip grasp), so the sim clustering will be re-run with the finger features planned for Dec 7 (`fingers_gap_release`, `thumb_hold`, `fingers_on_object`), and this check repeated.

---

## 4. Demo day

`demo.py` calls `cluster.assign(features)`:
1. Each test episode's environment is detected from the data (`src/load.py`).
2. It goes to that environment's model (`models/cluster.joblib`, trained by `scripts/train_models.py`).
3. Missing feature values are filled with the training median, so one bad feature never crashes the demo.
4. An episode from an unknown environment gets `cluster_id = -1` and "Unknown (no cluster model)".

## 5. Limitations

1. Small data (40 real, 35 sim) and low silhouette: cluster boundaries are soft, and a few episodes near a boundary could switch cluster.
2. Real clusters are confounded with recording session (section 2).
3. Sim clusters do not yet use the finger features (section 3).
4. Names are based on feature averages plus a few video checks, not on a full video review of every episode.
