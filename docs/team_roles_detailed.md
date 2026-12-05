# Team Roles: Detailed Guide

**Project:** Classify, Cluster, and Evaluate Humanoid Robot Action Dataset (MMT3007, Prof. Yongjae Yoo)  
**Code freeze:** Dec 13, 23:59 · **Demo:** Dec 14, 14:30 · **Repo + report:** Dec 16 · **Reflective journal:** Dec 17

| Member | Role | One-line summary |
|---|---|---|
| **Akif** | Data & Pipeline Lead | Integrates real and simulation CSVs, validates data, builds domain-specific features, and maintains the demo pipeline |
| **Imran** | Classification & Augmentation Lead | Predicts success/fail, evaluates model performance, and owns data augmentation |
| **Elisya** | Clustering & Visualization Lead | Finds types of attempts, names them, makes the figures, and co-builds the demo |
| **Wafi** | Metric Lead & Team Leader | Designs the 0–100 score; owns the repo, schedule, reports, and final report |

---

## 0. Read this first (everyone)

### 0.1 The data in one minute

The project contains two datasets:

| Property | Real dataset | Simulation dataset |
|---|---:|---:|
| Original episodes | 48 | 43 |
| Success | 27 | 17 |
| Fail | 21 | 26 |
| Active arm | Left | Right |
| Object | Bottle | Red cube |
| Approximate FPS | 30 | 9.31–9.43 |
| Episode duration | 9–17 seconds | 17–38 seconds |

**Total: 91 original episodes.**

The dataset is divided into:

- **Development:** 75 episodes (40 real + 35 simulation).
- **Holdout:** 16 episodes (8 real + 8 simulation).

Each domain has four success and four fail episodes in its holdout set.

The two datasets have different CSV schemas:

| Property | Real | Simulation |
|---|---|---|
| State prefix | `state.` | `observation.state.` |
| Action prefix | `action.` | `action.` |
| Active arm | Left (`l_`) | Right (`r_`) |
| Finger naming | `l_hand_index`, etc. | `right_index`, etc. |

Timestamps are recorded in seconds. Time-dependent calculations should use actual timestamp differences instead of assuming both datasets have the same FPS.

**Important:** Real and simulation episodes must not be treated as identical recordings. Their active arms, objects, column names, recording rates, and potentially their failure mechanisms differ.

### 0.2 Helpful lecture chapters (optional reference)

The lectures are extra background, not a rulebook. Use any method that fits the data and that you can justify.

| Chapter | Can help with | Most useful for |
|---|---|---|
| 08 Data Augmentation | Noise injection, shifting, speed change for sequence data; augment training data only | Imran |
| 11 Deep Learning | Sequence models: TDNN, RNN, LSTM | Imran |
| 02 Supervised Learning | Train/validation/test, overfitting, model complexity | Imran |
| 03 Parametric Estimation | Gaussian assumptions, bias/variance | Imran, Wafi |
| 04 Linear Discriminant & Kernel Machines | Logistic regression, SVM | Imran |
| 05 Dimensionality Reduction (PCA) | Reduce features, 2D plots | Elisya, Akif |
| 06 Clustering | k-means, EM / Gaussian mixtures | Elisya |
| 07 Decision Trees | Decision tree / random forest, feature importance | Imran, Wafi |
| 10 Multilayer Perceptron | MLP baseline | Imran |

### 0.3 How the pieces connect

```text
Real CSV data                     Simulation CSV data
      |                                  |
      v                                  v
Real data loading                 Simulation data loading
      |                                  |
      v                                  v
Real validation                   Simulation validation
      |                                  |
      v                                  v
Real feature extraction           Simulation feature extraction
      |                                  |
      +----------------+-----------------+
                       |
                       v
                 Feature table
                       |
             +---------+---------+
             |         |         |
             v         v         v
        Classification Clustering Quality scoring
             |         |         |
             +---------+---------+
                       |
                       v
                  Evaluation
                       |
                       v
                     Demo
```

The classifier, clustering model, and quality metric must account for domain differences. A feature or model that works in one domain must not automatically be assumed to work in the other.

### 0.4 Team rules

1. **Holdout set:** 16 episodes are reserved: four success and four fail from each domain. Nobody uses them for training, feature selection, or hyperparameter tuning.
2. **One development feature table:** `results/features.csv` contains `episode`, `domain`, `label`, and feature columns.
3. **Domain-prefixed IDs:** Use IDs such as `real_000003` and `sim_000003` to avoid collisions.
4. **Augmentation:** Augment training data only. Never augment validation, holdout, or demo data.
5. **Reproducibility:** Use `random_state=42` where applicable.
6. **Git:** Work on your own branch → pull request → Wafi merges into `main`. No direct pushes to `main`.
7. **Demo compatibility:** The pipeline must work on a new folder of episodes, not only the development dataset.
8. **Raw data protection:** Never commit original real or simulation CSV recordings.
9. **Weekly check-in:** Done / next / blocked.

### 0.5 Language & tools

- Python 3.10+
- `pandas`, `numpy`, `scipy`: data and signal processing
- `scikit-learn`: classic models, PCA, clustering, CV
- `PyTorch`: optional deep-learning experiments
- `matplotlib`, `seaborn`: plots
- `joblib`: save models
- Jupyter / Colab for experiments, VS Code for final `.py` files, GitHub for the repository

---

## 1. Akif: Data & Pipeline Lead

**Mission:** Integrate the real and simulation datasets into a reliable data pipeline, validate both schemas, extract domain-appropriate features, and maintain the pipeline used by the team and demo.

**Not your job:** Data augmentation. Imran owns augmentation. Your responsibility is to provide reliable input data, feature extraction, and sequence processing when needed.

**Key point:** Your job is not just to select columns. You create meaningful features that summarize each episode's behaviour into comparable numerical values. However, a feature should only be shared across domains when its meaning and calculation are sufficiently comparable.

**Others depend on you:** Everyone. Classification, clustering, quality scoring, and demo integration depend on your pipeline.

### Main responsibilities

- Load real and simulation datasets.
- Detect the domain of each episode.
- Validate timestamps, missing values, and domain-specific schemas.
- Maintain unique domain-prefixed episode IDs.
- Preserve holdout separation.
- Extract real-specific and simulation-specific features.
- Build and maintain the combined feature table.
- Support fixed-length sequence processing when required.
- Coordinate demo integration with Elisya.

### Deliverables

| File | Content |
|---|---|
| `src/config.py` | Shared constants and domain-specific configurations |
| `src/load.py` | Domain-aware loading, IDs, and validation |
| `src/phases.py` | Real-data grasp/release phase detection |
| `src/features.py` | Separate real and simulation feature pipelines |
| `src/sequences.py` | Fixed-length sequence processing, if needed |
| `scripts/make_holdout.py` | Domain-aware holdout split |
| `scripts/build_features.py` | Builds the combined development feature table |
| `results/features.csv` | Combined feature table |
| `demo.py` | End-to-end pipeline with Elisya |

### Step 1: Data loading and validation

- [x] Organize real and simulation data into separate folders.
- [x] Support both domain-specific CSV schemas.
- [x] Generate unique episode IDs using domain prefixes.
- [x] Validate timestamps and episode structure.
- [x] Check real and simulation folder counts.
- [x] Preserve the official holdout split.

### Step 2: Domain-aware feature engineering

- [x] Maintain separate real and simulation configurations.
- [x] Use the correct active arm for each domain.
- [x] Use timestamp differences for time-dependent calculations.
- [x] Implement separate real and simulation feature extraction.
- [x] Build the combined feature table.
- [x] Verify expected domain-specific missing values.

Current feature registries:

```python
REAL_FEATURE_FUNCTIONS
SIM_FEATURE_FUNCTIONS
```

The backward-compatible `FEATURE_FUNCTIONS` alias refers to the real feature registry.

Current shared feature names include:

- `duration`
- `mean_speed`
- `max_speed`
- `path_length`
- `track_err`
- `max_track_err`

Other features remain domain-specific where appropriate.

### Step 3: Pipeline validation

- [x] Confirm 75 development episodes load correctly.
- [x] Confirm 40 real and 35 simulation episodes.
- [x] Confirm no official holdout IDs appear in the development feature table.
- [x] Verify real and simulation feature outputs are numeric.
- [ ] Run the complete test suite after integration changes.
- [ ] Confirm model and demo integration with the latest merged code.

### Step 4: Demo pipeline

Coordinate with Elisya to ensure:

```bash
python demo.py --data <folder>
```

The intended output is:

```text
episode, predicted_label, success_prob, cluster_name, score
```

Requirements:

- Load saved models from `models/`.
- Never retrain models during demo execution.
- Preserve domain information for every episode.
- Apply the correct domain-specific preprocessing.
- Handle new episode lengths and input folders.
- Clearly report unsupported or invalid input data.

### Done when

Both domains can be loaded and processed correctly, the feature table is reproducible, holdout data remains separate, and the demo can process new episodes without retraining.

---

## 2. Imran: Classification & Augmentation Lead

**Mission:** Build the best defensible success/fail predictor and investigate which features matter.

**Main route:** Classic models on the feature table.

**Extra route:** Sequence models if there is enough time and evidence to justify them.

**Augmentation:** You own it. Test whether augmentation improves performance and write that section of the report.

**You depend on:** Akif for the domain-aware feature table and optional fixed-length sequences.

**Others depend on you:** Wafi for success probabilities and important features; Akif for saved models and prediction interfaces.

### Deliverables

| File | Content |
|---|---|
| `src/augment.py` | Augmentation methods and training-fold helper |
| `notebooks/classic_models.ipynb` | Classic model experiments |
| `notebooks/lstm.ipynb` | Optional sequence-model experiments |
| `src/classify.py` | Prediction interface |
| `models/` | Saved classification models |
| `results/classification.md` | Model comparison and evaluation |

### Classification responsibilities

- [ ] Compare appropriate classic models.
- [ ] Put preprocessing inside the cross-validation pipeline.
- [ ] Use appropriate stratified evaluation.
- [ ] Report accuracy, precision, recall, F1, and confusion matrix.
- [ ] Compare against a dummy baseline.
- [ ] Investigate feature importance.
- [ ] Evaluate real and simulation domains separately where appropriate.
- [ ] Avoid assuming a real-trained model generalizes to simulation data.
- [ ] Save the final model and prediction interface.

### Augmentation responsibilities

- [ ] Implement jitter, speed change, time shift, and magnitude scaling where appropriate.
- [ ] Plot augmented examples to check that they remain realistic.
- [ ] Keep augmented copies of the same original episode in the same validation fold.
- [ ] Augment training folds only.
- [ ] Compare performance with and without augmentation.
- [ ] Report negative results honestly if augmentation does not help.

### Evaluation precautions

- Avoid fitting scalers or feature selection using the entire dataset before cross-validation.
- Keep the holdout set separate.
- Report domain-specific results rather than mixing incompatible feature spaces without justification.
- Interpret performance cautiously because the datasets are small.

### Done when

The selected classifier has a reproducible evaluation, a saved model, a working prediction interface, and documented limitations.

---

## 3. Elisya: Clustering & Visualization Lead

**Mission:** Find meaningful types of robot attempts beyond the binary success/fail label, explain them using evidence, create the main figures, and co-build the demo.

**You depend on:** Akif for the feature table.

**Others depend on you:** Wafi for cluster descriptions; Akif for the cluster model and demo integration; everyone for figures.

### Deliverables

| File | Content |
|---|---|
| `notebooks/clustering.ipynb` | Clustering experiments |
| `src/cluster.py` | Cluster assignment |
| `models/cluster.joblib` | Saved scaler, model, and cluster-name mapping |
| `results/clusters.md` | Cluster interpretations and evidence |
| `results/figures/` | Visualizations |
| `demo.py` | Integration with Akif |

### Step 1: Explore

- Standardize appropriate features.
- Use PCA for visualization.
- Compare clusters with success/fail labels only after clustering.
- Consider whether real and simulation episodes should be clustered separately.

### Step 2: Cluster

- Try k-means with several values of k.
- Consider Gaussian Mixture Models.
- Evaluate using silhouette score and other suitable criteria.
- Check whether the selected features have meaningful physical interpretations.
- Avoid mixing domain-specific feature spaces without appropriate preprocessing.

### Step 3: Interpret clusters

For each cluster:

- [ ] Calculate feature summaries.
- [ ] Calculate success rate where meaningful.
- [ ] Identify defining behavioural characteristics.
- [ ] Give it a human-readable name.
- [ ] Support the interpretation with numerical evidence.
- [ ] Explain whether it represents a distinct behaviour or merely a domain difference.

Examples of possible names:

- Clean and controlled attempt
- Slow but successful attempt
- Hesitant grasp
- Unstable release

These are examples, not predetermined results.

### Step 4: Finalize and integrate

- Save the scaler and clustering model.
- Save the cluster-number-to-name mapping.
- Ensure new episodes use the same preprocessing as training data.
- Coordinate demo integration with Akif.

### Done when

Each reported cluster has a meaningful interpretation supported by evidence, and new episodes can be assigned to a cluster where the model supports it.

---

## 4. Wafi: Metric Lead & Team Leader

**Mission:** Design a defensible 0–100 quality score, own the repository, coordinate the team, and deliver the reports.

**You depend on:** Imran for classification results and probabilities; Elisya for cluster interpretations; Akif for feature integration.

**Others depend on you:** Everyone for repository management, deadlines, reports, and metric integration.

### Deliverables

| Item | Content |
|---|---|
| `src/metric.py` | Quality scoring |
| `results/metric.md` | Metric formula and validation |
| `README.md` | Project instructions |
| `requirements.txt` | Dependencies |
| Final report | Complete project report |

### Part A: Repository owner

- Maintain repository access and branch protection.
- Review and merge pull requests.
- Coordinate with Akif before merging changes affecting data loading, features, or demo integration.
- Ensure raw data is never committed.
- Ensure installation and demo instructions work from a fresh clone.

### Part B: Quality metric

The score should represent episode quality, not simply reproduce the success/fail label.

A possible conceptual formula is:

```text
score = 100 × (
    w1 × success_prob
  + w2 × efficiency
  + w3 × smoothness
  + w4 × release_quality
)
```

| Term | Possible source | Interpretation |
|---|---|---|
| `success_prob` | Classification model | Probability of success |
| `efficiency` | Duration, path length | Efficient movement |
| `smoothness` | Jerk, pauses | Smooth movement |
| `release_quality` | Release-related features | Controlled release |

- [ ] Justify every feature and weight.
- [ ] Use training-derived scaling parameters.
- [ ] Keep scoring consistent for new episodes.
- [ ] Consider domain-specific metric inputs.
- [ ] Validate score distributions.
- [ ] Document limitations and assumptions.

### Part C: Team leader

- Coordinate team meetings and office hours.
- Track deliverables and deadlines.
- Review progress from all members.
- Coordinate the practice demo.
- Ensure the final report contains all team contributions.
- Remind everyone about the individual reflective journal.

### Done when

The quality metric is implemented, documented, and integrated into the demo with a clear explanation of its interpretation and limitations.

---

## 5. Timeline

| Date | Akif | Imran | Elisya | Wafi |
|---|---|---|---|---|
| Nov 23–24 | Kick-off and guest lecture | Kick-off and guest lecture | Kick-off and guest lecture | Meeting and repo setup |
| Nov 25–28 | Loader, holdout, phases, features | Classification baseline | PCA and initial exploration | Initial metric definition |
| Nov 29–30 | Sequence and feature pipeline | Feature contributions | Feature contributions | Feature contributions |
| Dec 2–3 | Pipeline integration | Augmentation and model comparison | Clustering experiments | Metric draft |
| Dec 4–5 | Real/sim integration | Top features | Cluster interpretations | Metric refinement |
| Dec 6–8 | Feature table and pipeline checks | Model completion | Cluster model | Metric and reports |
| Dec 9–11 | Demo integration | Model testing | Demo and figures | Documentation and report |
| Dec 12 | Practice demo | Practice demo | Practice demo | Lead practice demo |
| Dec 13 | Code freeze | Code freeze | Code freeze | Confirm upload |
| Dec 14 | Demo day | Demo day | Demo day | Demo day |
| Dec 15–16 | Report section | Report section | Report section | Assemble final report |
| Dec 17 | Individual reflective journal | Individual reflective journal | Individual reflective journal | Individual reflective journal |

---

## 6. Handoffs

| From → To | What |
|---|---|
| Akif → everyone | Validated domain-aware data pipeline |
| Akif → everyone | Combined development feature table |
| Akif → Imran | Fixed-length sequences, if needed |
| Imran → Akif | Saved classifier and prediction interface |
| Imran → Wafi | Classification results and feature importance |
| Elisya → Wafi | Cluster names, descriptions, and evidence |
| Elisya → Akif | Saved clustering model and assignment interface |
| Wafi → Akif | Metric implementation and scoring interface |
| Everyone → Wafi | Report sections and experiment results |

---

## 7. Final output we are aiming for

On demo day, `demo.py` should process a folder of unseen episodes and produce:

| episode | predicted_label | success_prob | cluster_name | score |
|---|---|---:|---|---:|
| real_test_01 | success | 0.91 | Clean and controlled | 87 |
| sim_test_02 | fail | 0.22 | Unstable release | 31 |

*These are illustrative values, not actual model predictions.*

In the final report:

- **Akif:** Data preparation, domain differences, validation, and feature engineering.
- **Imran:** Classification, model comparison, and augmentation results.
- **Elisya:** Clustering, cluster interpretations, and visualizations.
- **Wafi:** Quality metric, project coordination, and final report.

> Methods in this guide are suggestions. Use a better approach if it is properly validated and explained. Always distinguish real-data findings from simulation-data findings, and report limitations honestly.