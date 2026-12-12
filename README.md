# Robot Pick-and-Place: Classify, Cluster & Score

**MMT3007 Machine Learning (Fall 2026), Hanyang University ERICA · IC-PBL Project**  
Instructor: Prof. Yongjae Yoo · Industry partner: Aei Robot (Mr. Junwoo Yong)

We analyze joint-angle logs from the humanoid robot **Alice M1** performing a pick-and-place task. Using CSV logs from both real-robot and simulation environments, we:

1. **Classify** each episode as success or failure.
2. **Cluster** episodes into human-readable types of attempts.
3. **Score** each episode's quality on a 0–100 scale.

---

## Team

| Member | Role | Owns |
|---|---|---|
| **Akif** | Data & Pipeline Lead | `src/load.py`, `src/phases.py`, `src/features.py`, `src/sequences.py`, `demo.py` |
| **Imran** | Classification & Augmentation Lead | `src/classify.py`, `src/augment.py` |
| **Elisya** | Clustering & Visualization Lead | `src/cluster.py`, figures, `demo.py` (with Akif) |
| **Wafi** | Metric Lead & Team Leader | `src/metric.py`, repo, reports |

Full role details: [`docs/team_roles_detailed.md`](docs/team_roles_detailed.md)

---

## Dataset and evaluation split

The project contains two different datasets:

| Domain | Original episodes | Success | Fail | Arm used | Object |
|---|---:|---:|---:|---|---|
| Real | 48 | 27 | 21 | Left | Bottle |
| Simulation | 43 | 17 | 26 | Right | Red cube |
| **Total** | **91** | **44** | **47** | | |

We reserve 16 episodes as holdout data:

- Real: 4 success + 4 fail.
- Simulation: 4 success + 4 fail.
- Development data: 40 real + 35 simulation = **75 episodes**.

The holdout episodes must not be used for training, feature selection, or hyperparameter tuning. The real holdout was used once for an end-to-end sanity check on Dec 4; this is documented in `results/classification.md`.

The official holdout list is stored in [`docs/holdout_ids.txt`](docs/holdout_ids.txt). Do not modify it without team agreement.

## Demo-day test data (from the TA, Dec 3)

- Test data = a **random mix of real and sim** episodes, **unlabeled**, in **one flat folder** (no `real/` / `sim/` folders, no `real_` / `sim_` prefixes).
- **All test CSVs use the 2nd dataset (sim) column format**, including real episodes:

| Our real training columns | Demo / sim column format |
|---|---|
| `state.l_sh_p` (and other arm joints) | `observation.state.l_sh_p` |
| `state.l_hand_index` / `_middle` / `_ring` / `_pinky` | `observation.state.left_index` / `left_middle` / `left_ring` / `left_pinky` |
| `action.l_hand_index` … | `action.left_index` … |

- So `demo.py` must:
  1. read files in the sim column format (real training data is mapped to match),
  2. **detect the environment from the data**, not from folder names, IDs, column names or the arm:
     - frame rate first: real ~30 fps, sim ~9.3 fps
     - if the frame rate is unclear, how far the hand closes: real (bottle) above 1.30, sim (cube) below
  3. **work with either arm** (TA, Dec 8: test data may come from a left- or right-arm operator in both environments). The active arm is found from which hand's fingers move, and its columns are used for the features (roll and yaw joints are mirrored; see `MIRROR_FLIP_JOINTS` in `src/config.py`).
  4. send each episode to the matching feature set, classifier and score.
  5. **skip a file that cannot be read** (with a warning, listed at the end) instead of stopping the whole demo.
- Ambiguous samples are excluded from the test data.
- Sim labels: **fail** = the object rotates or tilts significantly after release (including while falling). We may correct ambiguous labels if we explain our rule in the presentation.
- Evaluation is mainly qualitative: problem definition, data analysis and the reasoning behind the score.

### Domain-specific data

The two datasets have different schemas and recording conditions:

| Property | Real | Simulation |
|---|---|---|
| Active arm | Left | Right |
| State prefix | `state.` | `observation.state.` |
| Action prefix | `action.` | `action.` |
| Approximate FPS | 30 | 9.31–9.43 |
| Object | Bottle | Red cube |
| Hand columns (order differs) | `index, middle, pinky, ring, thumb_y, thumb_p` | `thumb, thumb_aux, index, middle, ring, pinky` |
| Thumb columns | `thumb_y` (rotation), `thumb_p` (bending) | `thumb_aux` (rotation), `thumb` (bending) |

Always read columns **by name, not by position**: the hand joints have different names and order in the two datasets, while the arm joints (`sh_p, sh_r, sh_y, el_p, wr_y, wr_p, wr_r`) are the same. The loader renames real columns to the sim format; the thumb mapping (`l_hand_thumb_y` → `left_thumb_aux`, `l_hand_thumb_p` → `left_thumb`, same for the right hand) follows the TA's Dec 8 answer.

The loader identifies the domain and creates domain-prefixed episode IDs, such as `real_000003` and `sim_000003`. This prevents ID collisions between datasets.

Feature calculations use actual timestamps rather than assuming the same FPS for both domains.

---

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/wafisapuan/MachineLearningICPBL
cd MachineLearningICPBL

python -m venv .venv

# Activate environment
# Windows PowerShell:
.venv\Scripts\Activate.ps1

# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Prepare the datasets

Download the two datasets from the PBL platform and place their CSV files into the corresponding folders:

```text
data/
├── raw/
│   ├── real/
│   │   ├── success/
│   │   └── fail/
│   └── sim/
│       ├── success/
│       └── fail/
└── holdout/
    ├── real/
    │   ├── success/
    │   └── fail/
    └── sim/
        ├── success/
        └── fail/
```

See [`data/README.md`](data/README.md) for the detailed folder setup and holdout instructions.

**Never commit or publicly share the original dataset CSV files.**

### 3. Create the holdout split

```bash
python scripts/make_holdout.py
```

This moves the 16 episodes listed in `docs/holdout_ids.txt` from `data/raw/` into the matching folders under `data/holdout/`.

Run this when preparing the datasets on a new laptop. If the holdout folders have already been prepared, do not move the same files again.

### 4. Build the feature table

```bash
python scripts/build_features.py
```

This loads the 75 development episodes, checks the holdout list, extracts domain-specific features, and saves:

```text
results/features.csv
```

The table contains:

- `episode`: domain-prefixed episode ID.
- `domain`: `real` or `sim`.
- `label`: success or fail.
- 28 unique feature columns across both domains.

Some features only apply to one domain. Therefore, expected missing values (`NaN`) appear in domain-specific columns. These should be handled by the relevant model preprocessing, not blindly replaced with zero.

### 5. Train and test the pipeline

```bash
python scripts/train_models.py
```

### 5b. Final refit (done once, after the holdout evaluation)

All reported results use models trained on the 75 development episodes and tested on the 16 holdout episodes. After that evaluation, the **classifiers** were refit on all 91 labeled episodes with the same procedure (the inner search chose the same settings again), so the demo models learn from every episode:

```bash
python scripts/build_features.py --final-refit    # writes results/features_all.csv (91 episodes)
python scripts/train_models.py --final-refit      # classifiers on 91; clusters and score reference on 75
```

`results/features.csv` (75 episodes) and every reported number stay unchanged. The models in `models/` are the refit ones.

For the demo:

```bash
python demo.py --data data/demo/
```

For new, unlabeled episodes:

```bash
python demo.py --data path/to/new_episodes/
```

The demo should load saved models rather than retraining on incoming episodes.

### 6. Run tests

```bash
python -m pytest -v
```

For the loader tests specifically:

```bash
python -m pytest tests/test_loader.py -v
```

---

## Repository structure

```text
MachineLearningICPBL/
├── data/                    # NOT committed
│   ├── raw/
│   │   ├── real/
│   │   │   ├── success/
│   │   │   └── fail/
│   │   └── sim/
│   │       ├── success/
│   │       └── fail/
│   └── holdout/
│       ├── real/
│       └── sim/
├── src/
│   ├── config.py             # Shared constants and domain configurations
│   ├── load.py               # Data loading and validation
│   ├── phases.py             # Grasp/release phase detection
│   ├── features.py           # Real and simulation feature extraction
│   ├── sequences.py          # Fixed-length sequence processing
│   ├── augment.py             # Data augmentation
│   ├── classify.py            # Success/fail classification
│   ├── cluster.py             # Clustering and cluster assignment
│   └── metric.py              # 0–100 quality score
├── scripts/
│   ├── make_holdout.py        # Holdout split
│   ├── build_features.py      # Builds results/features.csv
│   ├── train_models.py        # Trains models
│   └── explore.py             # Data exploration
├── notebooks/                 # Personal experiments
├── models/                    # Saved models
├── results/                   # Tables, reports, and figures
├── reports/                   # Mentoring and final reports
├── docs/                      # Project documentation
├── tests/                     # Automated tests
├── demo.py                    # End-to-end demo
└── requirements.txt
```

---

## Data and feature engineering

The two datasets represent different environments and should not be treated as identical recordings.

- **Real data:** 48 original episodes. The left arm performs the pick-and-place task.
- **Simulation data:** 43 original episodes. The right arm performs the task using a red cube.
- **Development data:** 75 episodes after reserving the 16 holdout episodes.
- **Holdout data:** 16 episodes, balanced by domain and label.

The feature pipeline extracts features separately for real and simulation data. Six feature names are shared where calculations are comparable, while other features remain domain-specific.

Feature names and definitions are maintained in `src/features.py`. Shared and domain-specific configurations are maintained in `src/config.py`.

**Dataset ownership:** The original recordings belong to the course/industry partner. Do not commit them to GitHub or share them publicly.

---

## Team workflow

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the full collaboration rules.

1. Create a branch for each task.
2. Commit small, clear changes.
3. Open a pull request.
4. Wafi reviews and merges into `main`.
5. Akif reviews changes affecting the data loader, feature pipeline, and demo integration.
6. Never push directly to `main`.
7. Never commit raw dataset files.

For feature contributions, see the feature-development instructions in `CONTRIBUTING.md`.

---

## Key dates

| Date | Milestone |
|---|---|
| Nov 24 | Guest lecture (Mr. Yong) |
| Nov 28 | Initial feature table |
| Nov 30 | Team feature contributions |
| Dec 8 | Model completion |
| Dec 12 | Practice demo |
| **Dec 13, 23:59** | **Code freeze and upload** |
| **Dec 14, 14:30** | **Live demo** |
| Dec 16 | Repository and final report |
| Dec 17 | Individual reflective journal |

---

## Limitations

- The datasets are small, especially after reserving the holdout episodes.
- Real and simulation data have different schemas, active arms, objects, and recording rates.
- Domain-specific features cannot automatically be assumed to transfer between environments.
- Recording-order effects may influence apparent classification performance.
- Simulation feature findings should be interpreted cautiously because of the limited number of episodes.

All reported performance should clearly identify the dataset, evaluation method, and sample size. Cross-validation results and holdout results must be reported separately.