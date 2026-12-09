# Dataset Setup

Original CSV recordings are private course/industry-partner data. **Never commit raw CSV files or share them publicly.**

> **Demo day:** test files arrive as one flat, unlabeled folder in the **sim column format** (real episodes included). The program detects real vs sim from the data (frame rate, then hand closure), works with either arm, and skips unreadable files with a warning. See README, "Demo-day test data".

## 1. Dataset overview

The project uses two datasets:

| Domain | Total episodes | Success | Fail | Active arm | Object |
|---|---:|---:|---:|---|---|
| Real | 48 | 27 | 21 | Left | Bottle |
| Simulation | 43 | 17 | 26 | Right | Red cube |
| **Total** | **91** | **44** | **47** | | |

Each CSV represents one robot episode.

The real and simulation datasets have different column naming conventions and recording rates. They must be loaded using the appropriate domain configuration.

## 2. Required folder structure

Place the downloaded CSV files into the following structure:

```text
data/
├── raw/
│   ├── real/
│   │   ├── success/       # 27 original episodes
│   │   └── fail/          # 21 original episodes
│   └── sim/
│       ├── success/       # 17 original episodes
│       └── fail/          # 26 original episodes
│
└── holdout/
    ├── real/
    │   ├── success/       # 4 episodes
    │   └── fail/          # 4 episodes
    └── sim/
        ├── success/       # 4 episodes
        └── fail/          # 4 episodes
```

The original CSV filenames should remain unchanged, for example:

```text
episode_000003.csv
episode_000014.csv
```

Do not rename the original files to include their domain. The loader creates domain-prefixed episode IDs internally.

For example:

- `real_000003`
- `sim_000003`

This prevents collisions because the same numeric episode ID can exist in both datasets.

## 3. Holdout split

The project reserves **16 episodes** for holdout evaluation:

| Domain | Success | Fail | Total |
|---|---:|---:|---:|
| Real | 4 | 4 | 8 |
| Simulation | 4 | 4 | 8 |
| **Total** | **8** | **8** | **16** |

The official holdout list is stored in:

```text
docs/holdout_ids.txt
```

Do not modify this file without team agreement.

### Prepare the holdout folders

After placing all 91 original CSVs into `data/raw/`, run:

```bash
python scripts/make_holdout.py
```

The script moves the selected episodes from `data/raw/` into their corresponding `data/holdout/` folders.

Expected folder counts after the split:

| Folder | Expected files |
|---|---:|
| `data/raw/real/success/` | 23 |
| `data/raw/real/fail/` | 17 |
| `data/raw/sim/success/` | 13 |
| `data/raw/sim/fail/` | 22 |
| **Total development episodes** | **75** |
| **Total holdout episodes** | **16** |

Run the script only when preparing a fresh dataset. If the holdout files have already been moved, do not manually move them again.

The script should validate the required files before modifying the folders. If validation fails, check the filenames and folder structure rather than manually changing the official holdout list.

## 4. Build the feature table

After preparing the dataset, run:

```bash
python scripts/build_features.py
```

This loads the development episodes from `data/raw/`, excludes the official holdout IDs, extracts features, and creates:

```text
results/features.csv
```

Expected dataset summary:

| Domain | Success | Fail | Total |
|---|---:|---:|---:|
| Real | 23 | 17 | 40 |
| Simulation | 13 | 22 | 35 |
| **Total** | **36** | **39** | **75** |

The resulting feature table contains 28 unique feature columns across both domains.

Some features are specific to one domain. Therefore, `NaN` values in features that do not apply to the other domain are expected. Do not automatically replace these values with zero.

## 5. Domain differences

| Property | Real | Simulation |
|---|---|---|
| Active arm | Left | Right |
| State prefix | `state.` | `observation.state.` |
| Action prefix | `action.` | `action.` |
| Observed FPS | 30 | Approximately 9.31–9.43 |
| Object | Bottle | Red cube |
| Finger columns | `l_hand_index`, etc. | `right_index`, etc. |
| Thumb columns | `thumb_y` (rotation), `thumb_p` (bending) | `thumb_aux` (rotation), `thumb` (bending) |

Important:

- Use the domain-specific configurations in `src/config.py`.
- Do not assume real-data feature calculations automatically work on simulation data.
- Timestamp values are in seconds. Use actual timestamp differences for time-based calculations.
- Do not assume the two datasets have identical joint naming or physical behaviour.

## 6. Data protection rules

| Allowed to commit | Never commit |
|---|---|
| Source code | Original real CSV recordings |
| Data-loading and feature tests | Original simulation CSV recordings |
| `docs/holdout_ids.txt` | Holdout CSV recordings |
| Small derived result tables | Original videos |
| Reports and analysis figures | Private course/industry-partner raw data |

The `data/` directory is included in `.gitignore`.

**Before committing, always check:**

```bash
git status --short
```

If raw CSV files appear as untracked or staged files, do not commit them. Check `.gitignore` and remove them from Git staging if necessary.

---

## 7. Useful commands

Run from the repository root:

```bash
# Prepare holdout
python scripts/make_holdout.py

# Build feature table
python scripts/build_features.py

# Test the loader
python -m pytest tests/test_loader.py -v

# Run all tests
python -m pytest -v
```