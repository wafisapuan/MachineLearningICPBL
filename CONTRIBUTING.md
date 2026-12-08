# Contributing Guidelines

These guidelines keep our Machine Learning IC-PBL project consistent, reproducible, and easy to review.

## 1. Git workflow

We use a branch-based workflow. Do not push directly to `main`.

### Before starting

```bash
git checkout main
git pull origin main
```

### Create a branch

Use descriptive branch names:

```bash
git checkout -b <your-name>/<topic>
```

Examples:

- `wafi/sim-finger-features`
- `akif/loader-validation`
- `elisya/clustering`
- `imran/holdout-evaluation`

### Commit changes

Use clear commit messages:

```bash
git add src/features.py
git commit -m "Add simulation finger features"
git push -u origin wafi/sim-finger-features
```

### Open a pull request

1. Open a PR targeting `main`.
2. Explain what changed and why.
3. Include relevant test results.
4. Request review from the responsible team member.
5. Wait for approval before merging.

Wafi manages repository integration and merging. Akif reviews changes affecting the data loader, feature pipeline, phase detection, and demo integration.

## 2. Ownership and review

| Area | Main owner | Review / coordination |
|---|---|---|
| Data loading and validation | Akif | Wafi |
| Phase detection | Akif | Wafi |
| Feature engineering | Akif + team contributors | Akif |
| Classification | Imran | Wafi |
| Data augmentation | Imran | Wafi |
| Clustering and visualisation | Elisya | Wafi |
| Quality scoring | Wafi | Team |
| Demo integration | Akif + Elisya | Wafi |
| Documentation and reports | All members | Wafi |

If a change affects another member's module, coordinate with that member before merging.

## 3. Dataset rules

The project uses two datasets:

| Domain | Original episodes | Development | Holdout |
|---|---:|---:|---:|
| Real | 48 | 40 | 8 |
| Simulation | 43 | 35 | 8 |
| **Total** | **91** | **75** | **16** |

The directory structure is:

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

### Important rules

- Never commit original CSV recordings.
- Never commit holdout CSV recordings.
- Never use holdout data for training, feature selection, or hyperparameter tuning.
- Do not change `docs/holdout_ids.txt` without team agreement.
- Do not rename the original CSV files.
- Use domain-prefixed episode IDs, such as `real_000003` and `sim_000003`.
- Do not assume real and simulation CSV schemas are identical.

Before committing, check:

```bash
git status --short
```

If raw data appears in the staging area, remove it before committing.

## 4. Data pipeline conventions

The data pipeline must support both real and simulation episodes.

### Domain differences

| Property | Real | Simulation |
|---|---|---|
| Active arm | Left | Right |
| State prefix | `state.` | `observation.state.` |
| Action prefix | `action.` | `action.` |
| Approximate FPS | 30 | 9.31–9.43 |
| Thumb columns | `thumb_y` (rotation), `thumb_p` (bending) | `thumb_aux` (rotation), `thumb` (bending) |

Read columns by name, never by position (hand joint order differs between datasets).

The domain-specific configurations are defined in:

```text
src/config.py
```

Use the appropriate configuration instead of hardcoding column names throughout the pipeline.

### Data loading

The loader is maintained in:

```text
src/load.py
```

Changes should preserve:

- Loading of both domains.
- Correct success/fail labels.
- Unique domain-prefixed episode IDs.
- Timestamp validation.
- Domain-specific schema validation.
- Missing-value checks.

If you change the loader, test both domains.

## 5. Feature engineering guidelines

Feature extraction is maintained in:

```text
src/features.py
```

We use separate registries:

- `REAL_FEATURE_FUNCTIONS`
- `SIM_FEATURE_FUNCTIONS`

The backward-compatible `FEATURE_FUNCTIONS` alias refers to the real feature registry. New domain-specific features should be registered in the appropriate domain registry.

### Adding a new feature

1. Identify which domain the feature applies to.
2. Confirm that the required CSV columns exist.
3. Implement the feature as a separate function.
4. Register it in the correct feature registry.
5. Test it on at least one episode from the relevant domain.
6. Confirm that its output is numeric and finite.
7. Rebuild the feature table after the change.

Example:

```python
def sim_example_feature(df):
    # Use simulation-specific columns.
    # Return one numeric value.
    return 0.0
```

The example is only a placeholder. Replace it with a meaningful calculation before registering it.

### Shared feature names

Some feature names are shared across domains, including:

- `duration`
- `mean_speed`
- `max_speed`
- `path_length`
- `track_err`
- `max_track_err`

Only use a shared name when the feature has a sufficiently comparable meaning and calculation in both domains.

### Domain-specific features and NaN values

Some features only apply to one domain.

For example, a real-only feature may be `NaN` for every simulation episode. This is expected and does not automatically indicate corrupted data.

Do not replace domain-specific `NaN` values with zero just to make the table look complete.

The model pipeline must handle these values deliberately, for example through domain-specific models or appropriate preprocessing.

### Feature output requirements

Every feature should:

- Return a single numeric value.
- Avoid returning strings, lists, or DataFrames.
- Handle edge cases safely.
- Avoid using holdout labels or outcomes to determine feature values.
- Have a clear physical or behavioural interpretation.

Do not silently hide invalid values. Raise an appropriate error when required input columns are missing or unusable.

## 6. Testing requirements

Run tests from the repository root.

```bash
python -m pytest -v
```

At minimum, changes to the data loader or feature pipeline should be checked against both domains.

Useful checks:

```bash
python -m pytest tests/test_loader.py -v
```

```bash
python scripts/build_features.py
```

After building features, confirm:

- 75 development episodes are loaded.
- 40 episodes belong to the real domain.
- 35 episodes belong to the simulation domain.
- Episode IDs include the domain prefix.
- No holdout IDs appear in the development feature table.
- Domain-specific `NaN` values are expected.
- All applicable feature values are numeric and finite.

If a change affects a model or evaluation procedure, include the relevant experiment results in the PR.

## 7. Feature PR policy

For feature-engineering contributions:

1. Commit source-code changes, usually `src/features.py`.
2. Do not commit raw CSV files.
3. Do not commit a locally generated feature table unless requested.
4. Include the feature definition and its intended domain.
5. Include test output or a short validation summary.
6. Wait for review and merge.

After the feature PR is merged, Akif coordinates rebuilding:

```bash
python scripts/build_features.py
```

The generated `results/features.csv` is committed only when the team workflow requires an updated feature table.

## 8. Code style

- Use descriptive function and variable names.
- Prefer small functions with one responsibility.
- Add docstrings to feature functions.
- Avoid unnecessary hardcoded column names.
- Reuse configuration values from `src/config.py`.
- Keep real and simulation calculations separate when their meanings differ.
- Add comments for non-obvious calculations.
- Do not introduce unnecessary dependencies.

## 9. Pull request checklist

Before submitting a PR, check:

- [ ] Branch is based on the latest `main`.
- [ ] Code has a clear purpose.
- [ ] Relevant tests pass.
- [ ] Both domains are tested when the change affects shared pipeline code.
- [ ] Domain-prefixed episode IDs are preserved.
- [ ] No raw or holdout data is included.
- [ ] No holdout information is used for training or tuning.
- [ ] Documentation is updated when necessary.
- [ ] PR description explains the change and validation results.

---

**Golden rule:** Keep the pipeline reproducible, protect the holdout set, and never assume that real and simulation data behave identically.