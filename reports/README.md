# Reports

| File | What | Due | Owner |
|---|---|---|---|
| `episode_validation_report.csv` | Data validation: frame counts, duration, missing values, timestamp consistency, estimated FPS, and domain-specific schemas | ✅ Done | Akif |
| `mentoring_report_1.md` | After guest lecture (Mr. Yong), including evidence and team photo | After Nov 24 | Wafi |
| `mentoring_report_2.md` | After office-hour mentoring | After Dec 1 / Dec 8 | Wafi |
| `final_report.md` | Final project report (each member writes their assigned section) | Dec 16 | Wafi (assembles) |
| *(individual)* | Reflective journal (개인성찰일지): **not in this repository**, submit individually | Dec 17 | Everyone |

## Dataset validation notes

The project uses two datasets with different recording configurations:

| Property | Real dataset | Simulation dataset |
|---|---|---|
| Episodes | 48 | 43 |
| Development episodes | 40 | 35 |
| Holdout episodes | 8 | 8 |
| Robot arm | Left | Right |
| Object | Bottle | Red cube |
| Recording frequency | 30 FPS | Approximately 9.31–9.43 FPS |
| Timestamp | Seconds | Seconds |
| State columns | `state.*` | `observation.state.*` |
| Action columns | `action.*` | `action.*` |

FPS values are estimated from timestamp intervals rather than assumed to be identical across both domains. Feature calculations involving movement speed should use actual timestamp differences where appropriate.

The validation process checks:
- Required columns and domain-specific schemas
- Missing or invalid values
- Timestamp availability and ordering
- Episode duration and frame count
- Estimated recording frequency
- Consistency between episode IDs, domains, and labels

The development dataset contains 75 episodes in total. The remaining 16 episodes are reserved as holdout data.

## Final report outline

1. Introduction & problem — Wafi
2. Data & preprocessing (dataset characteristics, validation, domain differences, feature engineering, and phase detection) — Akif
3. Augmentation experiments — Imran
4. Classification (models, cross-validation results, important features, and limitations) — Imran
5. Clustering (clusters, interpretations, and supporting evidence) — Elisya
6. Quality score (formula, justification, and validation) — Wafi
7. Demo pipeline — Akif & Elisya
8. Conclusion, limitations, and future work — Wafi

## Reporting guidelines

- Clearly distinguish real and simulation datasets when presenting results.
- Report development and holdout results separately.
- Do not present cross-validation results as holdout performance.
- Explain domain-specific feature differences instead of treating missing features from another domain as ordinary missing data.
- Mention the limited dataset size when discussing model performance and generalization.
- Document experimental limitations and any holdout usage transparently.