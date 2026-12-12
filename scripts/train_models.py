"""
Train demo models from results/features.csv.

Usage:
    python scripts/train_models.py
    python scripts/train_models.py --final-refit

--final-refit (after the one-time holdout evaluation): the classifiers are
trained on results/features_all.csv (all 91 episodes, made by
build_features.py --final-refit). Clustering and the quality-score
reference stay on results/features.csv (75 development episodes), so the
documented clusters and score numbers do not change.

Ownership:
- Classification: Akif
- Clustering: Elisya
- Quality metric: Wafi

This script integrates the current model implementations
without changing their internal logic.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import classify, cluster, metric  # noqa: E402
from src.config import FEATURES_ALL_CSV, FEATURES_CSV, MODELS_DIR  # noqa: E402


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--final-refit",
        action="store_true",
        help="Train the classifiers on results/features_all.csv (all episodes).",
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. Load development features
    # --------------------------------------------------------

    all_rows = pd.read_csv(
        FEATURES_CSV,
        dtype={"episode": str}
    )

    required = {"episode", "label", "domain"}
    missing = required - set(all_rows.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    feature_cols = [
        col for col in all_rows.columns
        if col not in ("episode", "label", "domain")
    ]

    print("=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print(f"Total episodes: {len(all_rows)}")
    print("\nDomain counts:")
    print(all_rows["domain"].value_counts().to_string())

    # --------------------------------------------------------
    # 2. Classification — Akif
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("CLASSIFICATION")
    print("=" * 60)

    if args.final_refit:
        if not FEATURES_ALL_CSV.exists():
            raise FileNotFoundError(
                f"{FEATURES_ALL_CSV} not found: run "
                "python scripts/build_features.py --final-refit first."
            )
        refit_rows = pd.read_csv(FEATURES_ALL_CSV, dtype={"episode": str})
        print(f"FINAL REFIT: classifiers trained on {len(refit_rows)} episodes "
              f"({FEATURES_ALL_CSV.name}); clustering and score reference on "
              f"{len(all_rows)} ({FEATURES_CSV.name}).")
        classify.train(refit_rows, feature_cols)
    else:
        classify.train(all_rows, feature_cols)

    print("\nClassification completed.")

    # --------------------------------------------------------
    # 3. Clustering — Elisya
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("CLUSTERING")
    print("=" * 60)

    # One k-means model per environment (real / sim), see src/cluster.py.
    # The label column is ignored by cluster.fit().
    cluster.fit(all_rows)

    print("\nClustering completed.")

    # --------------------------------------------------------
    # 4. Quality metric — Wafi
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("QUALITY METRIC")
    print("=" * 60)

    # metric.py picks its own columns per domain and saves the
    # training values it needs, so give it the whole development table.
    reference = metric.fit_scaling(all_rows)

    for domain, info in reference.items():
        print(f"[{domain}] Metric reference from {info['n_train']} episodes, "
              f"terms: {list(info['values']) or 'success_prob only'}")

    # --------------------------------------------------------
    # 5. Summary
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)

    print(f"Classification episodes: "
          f"{len(refit_rows) if args.final_refit else len(all_rows)}")
    print(f"Candidate features: {len(feature_cols)}")
    print(f"Model directory: {MODELS_DIR}")

    print("\nPipeline finished.")


if __name__ == "__main__":
    main()