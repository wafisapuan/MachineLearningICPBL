"""
Train demo models from results/features.csv.

Usage:
    python scripts/train_models.py

Ownership:
- Classification: Akif
- Clustering: Elisya
- Quality metric: Wafi

This script integrates the current model implementations
without changing their internal logic.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import classify, cluster, metric  # noqa: E402
from src.config import FEATURES_CSV, MODELS_DIR  # noqa: E402


def main():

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

    classify.train(all_rows, feature_cols)

    print("\nClassification completed.")

    # --------------------------------------------------------
    # 3. Clustering — Elisya
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("CLUSTERING")
    print("=" * 60)

    # The current clustering model expects one complete
    # feature matrix. Use only common features for this
    # compatibility test, without modifying cluster.py.

    shared_cols = [
        col for col in feature_cols
        if all_rows.loc[
            all_rows["domain"].isin(["real", "sim"]), col
        ].notna().all()
    ]

    if len(shared_cols) > 0:
        cluster_data = all_rows[
            ["episode"] + shared_cols
        ].dropna()

        if len(cluster_data) >= 3:
            try:
                cluster.fit(cluster_data, shared_cols)
                print(
                    f"Clustering completed using "
                    f"{len(shared_cols)} shared features "
                    f"and {len(cluster_data)} episodes."
                )
            except Exception as error:
                print(
                    "Clustering skipped due to compatibility issue:"
                )
                print(f"{type(error).__name__}: {error}")
        else:
            print(
                "Clustering skipped: insufficient complete "
                "episodes for the current implementation."
            )
    else:
        print(
            "Clustering skipped: no common complete features "
            "available for both domains."
        )

    # --------------------------------------------------------
    # 4. Quality metric — Wafi
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("QUALITY METRIC")
    print("=" * 60)

    # Current metric formula requires duration, max_speed,
    # and carry_time. Fit its scaling using real development
    # episodes only.

    metric_features = [
        "duration",
        "max_speed",
        "carry_time",
    ]

    missing_metric_features = [
        col for col in metric_features
        if col not in all_rows.columns
    ]

    if missing_metric_features:
        print(
            "Metric scaling skipped. Missing columns:",
            missing_metric_features
        )
    else:
        real_rows = all_rows[
            all_rows["domain"] == "real"
        ].copy()

        real_metric_data = real_rows[
            metric_features
        ].dropna()

        if len(real_metric_data) > 0:
            metric.fit_scaling(real_metric_data)

            print(
                f"Real metric scaling completed using "
                f"{len(real_metric_data)} episodes."
            )
            print(
                "Simulation metric skipped until its formula "
                "supports simulation features."
            )
        else:
            print(
                "Metric scaling skipped: no complete real "
                "episodes available."
            )

    # --------------------------------------------------------
    # 5. Summary
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)

    print(f"Classification episodes: {len(all_rows)}")
    print(f"Candidate features: {len(feature_cols)}")
    print(f"Model directory: {MODELS_DIR}")

    print("\nPipeline finished.")


if __name__ == "__main__":
    main()