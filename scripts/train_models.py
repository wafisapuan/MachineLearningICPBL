"""Train all demo models from results/features.csv and save them to models/.

    python scripts/train_models.py

Uses the CURRENT versions of classify.py, cluster.py and metric.py, so it works
from day 1 with the baselines and keeps working as each owner improves their part.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classify, cluster, metric  # noqa: E402
from src.config import FEATURES_CSV, MODELS_DIR  # noqa: E402

if __name__ == "__main__":
    MODELS_DIR.mkdir(exist_ok=True)
    all_rows = pd.read_csv(FEATURES_CSV, dtype={"episode": str})
    F = all_rows.dropna()                       # cluster / metric still need complete rows
    feature_cols = [c for c in all_rows.columns if c not in ("episode", "label")]

    classify.train(all_rows, feature_cols)      # the classifier fills missing values itself
    cluster.fit(F, feature_cols)
    metric.fit_scaling(F)
    print(f"Trained on {len(all_rows)} episodes (classifier) / {len(F)} complete rows (cluster, metric), "
          f"{len(feature_cols)} features. Models saved to {MODELS_DIR}/")
