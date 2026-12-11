"""Checks for src/cluster.py on fake feature tables (no real dataset needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import cluster  # noqa: E402


def fake_features(n_per_domain=30, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for domain in ("real", "sim"):
        cols = cluster.DOMAIN_SETTINGS[domain]["features"]
        for i in range(n_per_domain):
            group = i % 3  # three fake groups with different speeds
            row = {"episode": f"{domain}_{i:06d}", "domain": domain, "label": int(group > 0)}
            for c in cols:
                row[c] = rng.normal(group * 2.0, 0.3)
            if domain == "real":
                row["shoulder_settle_last1s"] = row.pop("settle_abs") * -1  # settle_abs is derived
            rows.append(row)
    return pd.DataFrame(rows)


def test_fit_and_predict_every_episode():
    features = fake_features()
    bundle = cluster.fit(features, save=False)
    assert set(bundle) == {"real", "sim"}
    pred = cluster.predict(features, bundle)
    assert len(pred) == len(features)
    assert pred["cluster_id"].between(0, 2).all()
    assert pred["cluster_name"].str.len().gt(0).all()


def test_clusters_ordered_slow_to_fast():
    features = fake_features()
    bundle = cluster.fit(features, save=False)
    pred = cluster.predict(features, bundle).merge(features, on="episode")
    speed = pred[pred["domain"] == "real"].groupby("cluster_id")["mean_speed"].mean()
    assert speed.is_monotonic_increasing


def test_label_not_used():
    features = fake_features()
    a = cluster.predict(features, cluster.fit(features, save=False))
    flipped = features.assign(label=1 - features["label"])
    b = cluster.predict(flipped, cluster.fit(flipped, save=False))
    assert (a["cluster_id"] == b["cluster_id"]).all()


def test_missing_values_and_unknown_domain():
    features = fake_features()
    bundle = cluster.fit(features, save=False)
    new = features.head(3).copy()
    new.loc[new.index[0], "duration"] = np.nan
    new.loc[new.index[2], "domain"] = "other"
    pred = cluster.predict(new, bundle)
    assert pred["cluster_id"].iloc[0] >= 0
    assert pred["cluster_id"].iloc[2] == -1


def test_describe_has_names_and_success_rate():
    features = fake_features()
    bundle = cluster.fit(features, save=False)
    table = cluster.describe(features, bundle, "sim")
    assert {"name", "n_episodes", "success_rate"} <= set(table.columns)
    assert table["n_episodes"].sum() == 30


def test_sim_clusters_ordered_by_release_finger_gap():
    features = fake_features()
    bundle = cluster.fit(features, save=False)
    pred = cluster.predict(features, bundle).merge(features, on="episode")
    gap = pred[pred["domain"] == "sim"].groupby("cluster_id")["fingers_gap_release"].mean()
    assert gap.is_monotonic_decreasing
