"""Tests for the quality score (src/metric.py), on small synthetic feature tables."""
import numpy as np
import pandas as pd
import pytest

from src import metric


@pytest.fixture(autouse=True)
def tmp_reference(tmp_path, monkeypatch):
    """Save the metric reference in a temp folder, never in models/."""
    monkeypatch.setattr(metric, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(metric, "REFERENCE_PATH", tmp_path / "metric_reference.json")


def _train():
    rng = np.random.default_rng(0)
    n = 20
    real = pd.DataFrame({
        "episode": [f"real_{i:06d}" for i in range(n)], "domain": "real",
        "shoulder_settle_last1s": rng.normal(0, 1, n), "duration": rng.uniform(9, 17, n),
        "thumb_carry_mean": rng.uniform(0, 1, n),
    })
    sim = pd.DataFrame({
        "episode": [f"sim_{i:06d}" for i in range(n)], "domain": "sim",
        "fingers_gap_release": rng.normal(-0.3, 0.1, n), "thumb_hold": rng.uniform(0, 0.3, n),
    })
    return pd.concat([real, sim], ignore_index=True)


def test_weights_add_up_to_one():
    for d, terms in metric.TERMS.items():
        assert metric.SUCCESS_WEIGHT[d] + sum(w for _, _, w in terms.values()) == pytest.approx(1)


def test_scores_between_0_and_100():
    train = _train()
    metric.fit_scaling(train)
    s = metric.score(train, np.random.default_rng(1).uniform(0, 1, len(train)))
    assert s.notna().all() and s.between(0, 100).all()


def test_higher_success_prob_gives_higher_score():
    train = _train()
    metric.fit_scaling(train)
    low = metric.score(train, np.full(len(train), 0.2))
    high = metric.score(train, np.full(len(train), 0.9))
    assert (high > low).all()


def test_better_feature_value_gives_higher_score():
    train = _train()
    metric.fit_scaling(train)
    ep = train[train.domain == "real"].iloc[[0, 0]].copy()
    ep["shoulder_settle_last1s"] = [-5.0, 5.0]          # lower is better
    s = metric.score(ep, [0.5, 0.5])
    assert s.iloc[0] > s.iloc[1]


def test_missing_value_counts_as_average():
    train = _train()
    metric.fit_scaling(train)
    ep = train[train.domain == "sim"].iloc[[0]].copy()
    ep["fingers_gap_release"] = np.nan
    b = metric.breakdown(ep, [0.5])
    assert b["release_smoothness_points"].iloc[0] == pytest.approx(100 * 0.30 * 0.5)
    assert b["score"].notna().all()


def test_missing_feature_column_drops_term_and_rescales():
    train = _train().drop(columns=["thumb_hold"])
    with pytest.warns(UserWarning, match="grasp_quality"):
        metric.fit_scaling(train)
    sim = train[train.domain == "sim"]
    s = metric.score(sim, np.ones(len(sim)))              # perfect prob, only 2 parts left
    assert s.between(0, 100).all() and s.max() <= 100


def test_no_domain_column_means_real():
    train = _train()
    real = train[train.domain == "real"].drop(columns=["domain"])
    metric.fit_scaling(real)
    b = metric.breakdown(real, np.full(len(real), 0.5))
    assert (b["domain"] == "real").all() and b["score"].notna().all()


def test_unknown_domain_scored_on_success_prob_only():
    train = _train()
    metric.fit_scaling(train)
    ep = train.iloc[[0]].copy()
    ep["domain"] = "other"
    assert metric.score(ep, [0.8]).iloc[0] == pytest.approx(80)


def test_breakdown_points_add_up_to_score():
    train = _train()
    metric.fit_scaling(train)
    b = metric.breakdown(train, np.full(len(train), 0.6))
    pts = b[[c for c in b.columns if c.endswith("_points")]].sum(axis=1)
    assert np.allclose(pts.round(1), b["score"])
    assert b["weakest"].notna().all()