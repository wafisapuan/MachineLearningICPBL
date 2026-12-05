"""Quick checks on synthetic data (no real dataset needed). Run: pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (  # noqa: E402
    ARM_JOINTS,
    FINGER_JOINTS,
    LEFT_JOINTS,
    SEQ_LEN,
    THUMB_JOINTS,
    action,
    state,
)
from src.features import FEATURE_FUNCTIONS, build_table, extract_features  # noqa: E402
from src.phases import detect_phases  # noqa: E402
from src.sequences import build_sequences, to_fixed_length  # noqa: E402


def fake_episode(n=300, grasp=(100, 200)) -> pd.DataFrame:
    """A smooth fake episode where the hand closes between frames grasp[0] and grasp[1]."""
    rng = np.random.default_rng(0)
    t = np.arange(n) / 30
    df = pd.DataFrame({"timestamp": t, "frame_index": np.arange(n)})
    for c in state(LEFT_JOINTS) + action(LEFT_JOINTS):
        df[c] = np.sin(t + rng.uniform(0, 3)) * 0.3
    for c in FINGER_JOINTS:
        g = np.zeros(n)
        g[grasp[0]:grasp[1]] = 1.57
        df["state." + c] = g
        df["action." + c] = g
    return df


def synthetic_augmented_episode() -> pd.DataFrame:
    """Apply deterministic timing, jitter, and magnitude changes without augment.py."""
    source = fake_episode(360, grasp=(100, 220))
    count = 288
    old = np.linspace(0, 1, len(source))
    new = np.linspace(0, 1, count)
    rng = np.random.default_rng(42)
    augmented = pd.DataFrame(index=np.arange(1000, 1000 + count))
    for column in source.columns:
        values = np.interp(new, old, source[column].to_numpy(dtype=float))
        if column.startswith(("state.", "action.")) and column != "timestamp":
            values *= 1.05
        if column.startswith("state.") and column != state([FINGER_JOINTS[0]])[0]:
            values += rng.normal(0, 0.001, count)
        augmented[column] = values

    start = float(source["timestamp"].iloc[0])
    duration = float(source["timestamp"].iloc[-1] - start)
    augmented["timestamp"] = np.linspace(start, start + duration * 0.6, count)
    return augmented.iloc[6:-6].copy()


def episode_with_grasps(n, intervals) -> pd.DataFrame:
    df = fake_episode(n, grasp=(0, 0))
    grip = np.zeros(n)
    for start, end in intervals:
        grip[start:end] = 1.57
    for joint in FINGER_JOINTS:
        df[state([joint])[0]] = grip
        df[action([joint])[0]] = grip
    return df


def test_phases_detected():
    ph = detect_phases(fake_episode())
    assert ph["grasp_idx"] == 100
    assert ph["release_idx"] == 199
    assert ph["n_grasps"] == 1


def test_hand_never_closes():
    ph = detect_phases(fake_episode(grasp=(0, 0)))
    assert ph["grasp_idx"] is None and ph["n_grasps"] == 0


def test_release_metrics_are_missing_without_a_completed_release():
    no_grasp = fake_episode(grasp=(0, 0))
    unmatched_grasp = fake_episode(grasp=(100, 300))

    no_grasp_phases = detect_phases(no_grasp)
    unmatched_phases = detect_phases(unmatched_grasp)
    assert no_grasp_phases["release_idx"] is None
    assert unmatched_phases["grasp_events"][-1]["release_idx"] is None
    assert unmatched_phases["release_idx"] is None
    for episode in [no_grasp, unmatched_grasp]:
        assert np.isnan(extract_features(episode)["release_speed"])
        assert np.isnan(extract_features(episode)["shoulder_settle_last1s"])
        assert np.isnan(extract_features(episode)["wrist_yaw_change_last1s"])
        assert np.isnan(extract_features(episode)["shoulder_total_motion_last1s"])
        assert np.isnan(extract_features(episode)["wrist_yaw_total_motion_last1s"])
        assert np.isnan(extract_features(episode)["thumb_carry_mean"])


def test_latest_completed_release_and_completed_thumb_intervals():
    df = episode_with_grasps(500, [(50, 100), (150, 200), (300, 500)])
    thumb_pitch = state([THUMB_JOINTS[1]])[0]
    df[thumb_pitch] = 0.0
    df.loc[50:99, thumb_pitch] = 1.0
    df.loc[150:199, thumb_pitch] = 2.0
    df.loc[300:499, thumb_pitch] = 1000.0
    df.loc[100:149, thumb_pitch] = 500.0
    df.loc[200:299, thumb_pitch] = 500.0

    oscillation = np.arange(31) % 2
    df.loc[169:199, state([ARM_JOINTS[0]])[0]] = oscillation
    df.loc[169:199, state([ARM_JOINTS[4]])[0]] = oscillation
    phases = detect_phases(df)
    features = extract_features(df)

    assert phases["release_idx"] == 199
    assert phases["release_grasp_idx"] == 150
    assert [event["release_idx"] for event in phases["grasp_events"]] == [99, 199, None]
    # oscillation 0,1,0,1,...,0: ends where it started -> net change 0, but 30 back-and-forth steps
    assert features["shoulder_settle_last1s"] == 0
    assert features["wrist_yaw_change_last1s"] == 0
    assert features["shoulder_total_motion_last1s"] == 30
    assert features["wrist_yaw_total_motion_last1s"] == 30
    assert features["thumb_carry_mean"] == pytest.approx(1.5)


def test_net_change_keeps_direction():
    df = episode_with_grasps(300, [(100, 200)])
    col = state([ARM_JOINTS[0]])[0]
    df[col] = 0.0
    df.loc[169:199, col] = np.linspace(0.0, -0.3, 31)   # arm still moving down when it lets go
    features = extract_features(df)
    assert features["shoulder_settle_last1s"] == pytest.approx(-0.3)
    assert features["shoulder_total_motion_last1s"] == pytest.approx(0.3)


def test_feature_table_shape():
    eps = {
        "real_000001": fake_episode(300),
        "real_000002": fake_episode(420),
    }

    labels = {
        "real_000001": 1,
        "real_000002": 0,
    }

    table = build_table(eps, labels)

    assert len(table) == 2
    assert table.shape[1] == len(FEATURE_FUNCTIONS) + 3
    assert set(table["domain"]) == {"real"}
    assert set(table["label"]) == {0, 1}
    
def test_fixed_length():
    assert to_fixed_length(fake_episode(377)).shape == (SEQ_LEN, len(LEFT_JOINTS))


def test_build_sequences():
    eps = {
        "a": fake_episode(300),
        "b": fake_episode(420)
    }

    X, ids = build_sequences(eps)

    assert X.shape == (2, SEQ_LEN, len(LEFT_JOINTS))
    assert ids == ["a", "b"]
    assert np.isfinite(X).all()


@pytest.mark.parametrize("n", [0, -1, 2.5, True])
def test_fixed_length_rejects_invalid_lengths(n):
    with pytest.raises(ValueError, match="positive integer"):
        to_fixed_length(fake_episode(), n)


def test_fixed_length_rejects_empty_missing_and_invalid_state_data():
    with pytest.raises(ValueError, match="at least one row"):
        to_fixed_length(pd.DataFrame())

    missing = fake_episode().drop(columns=state([LEFT_JOINTS[0]]))
    with pytest.raises(ValueError, match="Missing state columns"):
        to_fixed_length(missing)

    nonnumeric = fake_episode()
    column = state([LEFT_JOINTS[0]])[0]
    nonnumeric[column] = nonnumeric[column].astype(object)
    nonnumeric.loc[0, column] = "invalid"
    with pytest.raises(ValueError, match="finite numeric"):
        to_fixed_length(nonnumeric)

    nonfinite = fake_episode()
    nonfinite.loc[0, state([LEFT_JOINTS[0]])[0]] = np.inf
    with pytest.raises(ValueError, match="finite numeric"):
        to_fixed_length(nonfinite)


def test_build_sequences_empty_and_invalid_length():
    X, ids = build_sequences({}, n=17)
    assert X.shape == (0, 17, len(LEFT_JOINTS))
    assert ids == []
    with pytest.raises(ValueError, match="positive integer"):
        build_sequences({}, n=0)


@pytest.mark.parametrize(
    ("episode", "augmented"),
    [(fake_episode(), False), (synthetic_augmented_episode(), True)],
    ids=["raw", "synthetic-augmented"],
)
def test_raw_and_augmented_feature_sequence_integration(episode, augmented):
    if augmented:
        assert episode.index[0] > 0
        assert episode["timestamp"].diff().mean() < 1 / 30
        source = fake_episode(360, grasp=(100, 220))
        old = np.linspace(0, 1, len(source))
        new = np.linspace(0, 1, 288)
        expected = np.array([
            np.interp(new[6], old, source[column].to_numpy(dtype=float)) * 1.05
            for column in state(LEFT_JOINTS)
        ])
        actual = episode[state(LEFT_JOINTS)].iloc[0].to_numpy(dtype=float)
        assert np.all(np.abs(actual - expected) < 0.005)
        assert np.any(np.abs(actual - expected) > 1e-6)
        assert not np.allclose(actual, expected / 1.05)
    assert episode["timestamp"].is_monotonic_increasing

    features = extract_features(episode)
    expected_keys = [feature.__name__ for feature in FEATURE_FUNCTIONS]
    assert list(features) == expected_keys
    assert np.isfinite(list(features.values())).all()

    sequence = to_fixed_length(episode)
    X, ids = build_sequences({"episode": episode})
    assert sequence.shape == (SEQ_LEN, len(LEFT_JOINTS))
    assert X.shape == (1, SEQ_LEN, len(LEFT_JOINTS))
    assert ids == ["episode"]
    assert np.isfinite(sequence).all()
    assert np.isfinite(X).all()