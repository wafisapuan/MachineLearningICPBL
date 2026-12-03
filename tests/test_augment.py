"""Checks for src/augment.py on synthetic data (no dataset needed). Run: pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.augment import (  # noqa: E402
    augment,
    augment_training_set,
    columns,
    jitter,
    magnitude_scale,
    speed_change,
    time_shift,
    validate_episode,
)
from src.config import ARM_JOINTS, FINGER_JOINTS, LEFT_JOINTS, SEQ_LEN, action, state  # noqa: E402
from src.features import FEATURE_FUNCTIONS, extract_features  # noqa: E402
from src.phases import detect_phases  # noqa: E402
from src.sequences import build_sequences, to_fixed_length  # noqa: E402

METHODS = [jitter, speed_change, time_shift, magnitude_scale]


def real_episode(n=360, grasp=(120, 240), fps=30) -> pd.DataFrame:
    """Real-format episode (state.* / action.*), left hand closes between grasp frames."""
    r = np.random.default_rng(1)
    t = np.arange(n) / fps
    df = pd.DataFrame({"episode_index": 7, "frame_index": np.arange(n), "index": 1000 + np.arange(n),
                       "task_index": 0, "timestamp": t})
    for c in LEFT_JOINTS:
        wave = np.sin(t * 0.8 + r.uniform(0, 3)) * 0.4
        df["state." + c] = wave + r.normal(0, 0.002, n)
        df["action." + c] = wave
    for c in FINGER_JOINTS:
        g = np.zeros(n)
        g[grasp[0]:grasp[1]] = 1.57
        df["state." + c] = g
        df["action." + c] = g
    return df


def sim_episode(n=200, grasp=(40, 160), dt=0.1074) -> pd.DataFrame:
    """Sim/test-day format (observation.state.*), RIGHT hand does the task, ~9.3 fps."""
    r = np.random.default_rng(2)
    t = np.arange(n) * dt
    df = pd.DataFrame()
    for side, arm in (("l", "left"), ("r", "right")):
        for j in ["sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r"]:
            moves = 0.4 if side == "r" else 0.0
            wave = np.sin(t * 0.5 + r.uniform(0, 3)) * moves
            df[f"observation.state.{side}_{j}"] = wave + r.normal(0, 1e-4, n)
            df[f"action.{side}_{j}"] = wave
        for f in ["thumb", "thumb_aux", "index", "middle", "ring", "pinky"]:
            g = np.zeros(n)
            if side == "r":
                g[grasp[0]:grasp[1]] = 0.7
            df[f"observation.state.{arm}_{f}"] = g + r.normal(0, 1e-4, n)
            df[f"action.{arm}_{f}"] = g
    df["timestamp"], df["frame_index"] = t, np.arange(n)
    df["episode_index"], df["index"], df["task_index"] = 3, 500 + np.arange(n), 0
    return df


def check_contract(aug, original):
    """Akif's handoff: same columns, finite channels, strictly increasing timestamps."""
    validate_episode(aug, original)
    assert list(aug.columns) == list(original.columns)
    assert (aug.dtypes == original.dtypes).all()
    assert aug["timestamp"].is_monotonic_increasing and aug["timestamp"].diff().iloc[1:].gt(0).all()
    assert np.isfinite(aug[columns(aug)["joint"]].to_numpy(dtype=float)).all()
    assert list(aug.index) == list(range(len(aug)))
    assert list(aug["frame_index"]) == list(range(len(aug)))


@pytest.mark.parametrize("method", METHODS, ids=lambda m: m.__name__)
@pytest.mark.parametrize("make", [real_episode, sim_episode], ids=["real-format", "sim-format"])
def test_each_method_keeps_contract_and_does_not_mutate_input(method, make):
    df = make()
    before = df.copy()
    out = method(df, rng=np.random.default_rng(0))
    check_contract(out, df)
    pd.testing.assert_frame_equal(df, before)          # input untouched


@pytest.mark.parametrize("make", [real_episode, sim_episode], ids=["real-format", "sim-format"])
def test_sampling_interval_is_kept_in_seconds(make):
    df = make()
    dt = np.median(np.diff(df["timestamp"]))
    for method in METHODS:
        out = method(df, rng=np.random.default_rng(3))
        assert np.median(np.diff(out["timestamp"])) == pytest.approx(dt, rel=1e-6)
        assert out["timestamp"].iloc[0] == pytest.approx(df["timestamp"].iloc[0])


def test_jitter_only_touches_measured_channels():
    df = real_episode()
    out = jitter(df, rng=np.random.default_rng(0))
    assert np.allclose(out[action(LEFT_JOINTS)], df[action(LEFT_JOINTS)])
    assert not np.allclose(out[state(ARM_JOINTS)], df[state(ARM_JOINTS)])


def test_magnitude_scale_leaves_hand_alone_and_moves_state_and_action_together():
    df = real_episode()
    out = magnitude_scale(df, low=1.05, high=1.05, rng=np.random.default_rng(0))
    assert np.allclose(out[state(FINGER_JOINTS)], df[state(FINGER_JOINTS)])
    c = ARM_JOINTS[0]
    err_before = (df["state." + c] - df["action." + c]).abs().mean()
    err_after = (out["state." + c] - out["action." + c]).abs().mean()
    assert err_after == pytest.approx(err_before * 1.05, rel=1e-6)


def test_speed_change_changes_length_within_bounds():
    df = real_episode(300)
    for seed in range(10):
        out = speed_change(df, rng=np.random.default_rng(seed))
        assert 270 <= len(out) <= 330


@pytest.mark.parametrize("make", [real_episode, sim_episode], ids=["real-format", "sim-format"])
def test_time_shift_never_cuts_the_grasp(make):
    df = make()
    hand = [c for c in columns(df)["hand"] if c.startswith(("state.", "observation.state."))
            and any(f in c for f in ("index", "middle", "ring", "pinky"))]
    closed_before = (df[hand].abs().max(axis=1) > 0.3).sum()
    for seed in range(20):
        out = time_shift(df, max_seconds=5.0, rng=np.random.default_rng(seed))   # very aggressive
        assert (out[hand].abs().max(axis=1) > 0.3).sum() == closed_before


def test_augmented_copies_go_through_features_and_sequences():
    df = real_episode()
    ph = detect_phases(df)
    copies = augment(df, 8, rng=np.random.default_rng(0))
    assert len(copies) == 8
    for c in copies:
        check_contract(c, df)
        assert detect_phases(c)["n_grasps"] == ph["n_grasps"] == 1
        f = extract_features(c)
        assert list(f) == [fn.__name__ for fn in FEATURE_FUNCTIONS]
        assert np.isfinite(list(f.values())).all()
        assert to_fixed_length(c).shape == (SEQ_LEN, len(LEFT_JOINTS))
    X, ids = build_sequences({str(i): c for i, c in enumerate(copies)})
    assert X.shape == (8, SEQ_LEN, len(LEFT_JOINTS)) and np.isfinite(X).all()


def test_augment_is_reproducible_and_rejects_bad_k():
    df = real_episode()
    a = augment(df, 3, rng=np.random.default_rng(5))
    b = augment(df, 3, rng=np.random.default_rng(5))
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x, y)
    assert augment(df, 0) == []
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match="non-negative integer"):
            augment(df, bad)


def test_augment_training_set_only_uses_training_ids():
    eps = {"a": real_episode(), "b": real_episode(330), "c": real_episode(390)}
    labels = {"a": 1, "b": 0, "c": 1}
    out_eps, out_labels, groups = augment_training_set(eps, labels, ["a", "b"], k=2)
    assert set(out_eps) == {"a", "a_aug0", "a_aug1", "b", "b_aug0", "b_aug1"}   # "c" never appears
    assert out_labels["a_aug1"] == 1 and out_labels["b_aug0"] == 0
    assert groups == {"a": "a", "a_aug0": "a", "a_aug1": "a", "b": "b", "b_aug0": "b", "b_aug1": "b"}
    again, _, _ = augment_training_set(eps, labels, ["a", "b"], k=2)
    pd.testing.assert_frame_equal(out_eps["a_aug0"], again["a_aug0"])           # same seed -> same copies


def test_augment_training_set_refuses_unlabeled_or_unknown_ids():
    eps = {"a": real_episode()}
    with pytest.raises(ValueError, match="no label"):
        augment_training_set(eps, {"a": None}, ["a"], k=1)
    with pytest.raises(KeyError):
        augment_training_set(eps, {"a": 1}, ["zzz"], k=1)


def test_validate_episode_catches_broken_copies():
    df = real_episode()
    bad_time = df.copy()
    bad_time.loc[10, "timestamp"] = bad_time.loc[9, "timestamp"]
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_episode(bad_time, df)
    bad_val = df.copy()
    bad_val.loc[5, state([ARM_JOINTS[0]])[0]] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate_episode(bad_val, df)
    with pytest.raises(ValueError, match="columns"):
        validate_episode(df.drop(columns=["action." + ARM_JOINTS[0]]), df)
