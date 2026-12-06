"""Checks for the sim release-phase features in src/features.py (synthetic episodes, no dataset)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import SIM_CONFIG  # noqa: E402
from src.features import extract_sim_features, sim_fingers_gap_release  # noqa: E402
from src.phases import detect_phases  # noqa: E402

DT = 0.1074  # ~9.3 fps, like the sim recordings


def sim_episode(lag_frames=1, n=200, grasp=(50, 150), closed=True):
    """Right hand grips between the grasp rows, then gets the "open" command.

    The fingers follow the command after `lag_frames` frames, so a larger lag gives a
    more negative commanded - actual gap around release.
    """
    t = np.arange(n) * DT
    df = pd.DataFrame({"timestamp": t})
    for j in SIM_CONFIG["arm_joints"]:
        df[f"observation.state.{j}"] = np.sin(t + len(j))
        df[f"action.{j}"] = np.sin(t + len(j))
    command = np.zeros(n)
    if closed:
        command[grasp[0]:grasp[1]] = 0.6
    for f in SIM_CONFIG["finger_joints"]:
        state = np.roll(command, lag_frames)  # the finger follows the command late
        state[:lag_frames] = 0.0
        df[f"action.{f}"] = command
        df[f"observation.state.{f}"] = state
    for th in SIM_CONFIG["thumb_joints"]:
        df[f"action.{th}"] = 0.0
        df[f"observation.state.{th}"] = 0.0
    return df


def _gap(df):
    return sim_fingers_gap_release(df, {**detect_phases(df, "sim"), "domain": "sim"})


def test_release_is_found_in_a_sim_episode():
    ph = detect_phases(sim_episode(), "sim")
    assert ph["release_idx"] is not None


def test_lagging_fingers_give_a_more_negative_gap():
    quick, slow = _gap(sim_episode(lag_frames=1)), _gap(sim_episode(lag_frames=4))
    assert quick < 0 and slow < 0
    assert slow < quick


def test_no_release_gives_nan():
    assert np.isnan(_gap(sim_episode(closed=False)))


def test_sim_table_has_the_release_features():
    row = extract_sim_features(sim_episode())
    assert {"fingers_gap_release", "thumb_hold"} <= set(row)
    assert np.isfinite(row["fingers_gap_release"])
    assert row["thumb_hold"] == pytest.approx(0.0)