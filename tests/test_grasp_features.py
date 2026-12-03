"""Checks for src/grasp_features.py on synthetic sim-format episodes (no dataset needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.grasp_features import active_side, bad_grasp_flag, fingers_on_object, thumb_hold  # noqa: E402

FINGERS = ["index", "middle", "ring", "pinky"]


def sim_episode(hold=(0.6, 0.6, 0.6, 0.6), thumb=0.0, n=200, grasp=(50, 150), dt=0.1074):
    """Sim format, right hand grips between grasp rows with the given finger/thumb closures."""
    t = np.arange(n) * dt
    df = pd.DataFrame({"timestamp": t})
    for side in ("left", "right"):
        for f, h in zip(FINGERS, hold):
            g = np.zeros(n)
            if side == "right":
                g[grasp[0]:grasp[1]] = h
            df[f"observation.state.{side}_{f}"] = g
            df[f"action.{side}_{f}"] = np.where(g > 0, 1.4, 0.0)
        th = np.zeros(n)
        if side == "right":
            th[grasp[0]:grasp[1]] = thumb
        df[f"observation.state.{side}_thumb"] = th
    return df


PH = {"grasp_idx": 50, "release_idx": 149, "release_grasp_idx": 50, "domain": "sim"}


def test_active_side_is_the_hand_that_grips():
    assert active_side(sim_episode()) == "right"


def test_good_grasp():
    df = sim_episode(hold=(0.55, 0.6, 0.6, 0.62), thumb=0.0)
    assert fingers_on_object(df, PH) == 4
    assert thumb_hold(df, PH) == pytest.approx(0.0)
    assert bad_grasp_flag(df, PH) == 0


def test_only_one_finger_on_the_cube():
    df = sim_episode(hold=(0.5, 1.08, 0.95, 0.9))          # like sim episode 34
    assert fingers_on_object(df, PH) == 1
    assert bad_grasp_flag(df, PH) == 1


def test_pinched_with_the_thumb():
    df = sim_episode(hold=(0.6, 0.6, 0.6, 1.1), thumb=0.55)  # like sim episode 53
    assert thumb_hold(df, PH) == pytest.approx(0.55)
    assert fingers_on_object(df, PH) == 3
    assert bad_grasp_flag(df, PH) == 1


def test_uses_the_final_grasp_only():
    df = sim_episode(hold=(1.1, 1.1, 1.1, 1.1), grasp=(20, 40))   # first try: missed completely
    for f, h in zip(FINGERS, (0.6, 0.6, 0.6, 0.6)):
        df.loc[80:149, f"observation.state.right_{f}"] = h          # second try: good grasp
    ph = {"grasp_idx": 20, "release_idx": 149, "release_grasp_idx": 80, "domain": "sim"}
    assert fingers_on_object(df, ph) == 4


def test_missing_for_real_domain_and_incomplete_grasps():
    df = sim_episode()
    assert np.isnan(thumb_hold(df, {**PH, "domain": "real"}))
    assert np.isnan(fingers_on_object(df, {"grasp_idx": None, "release_idx": None}))
    assert np.isnan(bad_grasp_flag(df, {"grasp_idx": 50, "release_idx": None}))
