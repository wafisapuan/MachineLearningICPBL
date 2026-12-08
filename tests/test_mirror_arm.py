"""Mirror test: the pipeline must give the same answer whichever arm did the task.

The TA said test data is "future" data: a real episode may come from a right-arm
operator and a sim episode from a left-arm one. To check this, we take a training
episode and mirror it: swap every left/right column and flip the sign of the roll
and yaw joints (a left arm and a right arm turn the opposite way on those joints;
pitch joints and fingers keep their sign). A mirrored episode is the same motion
done with the other arm, so it should get the same domain, features, success
probability, and score as the original.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Arm joints whose sign flips between the left and the right arm (roll and yaw).
# Shoulder roll/yaw and wrist roll flip in our data; wrist yaw is less clear.
# This list must match the one used by the left/right-arm fix in src/.
MIRROR_FLIP_JOINTS = ("sh_r", "sh_y", "wr_y", "wr_r")

_SIDE_SWAP = {"l_": "r_", "r_": "l_", "left_": "right_", "right_": "left_"}
_SIDE_RE = re.compile(r"^(left_|right_|l_|r_)")


def mirror_column(column: str) -> str:
    """Swap the side of one column name, e.g. state.l_sh_p -> state.r_sh_p."""
    prefix, dot, name = column.rpartition(".")
    match = _SIDE_RE.match(name)
    if not match:
        return column  # timestamp and other non-arm columns stay as they are
    side = match.group(1)
    return f"{prefix}{dot}{_SIDE_SWAP[side]}{name[len(side):]}"


def _joint(column: str) -> str:
    """Joint name without prefix and side, e.g. observation.state.l_sh_r -> sh_r."""
    name = column.rpartition(".")[2]
    return _SIDE_RE.sub("", name)


def mirror_episode(df: pd.DataFrame) -> pd.DataFrame:
    """Return the same episode done with the other arm."""
    out = df.copy()
    for column in out.columns:
        if _SIDE_RE.match(column.rpartition(".")[2]) and _joint(column) in MIRROR_FLIP_JOINTS:
            out[column] = -out[column]
    return out.rename(columns=mirror_column)


# --- The helper itself (no dataset needed) -----------------------------------

def _tiny_episode() -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": [0.0, 0.1],
        "observation.state.l_sh_p": [0.1, 0.2],
        "observation.state.l_sh_r": [0.3, 0.4],
        "observation.state.r_sh_r": [-0.5, -0.6],
        "action.l_wr_y": [0.7, 0.8],
        "observation.state.left_index": [0.0, 1.1],
        "state.l_hand_thumb_p": [0.0, 0.9],
    })


def test_mirror_swaps_sides():
    cols = list(mirror_episode(_tiny_episode()).columns)
    assert cols == [
        "timestamp",
        "observation.state.r_sh_p",
        "observation.state.r_sh_r",
        "observation.state.l_sh_r",
        "action.r_wr_y",
        "observation.state.right_index",
        "state.r_hand_thumb_p",
    ]


def test_mirror_flips_only_roll_and_yaw():
    out = mirror_episode(_tiny_episode())
    assert np.allclose(out["observation.state.r_sh_p"], [0.1, 0.2])        # pitch: same sign
    assert np.allclose(out["observation.state.r_sh_r"], [-0.3, -0.4])      # roll: flipped
    assert np.allclose(out["observation.state.l_sh_r"], [0.5, 0.6])        # other arm too
    assert np.allclose(out["action.r_wr_y"], [-0.7, -0.8])                 # yaw: flipped
    assert np.allclose(out["observation.state.right_index"], [0.0, 1.1])   # fingers: same
    assert np.allclose(out["state.r_hand_thumb_p"], [0.0, 0.9])            # thumb: same


def test_mirroring_twice_gives_the_original():
    df = _tiny_episode()
    pd.testing.assert_frame_equal(mirror_episode(mirror_episode(df)), df)
