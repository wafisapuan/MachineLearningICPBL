"""Thumb column mapping between the 1st (real) and 2nd (sim) formats, per the TA's Dec 8 answer:
thumb_y (rotation) -> thumb_aux, thumb_p (bending) -> thumb, for both hands."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.load import normalize_columns  # noqa: E402


def test_real_thumb_columns_map_to_the_ta_correspondence():
    df = pd.DataFrame({c: [0.0] for c in [
        "state.l_hand_thumb_y", "state.l_hand_thumb_p", "action.l_hand_thumb_y", "action.l_hand_thumb_p",
        "state.r_hand_thumb_y", "state.r_hand_thumb_p"]})
    cols = set(normalize_columns(df).columns)
    assert {"observation.state.left_thumb_aux", "observation.state.left_thumb",
            "action.left_thumb_aux", "action.left_thumb",
            "observation.state.right_thumb_aux", "observation.state.right_thumb"} == cols


def test_thumb_bending_keeps_its_values():
    df = pd.DataFrame({"state.l_hand_thumb_y": [1.4, 1.4], "state.l_hand_thumb_p": [0.0, 1.1]})
    out = normalize_columns(df)
    assert np.allclose(out["observation.state.left_thumb"], [0.0, 1.1])      # bending
    assert np.allclose(out["observation.state.left_thumb_aux"], [1.4, 1.4])  # rotation