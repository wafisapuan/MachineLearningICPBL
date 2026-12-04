"""Sim grasp-quality features. Owner: Imran

Targets the sim "bad grasp" failure type (video analysis: eps 11, 14, 23, 25, 34, 40, 53, 55):
the cube is pinched at the fingertips or held by only 1–2 fingers instead of sitting in the hand.

How the sim hand behaves (checked on the 35 sim training episodes):
  - While holding, the robot commands every finger to ~1.4 rad, past the finger's
    physical limit (SIM_FINGER_LIMIT = 1.1 rad, the largest closure seen in any sim finger).
  - A finger that touches the cube is stopped by it at ~0.5–0.65 rad.
  - A finger that misses the cube keeps closing to ~0.9–1.1 rad.
  - In a normal grasp the thumb stays open (~0); when the cube is pinched, the thumb closes.

Both features use the FINAL grasp (the grasp that ends in the release), skip the first and
last 0.3 s of it (fingers still moving), and work in seconds, so the frame rate doesn't matter.
They return NaN for real-domain episodes (the bottle grasp works differently) and when the
hand never completes a grasp → release.

Signature matches src/features.py: f(df, ph) -> float, where ph comes from detect_phases().
To use them, add to FEATURE_FUNCTIONS in src/features.py:
    from src.grasp_features import thumb_hold, fingers_on_object
"""
import numpy as np
import pandas as pd

SIM_FINGER_LIMIT = 1.1     # rad: max closure of a sim finger joint
ON_OBJECT_FRAC = 0.8       # a finger below 80% of the limit is being stopped by the object
TRIM_S = 0.3               # seconds skipped at both ends of the hold

STATE_PREFIXES = ("observation.state.", "state.")
FINGERS = ("index", "middle", "ring", "pinky")
SIDES = {"right": ("right_", "r_hand_"), "left": ("left_", "l_hand_")}


def _state_col(df: pd.DataFrame, side: str, part: str):
    """Find the state column for one finger of one hand, in either naming style."""
    for prefix in STATE_PREFIXES:
        for side_word in SIDES[side]:
            col = f"{prefix}{side_word}{part}"
            if col in df.columns:
                return col
    return None


def active_side(df: pd.DataFrame) -> str:
    """'right' or 'left': the hand whose four fingers move the most (the hand doing the task)."""
    spans = {}
    for side in SIDES:
        cols = [_state_col(df, side, f) for f in FINGERS]
        cols = [c for c in cols if c is not None]
        spans[side] = float(np.ptp(df[cols].to_numpy(dtype=float), axis=0).mean()) if cols else -1.0
    return max(spans, key=spans.get)


def _hold_rows(df: pd.DataFrame, ph: dict):
    """Row positions of the final grasp's steady part, or None if there is no completed grasp."""
    if ph.get("domain") == "real":
        return None
    start = ph.get("release_grasp_idx", ph.get("grasp_idx"))
    end = ph.get("release_idx")
    if start is None or end is None or end <= start:
        return None
    t = df["timestamp"].to_numpy(dtype=float)
    rows = np.arange(start, end + 1)
    steady = rows[(t[rows] >= t[start] + TRIM_S) & (t[rows] <= t[end] - TRIM_S)]
    return steady if len(steady) >= 3 else rows


def thumb_hold(df: pd.DataFrame, ph: dict) -> float:
    """Mean thumb closure (rad) while holding.
    ~0 = cube sits in the hand (12 of 13 sim successes); > 0.1 = the cube is pinched
    and the thumb has to close (3 of 6 bad grasps). AUC 0.90 bad grasp vs success."""
    rows = _hold_rows(df, ph)
    col = _state_col(df, active_side(df), "thumb")
    if rows is None or col is None:
        return np.nan
    return float(df[col].to_numpy(dtype=float)[rows].mean())


def fingers_on_object(df: pd.DataFrame, ph: dict) -> float:
    """How many of the 4 fingers are stopped by the object while holding (0–4).
    A finger that misses the cube closes to its limit; one that touches it stops early.
    Successes: median 3; bad grasps: median 2 (eps 25 and 34: only 1). AUC 0.76."""
    rows = _hold_rows(df, ph)
    cols = [_state_col(df, active_side(df), f) for f in FINGERS]
    if rows is None or any(c is None for c in cols):
        return np.nan
    hold = df[cols].to_numpy(dtype=float)[rows].mean(axis=0)
    return float((hold < ON_OBJECT_FRAC * SIM_FINGER_LIMIT).sum())


def bad_grasp_flag(df: pd.DataFrame, ph: dict) -> float:
    """1 if the grasp looks bad (thumb pinching > 0.1 rad, or at most 1 finger on the object).
    Rule check on the sim training episodes: flags 5 of 6 bad grasps and 1 of 13 successes.
    Meant for explanation / scoring / checking clusters, not as a tuned classifier input."""
    th, n = thumb_hold(df, ph), fingers_on_object(df, ph)
    if np.isnan(th) or np.isnan(n):
        return np.nan
    return float(th > 0.1 or n <= 1)
