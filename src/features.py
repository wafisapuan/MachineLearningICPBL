"""Domain-specific feature extraction: one episode -> one row of numbers.

Owner: Akif (core features + merging).

Real data:
    Existing left-arm and left-hand features, including phase-based features.

Simulation data:
    Right-arm and right-hand features, without assuming that real-data
    grasp/release phase detection works for simulation.

How to add a feature:
  1. Write a feature function.
  2. Add it to the appropriate domain's feature registry.
  3. Run python scripts/build_features.py
"""

import numpy as np
import pandas as pd
from src.load import normalize_active_arm

from src.config import (
    REAL_CONFIG,
    SIM_CONFIG,
    ARM_JOINTS,
    FINGER_JOINTS,
    THUMB_JOINTS,
    state,
    action,
)
from src.phases import detect_phases
from src.grasp_features import thumb_hold


# =====================================================================
# Shared helpers
# =====================================================================

def _timestamps(df: pd.DataFrame) -> np.ndarray:
    """Return episode timestamps in seconds."""
    if "timestamp" not in df.columns:
        raise ValueError("Missing timestamp column")

    timestamps = pd.to_numeric(
        df["timestamp"], errors="coerce"
    ).to_numpy(dtype=float)

    if not np.isfinite(timestamps).all():
        raise ValueError("Invalid or missing timestamps")

    if len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0):
        raise ValueError("Timestamps must be strictly increasing")

    return timestamps


def _numeric_array(df: pd.DataFrame, columns: list) -> np.ndarray:
    """Read columns as numeric values and reject missing/invalid values."""
    missing = [col for col in columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    values = df[columns].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(f"Invalid or missing values in columns: {columns}")

    return values



def _domain_columns(
    config: dict,
    kind: str,
    joints: list,
    df: pd.DataFrame | None = None,
) -> list:
    """Build column names, supporting both old and standardized schemas."""

    if kind == "state":
        prefix = config["state_prefix"]
    elif kind == "action":
        prefix = config["action_prefix"]
    else:
        raise ValueError(f"Unknown column kind: {kind}")

    columns = [prefix + joint for joint in joints]

    if df is None or config is not REAL_CONFIG:
        return columns

    # Resolve old real-data state columns into the standardized schema.
    if kind == "state":
        mapping = {
            "l_hand_index": "left_index",
            "l_hand_middle": "left_middle",
            "l_hand_ring": "left_ring",
            "l_hand_pinky": "left_pinky",
            "l_hand_thumb_y": "left_thumb_aux",   # rotation (TA, Dec 8)
            "l_hand_thumb_p": "left_thumb",       # bending
        }

        standardized = [
            "observation.state." + mapping.get(joint, joint)
            for joint in joints
        ]

        if all(column in df.columns for column in standardized):
            return standardized

    if all(column in df.columns for column in columns):
        return columns

    return columns


def _timestamp_arm_speed(
    df: pd.DataFrame,
    config: dict,
) -> np.ndarray:
    """Summed absolute arm-joint velocity per frame, using actual timestamps."""
    if len(df) < 2:
        return np.array([], dtype=float)

    columns = _domain_columns(config, "state", config["arm_joints"], df)

    arm = _numeric_array(df, columns)
    timestamps = _timestamps(df)

    intervals = np.diff(timestamps)

    return np.abs(np.diff(arm, axis=0)).sum(axis=1) / intervals


def t(df: pd.DataFrame, idx) -> float:
    """Elapsed time in seconds from the first frame."""
    if idx is None or df.empty:
        return np.nan

    timestamps = _timestamps(df)
    return float(timestamps[idx] - timestamps[0])


def _duration(df: pd.DataFrame) -> float:
    if df.empty:
        return np.nan

    timestamps = _timestamps(df)
    return float(timestamps[-1] - timestamps[0])


# =====================================================================
# REAL DATA — existing feature pipeline
# =====================================================================

def arm_speed(df: pd.DataFrame) -> np.ndarray:
    """Summed absolute left-arm joint velocity per frame."""
    return _timestamp_arm_speed(df, REAL_CONFIG)


# ---------- Akif: core features ----------

def duration(df, ph):
    return _duration(df)


def reach_time(df, ph):
    return t(df, ph["grasp_idx"])


def carry_time(df, ph):
    if ph["grasp_idx"] is None or ph["release_idx"] is None:
        return np.nan

    return t(df, ph["release_idx"]) - t(df, ph["grasp_idx"])


def mean_speed(df, ph):
    speeds = arm_speed(df)
    return float(speeds.mean()) if len(speeds) else np.nan


def max_speed(df, ph):
    speeds = arm_speed(df)
    return float(speeds.max()) if len(speeds) else np.nan


def track_err(df, ph):
    s = _numeric_array(df, state(ARM_JOINTS))
    a = _numeric_array(df, action(ARM_JOINTS))
    return float(np.abs(s - a).mean())


def return_track_err(df, ph):
    """Mean command-following error during the return phase."""
    if ph["open_idx"] is None:
        return np.nan

    start = ph["open_idx"]

    s = _numeric_array(
        df.iloc[start:], state(ARM_JOINTS)
    )
    a = _numeric_array(
        df.iloc[start:], action(ARM_JOINTS)
    )

    return float(np.abs(s - a).mean())


def return_time(df, ph):
    if ph["open_idx"] is None:
        return np.nan

    return t(df, -1) - t(df, ph["open_idx"])


def reach_ratio(df, ph):
    total = duration(df, ph)

    if total <= 0 or ph["grasp_idx"] is None:
        return np.nan

    return reach_time(df, ph) / total


def carry_speed(df, ph):
    start = ph["grasp_idx"]
    end = ph["release_idx"]

    if start is None or end is None:
        return np.nan

    speeds = arm_speed(df)
    phase_speeds = speeds[start:end]

    if len(phase_speeds) == 0:
        return np.nan

    return float(phase_speeds.mean())


def path_length(df, ph):
    if len(df) < 2:
        return 0.0

    arm = _numeric_array(df, state(ARM_JOINTS))
    movement = np.abs(np.diff(arm, axis=0))

    return float(movement.sum())


def max_track_err(df, ph):
    s = _numeric_array(df, state(ARM_JOINTS))
    a = _numeric_array(df, action(ARM_JOINTS))

    return float(np.abs(s - a).max())


def shoulder_roll_movement(df, ph):
    """Total absolute shoulder roll movement during grasp-to-release."""
    if ph["grasp_idx"] is None or ph["release_idx"] is None:
        return np.nan

    col = state(["l_sh_r"])[0]
    start = ph["grasp_idx"]
    end = ph["release_idx"]

    movement = pd.to_numeric(
        df[col].iloc[start:end + 1], errors="coerce"
    ).diff().abs().sum()

    return float(movement)


# ---------- Imran: success/fail separating features ----------

def n_grasps(df, ph):
    return ph["n_grasps"]


def grip_hold_mean(df, ph):
    """Mean finger closure during the completed grasp-to-release interval."""
    if ph["grasp_idx"] is None or ph["release_idx"] is None:
        return np.nan

    fingers = _numeric_array(
        df.iloc[ph["grasp_idx"]:ph["release_idx"] + 1],
        state(FINGER_JOINTS),
    )

    return float(fingers.mean())


def sh_r_at_grasp(df, ph):
    """Shoulder roll at the moment the hand closes."""
    if ph["grasp_idx"] is None:
        return np.nan

    col = state(["l_sh_r"])[0]

    return float(
        pd.to_numeric(df[col], errors="coerce").iloc[ph["grasp_idx"]]
    )


def carry_err_max(df, ph):
    """Largest summed arm command-following error during carrying."""
    if ph["grasp_idx"] is None or ph["release_idx"] is None:
        return np.nan

    a, b = ph["grasp_idx"], ph["release_idx"] + 1

    s = _numeric_array(
        df.iloc[a:b], state(ARM_JOINTS)
    )
    commands = _numeric_array(
        df.iloc[a:b], action(ARM_JOINTS)
    )

    err = np.abs(s - commands)

    return float(err.sum(axis=1).max())


# ---------- Wafi: release quality features ----------

RELEASE_WINDOW = 15   # frames = 0.5 seconds at 30 FPS
SETTLE_WINDOW = 30    # frames = 1.0 second at 30 FPS


def release_speed(df, ph):
    """Mean arm speed within ±0.5 seconds of hand opening."""
    if ph["release_idx"] is None:
        return np.nan

    speeds = arm_speed(df)
    r = ph["release_idx"]

    return float(
        speeds[max(r - RELEASE_WINDOW, 0):r + RELEASE_WINDOW].mean()
    )


def _last1s_window(ph):
    """Last 1 second before release, within the completed grasp."""
    r = ph["release_idx"]

    return max(
        r - SETTLE_WINDOW,
        ph["release_grasp_idx"],
    ), r


def shoulder_settle_last1s(df, ph):
    """Net shoulder pitch change during the last 1 second before release."""
    if ph["release_idx"] is None or ph["release_grasp_idx"] is None:
        return np.nan

    x = pd.to_numeric(
        df[state([ARM_JOINTS[0]])[0]], errors="coerce"
    ).to_numpy()

    start, r = _last1s_window(ph)

    return float(x[r] - x[start])


def wrist_yaw_change_last1s(df, ph):
    """Net wrist yaw change during the last 1 second before release."""
    if ph["release_idx"] is None or ph["release_grasp_idx"] is None:
        return np.nan

    x = pd.to_numeric(
        df[state([ARM_JOINTS[4]])[0]], errors="coerce"
    ).to_numpy()

    start, r = _last1s_window(ph)

    return float(x[r] - x[start])


def shoulder_total_motion_last1s(df, ph):
    """Total absolute shoulder pitch movement during the last second."""
    if ph["release_idx"] is None or ph["release_grasp_idx"] is None:
        return np.nan

    x = pd.to_numeric(
        df[state([ARM_JOINTS[0]])[0]], errors="coerce"
    ).to_numpy()

    start, r = _last1s_window(ph)

    return float(np.abs(np.diff(x[start:r + 1])).sum())


def wrist_yaw_total_motion_last1s(df, ph):
    """Total absolute wrist yaw movement during the last second."""
    if ph["release_idx"] is None or ph["release_grasp_idx"] is None:
        return np.nan

    x = pd.to_numeric(
        df[state([ARM_JOINTS[4]])[0]], errors="coerce"
    ).to_numpy()

    start, r = _last1s_window(ph)

    return float(np.abs(np.diff(x[start:r + 1])).sum())


def thumb_carry_mean(df, ph):
    """Mean thumb pitch across completed grasp-to-release intervals."""
    completed = [
        event for event in ph["grasp_events"]
        if event["release_idx"] is not None
    ]

    if not completed:
        return np.nan

    x = pd.to_numeric(
        df[state([THUMB_JOINTS[1]])[0]], errors="coerce"
    ).to_numpy()

    intervals = [
        x[event["grasp_idx"]:event["release_idx"] + 1]
        for event in completed
    ]

    return float(np.concatenate(intervals).mean())


REAL_FEATURE_FUNCTIONS = [
    duration,
    reach_time,
    carry_time,
    return_time,
    reach_ratio,
    mean_speed,
    max_speed,
    carry_speed,
    path_length,
    track_err,
    max_track_err,
    n_grasps,
    grip_hold_mean,
    sh_r_at_grasp,
    carry_err_max,
    release_speed,
    shoulder_settle_last1s,
    wrist_yaw_change_last1s,
    thumb_carry_mean,
    shoulder_roll_movement,
    return_track_err,
    shoulder_total_motion_last1s,
    wrist_yaw_total_motion_last1s,
]

# Backward-compatible registry name.
FEATURE_FUNCTIONS = REAL_FEATURE_FUNCTIONS

def _with_legacy_real_aliases(df: pd.DataFrame) -> pd.DataFrame:
    """Add legacy state.* aliases for standardized real-data columns."""
    result = df.copy()

    joint_mapping = {
        "left_index": "l_hand_index",
        "left_middle": "l_hand_middle",
        "left_ring": "l_hand_ring",
        "left_pinky": "l_hand_pinky",
        "left_thumb": "l_hand_thumb_p",       # bending (TA, Dec 8)
        "left_thumb_aux": "l_hand_thumb_y",   # rotation
    }

    # Add aliases for real arm joints.
    for joint in REAL_CONFIG["arm_joints"]:
        standard = f"observation.state.{joint}"
        legacy = f"state.{joint}"

        if standard in result.columns and legacy not in result.columns:
            result[legacy] = result[standard]

    # Add aliases for real hand joints.
    for standard_joint, legacy_joint in joint_mapping.items():
        standard = f"observation.state.{standard_joint}"
        legacy = f"state.{legacy_joint}"

        if standard in result.columns and legacy not in result.columns:
            result[legacy] = result[standard]

    return result


def extract_real_features(df: pd.DataFrame) -> dict:
    """Extract real-data features after active-arm normalization."""

    df = normalize_active_arm(df, "real")
    df = _with_legacy_real_aliases(df)

    ph = detect_phases(df)

    return {
        feature.__name__: feature(df, ph)
        for feature in REAL_FEATURE_FUNCTIONS
    }


# =====================================================================
# SIMULATION DATA — separate right-arm feature pipeline
# =====================================================================

def sim_duration(df):
    return _duration(df)


def sim_mean_speed(df):
    speeds = _timestamp_arm_speed(df, SIM_CONFIG)
    return float(speeds.mean()) if len(speeds) else np.nan


def sim_max_speed(df):
    speeds = _timestamp_arm_speed(df, SIM_CONFIG)
    return float(speeds.max()) if len(speeds) else np.nan


def sim_path_length(df):
    if len(df) < 2:
        return 0.0

    columns = _domain_columns(
        SIM_CONFIG, "state", SIM_CONFIG["arm_joints"]
    )

    arm = _numeric_array(df, columns)

    return float(np.abs(np.diff(arm, axis=0)).sum())


def sim_track_err(df):
    state_columns = _domain_columns(
        SIM_CONFIG, "state", SIM_CONFIG["arm_joints"]
    )
    action_columns = _domain_columns(
        SIM_CONFIG, "action", SIM_CONFIG["arm_joints"]
    )

    s = _numeric_array(df, state_columns)
    a = _numeric_array(df, action_columns)

    return float(np.abs(s - a).mean())


def sim_max_track_err(df):
    state_columns = _domain_columns(
        SIM_CONFIG, "state", SIM_CONFIG["arm_joints"]
    )
    action_columns = _domain_columns(
        SIM_CONFIG, "action", SIM_CONFIG["arm_joints"]
    )

    s = _numeric_array(df, state_columns)
    a = _numeric_array(df, action_columns)

    return float(np.abs(s - a).max())


def sim_finger_closure_mean(df):
    """Mean closure across the four active right fingers."""
    columns = _domain_columns(
        SIM_CONFIG, "state", SIM_CONFIG["finger_joints"]
    )

    fingers = _numeric_array(df, columns)

    return float(fingers.mean())


def sim_finger_closure_max(df):
    """Maximum closure value across the four active right fingers."""
    columns = _domain_columns(
        SIM_CONFIG, "state", SIM_CONFIG["finger_joints"]
    )

    fingers = _numeric_array(df, columns)

    return float(fingers.max())


def sim_finger_action_state_gap_mean(df):
    """Mean absolute action-state gap across the four right fingers."""
    state_columns = _domain_columns(
        SIM_CONFIG, "state", SIM_CONFIG["finger_joints"]
    )
    action_columns = _domain_columns(
        SIM_CONFIG, "action", SIM_CONFIG["finger_joints"]
    )

    s = _numeric_array(df, state_columns)
    a = _numeric_array(df, action_columns)

    return float(np.abs(a - s).mean())


def sim_finger_action_state_gap_max(df):
    """Maximum absolute action-state gap across the four right fingers."""
    state_columns = _domain_columns(
        SIM_CONFIG, "state", SIM_CONFIG["finger_joints"]
    )
    action_columns = _domain_columns(
        SIM_CONFIG, "action", SIM_CONFIG["finger_joints"]
    )

    s = _numeric_array(df, state_columns)
    a = _numeric_array(df, action_columns)

    return float(np.abs(a - s).max())


def sim_index_action_state_gap_mean(df):
    """Mean absolute action-state gap for the right index finger."""
    state_col = _domain_columns(
        SIM_CONFIG, "state", ["right_index"]
    )
    action_col = _domain_columns(
        SIM_CONFIG, "action", ["right_index"]
    )

    s = _numeric_array(df, state_col)
    a = _numeric_array(df, action_col)

    return float(np.abs(a - s).mean())


# --- Release-phase features (Wafi). Need the sim release from detect_phases(df, "sim"). ---

SIM_RELEASE_WINDOW_S = 0.5   # seconds before and after the release


def sim_fingers_gap_release(df, ph):
    """Mean (commanded - actual) position of the 4 right fingers, +-0.5 s around release.

    Videos: the cube spins when the fingers lag behind the "open" command, which is the
    official sim fail rule. Negative = fingers lag; closer to 0 = fingers follow the command.
    Training medians: success -0.22, fail -0.33 (AUC 0.71, p = 0.042).
    NaN if no release is found.
    """
    r = ph.get("release_idx")
    if r is None:
        return np.nan

    t = _timestamps(df)
    window = (t >= t[r] - SIM_RELEASE_WINDOW_S) & (t <= t[r] + SIM_RELEASE_WINDOW_S)

    s = _numeric_array(df, _domain_columns(SIM_CONFIG, "state", SIM_CONFIG["finger_joints"]))
    a = _numeric_array(df, _domain_columns(SIM_CONFIG, "action", SIM_CONFIG["finger_joints"]))

    return float((a - s)[window].mean())


def sim_thumb_hold(df, ph):
    """Mean thumb closure while holding the cube (Imran, src/grasp_features.py).

    Videos: in bad grasps the cube is pinched at the fingertips and the thumb closes.
    """
    return thumb_hold(df, ph)


SIM_FEATURE_FUNCTIONS = [
    sim_duration,
    sim_mean_speed,
    sim_max_speed,
    sim_path_length,
    sim_track_err,
    sim_max_track_err,
    sim_finger_closure_mean,
    sim_finger_closure_max,
    sim_finger_action_state_gap_mean,
    sim_finger_action_state_gap_max,
    sim_index_action_state_gap_mean,
    sim_fingers_gap_release,
    sim_thumb_hold,
]



def extract_sim_features(df: pd.DataFrame) -> dict:
    """Extract simulation features after active-arm normalization."""

    df = normalize_active_arm(df, "sim")

    ph = {**detect_phases(df, "sim"), "domain": "sim"}

    return {
        # Shared feature names
        "duration": sim_duration(df),
        "mean_speed": sim_mean_speed(df),
        "max_speed": sim_max_speed(df),
        "path_length": sim_path_length(df),
        "track_err": sim_track_err(df),
        "max_track_err": sim_max_track_err(df),

        # Simulation-specific features
        "finger_closure_mean": sim_finger_closure_mean(df),
        "finger_closure_max": sim_finger_closure_max(df),
        "finger_action_state_gap_mean": sim_finger_action_state_gap_mean(df),
        "finger_action_state_gap_max": sim_finger_action_state_gap_max(df),
        "index_action_state_gap_mean": sim_index_action_state_gap_mean(df),

        # Release-phase features
        "fingers_gap_release": sim_fingers_gap_release(df, ph),
        "thumb_hold": sim_thumb_hold(df, ph),
    }


# =====================================================================
# Domain-aware entry point and shared feature table
# =====================================================================

def extract_features(
    df: pd.DataFrame,
    domain: str = "real",
) -> dict:
    """Select the correct feature pipeline for an episode."""
    if domain == "real":
        return extract_real_features(df)

    if domain == "sim":
        return extract_sim_features(df)

    raise ValueError(f"Unknown dataset domain: {domain}")


def _episode_domain(episode_id: str) -> str:
    """Get the domain from a domain-prefixed episode ID."""
    if episode_id.startswith("real_"):
        return "real"

    if episode_id.startswith("sim_"):
        return "sim"

    raise ValueError(
        f"Episode ID must start with 'real_' or 'sim_': {episode_id}"
    )


def build_table(
    episodes: dict,
    labels: dict | None = None,
) -> pd.DataFrame:
    """Build one shared table from real and simulation episodes."""
    rows = []

    for eid, df in episodes.items():
        domain = _episode_domain(eid)

        row = {
            "episode": eid,
            "domain": domain,
            **extract_features(df, domain),
        }

        if labels is not None:
            row["label"] = labels.get(eid)

        rows.append(row)

    return pd.DataFrame(rows)