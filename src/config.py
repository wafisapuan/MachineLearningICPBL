"""Shared constants and domain-specific configurations."""

from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_HOLDOUT = ROOT / "data" / "holdout"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FEATURES_CSV = RESULTS_DIR / "features.csv"            # 75 development episodes (all reported results)
FEATURES_ALL_CSV = RESULTS_DIR / "features_all.csv"    # all 91 episodes, only for the final refit
HOLDOUT_IDS = ROOT / "docs" / "holdout_ids.txt"

# ---------- Reproducibility ----------
RANDOM_STATE = 42

# ---------- Labels ----------
LABELS = {"success": 1, "fail": 0}


# ---------- Real dataset (original schema) ----------
REAL_CONFIG = {
    "fps": 30.0,
    "arm_side": "left",
    "state_prefix": "state.",
    "action_prefix": "action.",
    "arm_joints": [
        "l_sh_p", "l_sh_r", "l_sh_y",
        "l_el_p", "l_wr_y", "l_wr_p", "l_wr_r"
    ],
    "finger_joints": [
        "l_hand_index", "l_hand_middle",
        "l_hand_ring", "l_hand_pinky"
    ],
    "thumb_joints": [
        "l_hand_thumb_y", "l_hand_thumb_p"
    ],
    "grip_closed": 0.8,
}


# ---------- Simulation dataset (standard schema) ----------
SIM_CONFIG = {
    "fps": 9.3,
    "arm_side": "right",
    "state_prefix": "observation.state.",
    "action_prefix": "action.",
    "arm_joints": [
        "r_sh_p", "r_sh_r", "r_sh_y",
        "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r"
    ],
    "finger_joints": [
        "right_index", "right_middle",
        "right_ring", "right_pinky"
    ],
    "thumb_joints": [
        "right_thumb", "right_thumb_aux"
    ],
    "grip_closed": 0.7,
}


# ---------- Standardized CSV schema ----------
# Both real and simulation episodes will use this column format
# after normalization.

STANDARD_STATE_PREFIX = "observation.state."
STANDARD_ACTION_PREFIX = "action."

STANDARD_REAL_CONFIG = {
    "fps": 30.0,
    "arm_side": "left",
    "arm_joints": [
        "l_sh_p", "l_sh_r", "l_sh_y",
        "l_el_p", "l_wr_y", "l_wr_p", "l_wr_r"
    ],
    "finger_joints": [
        "left_index", "left_middle",
        "left_ring", "left_pinky"
    ],
    "thumb_joints": [
        "left_thumb", "left_thumb_aux"
    ],
    "grip_closed": 0.8,
}

STANDARD_SIM_CONFIG = {
    "fps": 9.3,
    "arm_side": "right",
    "arm_joints": [
        "r_sh_p", "r_sh_r", "r_sh_y",
        "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r"
    ],
    "finger_joints": [
        "right_index", "right_middle",
        "right_ring", "right_pinky"
    ],
    "thumb_joints": [
        "right_thumb", "right_thumb_aux"
    ],
    "grip_closed": 0.7,
}


# ---------- Left/right arm mirroring ----------
# Arm joints whose sign flips between the left and the right arm (roll and yaw).
# Pitch joints and fingers keep their sign. Used by src/load.py (normalize_active_arm)
# and by tests/test_mirror_arm.py, so the code and the test always agree.
MIRROR_FLIP_JOINTS = ("sh_r", "sh_y", "wr_y", "wr_r")

# ---------- Domain detection ----------
# Expected FPS values are approximate.
REAL_FPS_TOLERANCE = 5.0
SIM_FPS_TOLERANCE = 2.0

# Simulation phase detection uses a threshold relative to
# the maximum observed grip value.
SIM_GRIP_THRESHOLD_RATIO = 0.5


# ---------- Backward compatibility ----------
# Existing real-data feature functions still use these constants.
FPS = REAL_CONFIG["fps"]
ARM_JOINTS = REAL_CONFIG["arm_joints"]
FINGER_JOINTS = REAL_CONFIG["finger_joints"]
THUMB_JOINTS = REAL_CONFIG["thumb_joints"]
HAND_JOINTS = FINGER_JOINTS + THUMB_JOINTS
LEFT_JOINTS = ARM_JOINTS + HAND_JOINTS


def state(cols):
    return ["state." + c for c in cols]


def action(cols):
    return ["action." + c for c in cols]


# ---------- Phase detection ----------
GRIP_CLOSED = REAL_CONFIG["grip_closed"]


# ---------- Sequences ----------
SEQ_LEN = 300