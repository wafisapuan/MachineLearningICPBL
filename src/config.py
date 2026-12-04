
"""Shared constants and domain-specific configurations."""

from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_HOLDOUT = ROOT / "data" / "holdout"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FEATURES_CSV = RESULTS_DIR / "features.csv"
HOLDOUT_IDS = ROOT / "docs" / "holdout_ids.txt"

# ---------- Reproducibility ----------
RANDOM_STATE = 42

# ---------- Labels ----------
LABELS = {"success": 1, "fail": 0}

# ---------- Real dataset ----------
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

# ---------- Simulation dataset ----------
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
