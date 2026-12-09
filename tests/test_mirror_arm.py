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


# --- Real training episodes through the pipeline ------------------------------
# Needs the dataset in data/raw (git-ignored), so these skip on a fresh clone.

from src.config import DATA_RAW  # noqa: E402
from src.features import build_table  # noqa: E402
from src.load import load_folder  # noqa: E402

ARM_FIX_PENDING = pytest.mark.xfail(
    strict=True,
    reason="Waiting for the left/right-arm fix: the pipeline still assumes "
           "real = left arm and sim = right arm. Remove this marker when the fix is merged.",
)


def _sample_files(per_group: int = 2) -> list[Path]:
    """The first few training episodes of each domain and label (never the hold-out)."""
    files = []
    for domain in ("real", "sim"):
        for label in ("success", "fail"):
            files += sorted((DATA_RAW / domain / label).glob("*.csv"))[:per_group]
    return files


SAMPLES = _sample_files()
needs_data = pytest.mark.skipif(not SAMPLES, reason="dataset not found in data/raw")


def _write(folder: Path, files: list[Path], mirror_times: int) -> Path:
    """Copy episodes into folder/<domain>/<label>/, mirrored the given number of times."""
    for f in files:
        df = pd.read_csv(f)
        for _ in range(mirror_times):
            df = mirror_episode(df)
        target = folder / f.parent.parent.name / f.parent.name
        target.mkdir(parents=True, exist_ok=True)
        df.to_csv(target / f.name, index=False)
    return folder


def _features(folder: Path) -> pd.DataFrame:
    episodes, labels = load_folder(folder)
    return build_table(episodes, labels).sort_values("episode").reset_index(drop=True)


def _assert_same_features(a: pd.DataFrame, b: pd.DataFrame) -> None:
    assert list(a["episode"]) == list(b["episode"])  # the episode ID carries the domain
    assert list(a.columns) == list(b.columns)
    numeric = a.select_dtypes("number").columns
    for column in numeric:
        assert np.allclose(a[column], b[column], rtol=1e-6, atol=1e-9, equal_nan=True), column


@needs_data
def test_double_mirror_through_the_pipeline_changes_nothing(tmp_path):
    """Checks the test setup itself: mirroring twice must give identical features."""
    original = _features(_write(tmp_path / "original", SAMPLES, 0))
    twice = _features(_write(tmp_path / "twice", SAMPLES, 2))
    _assert_same_features(original, twice)


@needs_data
@ARM_FIX_PENDING
@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: f"{p.parent.parent.name}-{p.parent.name}-{p.stem}")
def test_mirrored_episode_keeps_its_domain_and_features(tmp_path, path):
    original = _features(_write(tmp_path / "original", [path], 0))
    mirrored = _features(_write(tmp_path / "mirrored", [path], 1))
    _assert_same_features(original, mirrored)


# --- demo.py end to end --------------------------------------------------------
# Also needs the trained models in models/ (git-ignored): run scripts/train_models.py first.

from src.config import MODELS_DIR  # noqa: E402

needs_models = pytest.mark.skipif(
    not (MODELS_DIR / "classifier.joblib").exists(),
    reason="trained models not found in models/",
)
DEMO_COLUMNS = ["episode", "predicted_label", "success_prob", "cluster_name", "score"]


def _demo(folder: Path) -> pd.DataFrame:
    import demo
    out = demo.run(str(folder))
    return out[DEMO_COLUMNS].sort_values("episode").reset_index(drop=True)


@needs_data
@needs_models
@ARM_FIX_PENDING
def test_demo_gives_the_same_answer_for_the_other_arm(tmp_path):
    original = _demo(_write(tmp_path / "original", SAMPLES, 0))
    mirrored = _demo(_write(tmp_path / "mirrored", SAMPLES, 1))
    pd.testing.assert_frame_equal(original, mirrored, rtol=1e-6)


@needs_data
@needs_models
@pytest.mark.xfail(
    strict=True,
    reason="Waiting for per-episode error handling in demo.py: today one bad file "
           "stops the whole run. Remove this marker when that is merged.",
)
def test_one_bad_file_does_not_stop_the_demo(tmp_path):
    folder = tmp_path / "mixed"
    folder.mkdir()
    good = SAMPLES[0]
    (folder / good.name).write_bytes(good.read_bytes())
    (folder / "episode_999999.csv").write_text("timestamp,nothing_useful\n0.0,1\n0.1,2\n")
    import demo
    out = demo.run(str(folder))  # must not raise
    assert out["episode"].astype(str).str.endswith(good.stem.split("_")[-1]).any()
