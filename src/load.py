"""
Loading, normalizing, and validating real and simulation episodes.

Owner: Akif (Data & Pipeline Lead)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import warnings

from src.config import (
    MIRROR_FLIP_JOINTS,
    LABELS,
    REAL_FPS_TOLERANCE,
    SIM_FPS_TOLERANCE,
    STANDARD_STATE_PREFIX,
)


DOMAINS = ("real", "sim")


# ---------- Column normalization ----------

def _standardize_column(column: str) -> str:
    """
    Convert an old real-data column name into the standardized schema.

    Examples:
        state.l_sh_p       -> observation.state.l_sh_p
        state.l_hand_index -> observation.state.left_index
        action.l_hand_index -> action.left_index

    Already-standardized columns remain unchanged.
    """

    if column.startswith("observation.state."):
        return column

    if column.startswith("state."):
        prefix = "observation.state."
        joint = column[len("state."):]

    elif column.startswith("action."):
        prefix = "action."
        joint = column[len("action."):]

    else:
        return column

    hand_mapping = {
        "l_hand_index": "left_index",
        "l_hand_middle": "left_middle",
        "l_hand_ring": "left_ring",
        "l_hand_pinky": "left_pinky",
        "l_hand_thumb_y": "left_thumb_aux",   # rotation (TA, Dec 8)
        "l_hand_thumb_p": "left_thumb",       # bending

        "r_hand_index": "right_index",
        "r_hand_middle": "right_middle",
        "r_hand_ring": "right_ring",
        "r_hand_pinky": "right_pinky",
        "r_hand_thumb_y": "right_thumb_aux",   # rotation (TA, Dec 8)
        "r_hand_thumb_p": "right_thumb",       # bending
    }

    joint = hand_mapping.get(joint, joint)

    return prefix + joint


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert an episode into the standardized CSV column schema.

    Both real and simulation episodes use:
        observation.state.*
        action.*
    """

    normalized = df.copy()

    new_columns = [
        _standardize_column(column)
        for column in normalized.columns
    ]

    if len(new_columns) != len(set(new_columns)):
        duplicates = pd.Index(new_columns)[
            pd.Index(new_columns).duplicated()
        ].unique().tolist()

        raise ValueError(
            "Column normalization created duplicate columns: "
            f"{duplicates}"
        )

    normalized.columns = new_columns

    return normalized


# ---------- Domain detection ----------

def estimate_fps(df: pd.DataFrame) -> float:
    """Estimate FPS using the median positive timestamp interval."""

    if "timestamp" not in df.columns:
        return np.nan

    timestamps = pd.to_numeric(
        df["timestamp"],
        errors="coerce",
    ).dropna()

    if len(timestamps) < 2:
        return np.nan

    differences = timestamps.diff().dropna()
    positive_differences = differences[differences > 0]

    if positive_differences.empty:
        return np.nan

    median_interval = float(positive_differences.median())

    if median_interval <= 0:
        return np.nan

    return 1.0 / median_interval


def _finger_columns(df: pd.DataFrame, hand: str) -> list[str]:
    """Find available finger columns for one hand."""

    if hand == "left":
        standard_names = [
            "left_index",
            "left_middle",
            "left_ring",
            "left_pinky",
        ]

        legacy_names = [
            "l_hand_index",
            "l_hand_middle",
            "l_hand_ring",
            "l_hand_pinky",
        ]

    elif hand == "right":
        standard_names = [
            "right_index",
            "right_middle",
            "right_ring",
            "right_pinky",
        ]

        legacy_names = [
            "r_hand_index",
            "r_hand_middle",
            "r_hand_ring",
            "r_hand_pinky",
        ]

    else:
        raise ValueError(f"Unknown hand: {hand}")

    candidates = []

    for name in standard_names:
        for prefix in (
            STANDARD_STATE_PREFIX,
            "state.",
        ):
            column = prefix + name

            if column in df.columns:
                candidates.append(column)

    for name in legacy_names:
        column = "state." + name

        if column in df.columns:
            candidates.append(column)

    return candidates

def _max_finger_closure(df: pd.DataFrame) -> float:
    """
    Return the maximum finger-closure score across both hands.

    This is used as secondary domain evidence.
    It does not assume that a particular hand belongs to a domain.
    """

    hand_scores = []

    for hand in ("left", "right"):
        columns = _finger_columns(df, hand)

        if not columns:
            continue

        fingers = df[columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        frame_closure = fingers.mean(axis=1).dropna()

        if not frame_closure.empty:
            hand_scores.append(
                float(frame_closure.abs().max())
            )

    if not hand_scores:
        return np.nan

    return max(hand_scores)

def detect_active_hand(df: pd.DataFrame) -> str | None:
    """
    Detect which hand is actively closing.

    Uses the maximum mean finger-closure signal for each hand.

    Returns:
        "left", "right", or None if the evidence is insufficient.
    """

    hand_scores = {}

    for hand in ("left", "right"):

        columns = _finger_columns(df, hand)

        if not columns:
            continue

        fingers = df[columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        fingers = fingers.dropna(how="all")

        if fingers.empty:
            continue

        frame_closure = fingers.mean(axis=1).dropna()

        if frame_closure.empty:
            continue

        hand_scores[hand] = float(
            frame_closure.abs().max()
        )

    if not hand_scores:
        return None

    if len(hand_scores) == 1:
        return next(iter(hand_scores))

    left_score = hand_scores["left"]
    right_score = hand_scores["right"]

    strongest = max(left_score, right_score)
    weakest = min(left_score, right_score)

    # Avoid making a decision when both hands have nearly
    # identical closure measurements or almost no movement.
    if strongest < 1e-8:
        return None

    if strongest < weakest * 1.2:
        return None

    return "left" if left_score > right_score else "right"

def detect_active_side(df: pd.DataFrame) -> str | None:
    """
    Detect the active arm using finger movement range.

    Returns:
        "left", "right", or None if evidence is insufficient.
    """

    spans = {}

    for hand in ("left", "right"):
        columns = _finger_columns(df, hand)

        if not columns:
            continue

        fingers = df[columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        values = fingers.to_numpy(dtype=float)

        finger_spans = []

        for index in range(values.shape[1]):
            column_values = values[:, index]
            column_values = column_values[np.isfinite(column_values)]

            if len(column_values) > 0:
                finger_spans.append(
                    float(np.max(column_values) - np.min(column_values))
                )

        if finger_spans:
            spans[hand] = float(np.mean(finger_spans))

    if not spans:
        return None

    if len(spans) == 1:
        hand = next(iter(spans))

        return hand if spans[hand] >= 1e-8 else None

    left_span = spans["left"]
    right_span = spans["right"]

    strongest = max(left_span, right_span)
    weakest = min(left_span, right_span)

    if strongest < 1e-8:
        return None

    if strongest < weakest * 1.2:
        return None

    return "left" if left_span > right_span else "right"


def normalize_active_arm(
    df: pd.DataFrame,
    domain: str,
) -> pd.DataFrame:
    """
    Normalize the active arm to the side expected by the feature pipeline.

    Real features expect the left arm.
    Simulation features expect the right arm.

    If the active arm is on the opposite side:
        - Swap left/right arm columns.
        - Swap left/right finger and thumb columns.
        - Correct mirrored shoulder/wrist roll and yaw signs.

    Both state and action columns are normalized.
    """

    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain: {domain}")

    normalized = normalize_columns(df)

    expected_side = "left" if domain == "real" else "right"
    active_side = detect_active_side(normalized)

    if active_side is None:
        warnings.warn(
            "Active arm could not be determined. "
            f"Assuming the expected {expected_side} side for domain "
            f"'{domain}'.",
            RuntimeWarning,
        )
        return normalized

    # No conversion is needed when the active arm is already
    # on the expected side.
    if active_side == expected_side:
        return normalized

    # The active arm is on the opposite side.
    # Swap all available left/right arm and hand columns.
    prefixes = (
        STANDARD_STATE_PREFIX,
        "action.",
    )

    arm_joints = (
        "sh_p",
        "sh_r",
        "sh_y",
        "el_p",
        "wr_y",
        "wr_p",
        "wr_r",
    )

    hand_joints = (
        "index",
        "middle",
        "ring",
        "pinky",
        "thumb",
        "thumb_aux",
    )

    for prefix in prefixes:

        # Swap arm joints: l_* <-> r_*
        for joint in arm_joints:
            left_column = f"{prefix}l_{joint}"
            right_column = f"{prefix}r_{joint}"

            if (
                left_column in normalized.columns
                and right_column in normalized.columns
            ):
                left_values = normalized[left_column].copy()

                normalized[left_column] = normalized[right_column]
                normalized[right_column] = left_values

        # Swap fingers and thumbs: left_* <-> right_*
        for joint in hand_joints:
            left_column = f"{prefix}left_{joint}"
            right_column = f"{prefix}right_{joint}"

            if (
                left_column in normalized.columns
                and right_column in normalized.columns
            ):
                left_values = normalized[left_column].copy()

                normalized[left_column] = normalized[right_column]
                normalized[right_column] = left_values

    # Correct mirrored joint directions after swapping.
    # Pitch joints are intentionally excluded.
    mirrored_joints = MIRROR_FLIP_JOINTS

    for prefix in prefixes:
        for side in ("l", "r"):
            for joint in mirrored_joints:
                column = f"{prefix}{side}_{joint}"

                if column in normalized.columns:
                    normalized[column] = (
                        pd.to_numeric(
                            normalized[column],
                            errors="coerce",
                        ) * -1
                    )

    return normalized


def detect_domain(
    df: pd.DataFrame,
    fallback: str | None = None,
) -> str:
    """
    Detect real vs simulation independently of active hand.

    Priority:
        1. FPS
        2. Maximum finger closure
        3. Folder fallback with a warning
    """

    fps = estimate_fps(df)
    closure = _max_finger_closure(df)

    detected = None
    evidence = None

    # Priority 1: FPS
    if np.isfinite(fps):

        real_match = abs(fps - 30.0) <= REAL_FPS_TOLERANCE
        sim_match = abs(fps - 9.3) <= SIM_FPS_TOLERANCE

        if real_match and not sim_match:
            detected = "real"
            evidence = f"FPS={fps:.2f}"

        elif sim_match and not real_match:
            detected = "sim"
            evidence = f"FPS={fps:.2f}"

    # Priority 2: Maximum finger closure
    if detected is None and np.isfinite(closure):

        if closure > 1.30:
            detected = "real"
            evidence = f"maximum finger closure={closure:.4f}"

        elif closure < 1.30:
            detected = "sim"
            evidence = f"maximum finger closure={closure:.4f}"

    # Priority 3: Folder fallback
    if detected is None:

        if fallback in DOMAINS:
            warnings.warn(
                "Domain could not be determined from FPS or finger "
                f"closure. Using folder fallback '{fallback}'. "
                f"FPS={fps}, closure={closure}.",
                RuntimeWarning,
            )
            return fallback

        raise ValueError(
            "Unable to determine episode domain. "
            f"FPS={fps}, maximum finger closure={closure}. "
            "No valid folder fallback was provided."
        )

    # Measured evidence takes priority over folder naming.
    if fallback in DOMAINS and detected != fallback:
        warnings.warn(
            f"Folder domain '{fallback}' conflicts with measured "
            f"domain '{detected}' ({evidence}). "
            f"Using measured domain '{detected}'.",
            RuntimeWarning,
        )

    return detected


# ---------- Episode IDs ----------

def episode_id(path: Path, domain: str | None = None) -> str:
    """
    Convert episode filenames into canonical IDs.

    Examples:
        real + episode_000012.csv -> real_000012
        sim  + episode_000012.csv -> sim_000012
    """

    filename_id = path.stem

    if filename_id.startswith("episode_"):
        filename_id = filename_id[len("episode_"):]

    if domain:
        if domain not in DOMAINS:
            raise ValueError(f"Unknown domain: {domain}")

        return f"{domain}_{filename_id}"

    return filename_id


# ---------- Loading helpers ----------

def _read_episode(
    file_path: Path,
    fallback_domain: str | None = None,
) -> tuple[str, pd.DataFrame]:
    """Read, detect, normalize, and identify one episode."""

    df = pd.read_csv(file_path)

    domain = detect_domain(
        df,
        fallback=fallback_domain,
    )

    normalized = normalize_columns(df)

    eid = episode_id(file_path, domain)

    return eid, normalized


def _read_or_skip(
    file_path: Path,
    fallback_domain: str | None,
    skipped: list | None,
):
    """Read one episode. If `skipped` is a list, a file that cannot be read is
    recorded there with a warning and None is returned, instead of raising."""

    if skipped is None:
        return _read_episode(file_path, fallback_domain=fallback_domain)

    try:
        return _read_episode(file_path, fallback_domain=fallback_domain)
    except Exception as error:  # any unreadable file: skip it, keep the rest
        warnings.warn(
            f"Skipping {file_path.name}: {error}",
            RuntimeWarning,
        )
        skipped.append((file_path.name, str(error)))
        return None


def _load_labeled_folder(
    folder: Path,
    domain: str | None = None,
    skipped: list | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, int | None]]:
    """Load labeled episodes and verify their detected domains."""

    episodes = {}
    labels = {}

    for label_name, label_value in LABELS.items():

        label_folder = folder / label_name

        if not label_folder.is_dir():
            continue

        for file_path in sorted(label_folder.glob("*.csv")):

            result = _read_or_skip(file_path, domain, skipped)

            if result is None:
                continue

            eid, df = result

            if eid in episodes:
                raise ValueError(
                    f"Duplicate episode ID detected: {eid}"
                )

            episodes[eid] = df
            labels[eid] = label_value

    return episodes, labels


# ---------- Main folder loader ----------

def load_folder(
    folder,
    skipped: list | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, int | None]]:
    """
    Load episodes from supported folder structures.

    Supported structures:

    1. Combined real + simulation:
       folder/real/success/*.csv
       folder/real/fail/*.csv
       folder/sim/success/*.csv
       folder/sim/fail/*.csv

    2. Single domain:
       folder/real/success/*.csv
       folder/real/fail/*.csv

    3. Legacy labeled:
       folder/success/*.csv
       folder/fail/*.csv

    4. Flat unlabeled:
       folder/*.csv

    Every loaded episode is normalized into the standardized schema.

    If `skipped` is a list (demo day), files that cannot be read are skipped
    with a warning and recorded there as (file name, reason). By default
    (training) any unreadable file raises an error.

    Returns:
        episodes: {canonical_episode_id: DataFrame}
        labels:   {canonical_episode_id: 1, 0, or None}
    """

    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder does not exist: {folder}"
        )

    if not folder.is_dir():
        raise NotADirectoryError(
            f"Expected a directory, got: {folder}"
        )

    episodes = {}
    labels = {}

    # Case 1: Combined real + simulation folders
    domain_folders = [
        domain
        for domain in DOMAINS
        if (folder / domain).is_dir()
    ]

    if domain_folders:

        for domain in domain_folders:

            domain_episodes, domain_labels = _load_labeled_folder(
                folder / domain,
                domain=domain,
                skipped=skipped,
            )

            overlap = episodes.keys() & domain_episodes.keys()

            if overlap:
                raise ValueError(
                    "Duplicate episode IDs across domains: "
                    f"{sorted(overlap)}"
                )

            episodes.update(domain_episodes)
            labels.update(domain_labels)

    # Case 2: Single domain folder
    elif folder.name in DOMAINS and any(
        (folder / label).is_dir()
        for label in LABELS
    ):

        episodes, labels = _load_labeled_folder(
            folder,
            domain=folder.name,
            skipped=skipped,
        )

    # Case 3: Legacy success/fail folders
    elif any(
        (folder / label).is_dir()
        for label in LABELS
    ):

        episodes, labels = _load_labeled_folder(folder, skipped=skipped)

    # Case 4: Flat unlabeled folder
    else:

        for file_path in sorted(folder.glob("*.csv")):

            result = _read_or_skip(file_path, None, skipped)

            if result is None:
                continue

            eid, df = result

            if eid in episodes:
                raise ValueError(
                    f"Duplicate episode ID detected: {eid}"
                )

            episodes[eid] = df
            labels[eid] = None

    if not episodes:
        if skipped:
            raise ValueError(
                f"No readable episodes in {folder}: all "
                f"{len(skipped)} CSV files were skipped."
            )
        raise FileNotFoundError(
            f"No CSV files found in {folder}"
        )

    return episodes, labels


# ---------- Episode validation ----------

def _get_domain(eid: str) -> str:
    """Identify domain from a canonical episode ID."""

    if eid.startswith("real_"):
        return "real"

    if eid.startswith("sim_"):
        return "sim"

    return "unknown"


def check_episodes(
    episodes: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Validate episode structure and timestamp consistency.

    Validation includes:
        - Schema consistency within each domain
        - Missing values
        - Number of frames
        - Episode duration
        - Timestamp ordering
        - Estimated FPS
        - FPS consistency
    """

    rows = []
    reference_columns = {}

    for eid, df in episodes.items():

        domain = _get_domain(eid)

        columns = df.columns.tolist()

        if domain not in reference_columns:
            reference_columns[domain] = columns

        reference = reference_columns[domain]

        same_schema = set(columns) == set(reference)

        missing_columns = sorted(
            set(reference) - set(columns)
        )

        extra_columns = sorted(
            set(columns) - set(reference)
        )

        missing_values = int(
            df.isna().sum().sum()
        )

        if "timestamp" not in df.columns:

            rows.append({
                "episode": eid,
                "domain": domain,
                "n_frames": len(df),
                "duration_s": np.nan,
                "n_missing": missing_values,
                "n_columns": df.shape[1],
                "same_schema": same_schema,
                "missing_columns": missing_columns,
                "extra_columns": extra_columns,
                "time_increasing": False,
                "estimated_fps": np.nan,
                "fps_consistent": False,
            })

            continue

        timestamps = pd.to_numeric(
            df["timestamp"],
            errors="coerce",
        )

        valid_timestamps = timestamps.dropna()

        time_increasing = bool(
            len(valid_timestamps) >= 2
            and valid_timestamps.is_monotonic_increasing
        )

        if len(valid_timestamps) >= 2:

            duration = float(
                valid_timestamps.iloc[-1]
                - valid_timestamps.iloc[0]
            )

            time_diff = valid_timestamps.diff().dropna()

            positive_diff = time_diff[
                time_diff > 0
            ]

            if len(positive_diff) > 0:

                median_interval = float(
                    positive_diff.median()
                )

                estimated_fps = (
                    1.0 / median_interval
                    if median_interval > 0
                    else np.nan
                )

                if len(positive_diff) > 1:

                    mean_interval = positive_diff.mean()

                    relative_variation = (
                        positive_diff.std() / mean_interval
                        if mean_interval > 0
                        else np.inf
                    )

                else:
                    relative_variation = 0.0

                fps_consistent = bool(
                    relative_variation < 0.02
                )

            else:
                estimated_fps = np.nan
                fps_consistent = False

        else:
            duration = np.nan
            estimated_fps = np.nan
            fps_consistent = False

        rows.append({
            "episode": eid,
            "domain": domain,
            "n_frames": len(df),
            "duration_s": duration,
            "n_missing": missing_values,
            "n_columns": df.shape[1],
            "same_schema": same_schema,
            "missing_columns": missing_columns,
            "extra_columns": extra_columns,
            "time_increasing": time_increasing,
            "estimated_fps": estimated_fps,
            "fps_consistent": fps_consistent,
        })

    return pd.DataFrame(rows)