"""
Loading, normalizing, and validating real and simulation episodes.

Owner: Akif (Data & Pipeline Lead)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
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


def detect_domain(
    df: pd.DataFrame,
    fallback: str | None = None,
) -> str:
    """
    Detect real vs simulation using actual episode measurements.

    Main signals:
        Real:
            approximately 30 FPS
            left hand active

        Simulation:
            approximately 9.3 FPS
            right hand active

    If both signals are available, they must agree.

    The fallback is only used when measurements are insufficient.
    It supports legacy synthetic tests and explicitly labeled folders.
    """

    fps = estimate_fps(df)
    active_hand = detect_active_hand(df)

    fps_domain = None
    hand_domain = None

    if np.isfinite(fps):

        real_match = abs(fps - 30.0) <= REAL_FPS_TOLERANCE
        sim_match = abs(fps - 9.3) <= SIM_FPS_TOLERANCE

        if real_match and not sim_match:
            fps_domain = "real"

        elif sim_match and not real_match:
            fps_domain = "sim"

    if active_hand == "left":
        hand_domain = "real"

    elif active_hand == "right":
        hand_domain = "sim"

    # Both signals are available: require agreement.
    if fps_domain and hand_domain:

        if fps_domain != hand_domain:
            raise ValueError(
                "Conflicting domain signals: "
                f"estimated FPS={fps:.2f}, "
                f"active hand={active_hand}. "
                "Check the episode data."
            )

        detected = fps_domain

    elif fps_domain:
        detected = fps_domain

    elif hand_domain:
        detected = hand_domain

    else:
        detected = None

    # Use the fallback only when data cannot identify the domain.
    if detected is None:

        if fallback in DOMAINS:
            return fallback

        raise ValueError(
            "Unable to determine episode domain. "
            f"Estimated FPS={fps}, active hand={active_hand}. "
            "Both signals are insufficient."
        )

    # A labeled folder must agree with measurable domain evidence.
    if fallback in DOMAINS and detected != fallback:
        raise ValueError(
            f"Domain mismatch: folder indicates '{fallback}', "
            f"but episode measurements indicate '{detected}'."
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


def _load_labeled_folder(
    folder: Path,
    domain: str | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, int | None]]:
    """Load labeled episodes and verify their detected domains."""

    episodes = {}
    labels = {}

    for label_name, label_value in LABELS.items():

        label_folder = folder / label_name

        if not label_folder.is_dir():
            continue

        for file_path in sorted(label_folder.glob("*.csv")):

            eid, df = _read_episode(
                file_path,
                fallback_domain=domain,
            )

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
        )

    # Case 3: Legacy success/fail folders
    elif any(
        (folder / label).is_dir()
        for label in LABELS
    ):

        episodes, labels = _load_labeled_folder(folder)

    # Case 4: Flat unlabeled folder
    else:

        for file_path in sorted(folder.glob("*.csv")):

            eid, df = _read_episode(file_path)

            if eid in episodes:
                raise ValueError(
                    f"Duplicate episode ID detected: {eid}"
                )

            episodes[eid] = df
            labels[eid] = None

    if not episodes:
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