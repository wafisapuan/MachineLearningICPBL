
"""
Phase detection (reach -> grasp -> carry -> release -> return).

Owner: Akif
"""

import numpy as np
import pandas as pd

from src.config import (
    GRIP_CLOSED,
    SIM_GRIP_THRESHOLD_RATIO,
    STANDARD_REAL_CONFIG,
    STANDARD_SIM_CONFIG,
)


DOMAINS = ("real", "sim")


def _get_finger_columns(
    df: pd.DataFrame,
    domain: str,
) -> list[str]:
    """Get the active hand's finger columns for the selected domain."""

    if domain == "real":
        config = STANDARD_REAL_CONFIG

        # Backward compatibility with original real-data CSVs.
        legacy_columns = [
            "state.l_hand_index",
            "state.l_hand_middle",
            "state.l_hand_ring",
            "state.l_hand_pinky",
        ]

    elif domain == "sim":
        config = STANDARD_SIM_CONFIG
        legacy_columns = []

    else:
        raise ValueError(
            f"Unknown domain: {domain}. Expected 'real' or 'sim'."
        )

    standard_columns = [
        config["finger_joints"]
    ]

    columns = [
        "observation.state." + joint
        for joint in standard_columns[0]
    ]

    # Use standardized columns when available.
    if all(column in df.columns for column in columns):
        return columns

    # Support old real-data format for existing functions and tests.
    if domain == "real" and all(
        column in df.columns
        for column in legacy_columns
    ):
        return legacy_columns

    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    raise ValueError(
        f"Missing {domain} finger columns: {missing}"
    )


def grip_signal(
    df: pd.DataFrame,
    domain: str = "real",
) -> np.ndarray:
    """
    Calculate mean finger closure for the active hand.

    Real:
        Left-hand fingers.

    Simulation:
        Right-hand fingers.
    """

    columns = _get_finger_columns(df, domain)

    fingers = df[columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    if fingers.isna().any().any():
        raise ValueError(
            "Invalid or missing finger values detected."
        )

    return fingers.mean(axis=1).to_numpy(dtype=float)


def _empty_phase_result(end_idx: int) -> dict:
    """Return a consistent result when no grasp is detected."""

    return {
        "grasp_idx": None,
        "release_idx": None,
        "release_grasp_idx": None,
        "open_idx": None,
        "n_grasps": 0,
        "end_idx": end_idx,
        "grasp_events": [],
    }


def _get_grip_threshold(
    grip: np.ndarray,
    domain: str,
) -> float:
    """
    Calculate the domain-specific grip threshold.

    Real:
        Uses the existing fixed threshold.

    Simulation:
        Uses a percentage of maximum observed grip.
    """

    if domain == "real":
        return GRIP_CLOSED

    if domain == "sim":
        max_grip = float(np.max(grip))

        if max_grip <= 0:
            return 0.0

        return max_grip * SIM_GRIP_THRESHOLD_RATIO

    raise ValueError(
        f"Unknown domain: {domain}. Expected 'real' or 'sim'."
    )


def detect_phases(
    df: pd.DataFrame,
    domain: str = "real",
) -> dict:
    """
    Detect grasp and release events.

    Args:
        df:
            Episode DataFrame.

        domain:
            "real" or "sim".

            Defaults to "real" for backward compatibility.

    Returns:
        Dictionary containing grasp and release indices,
        number of grasps, and all detected grasp events.
    """

    if domain not in DOMAINS:
        raise ValueError(
            f"Unknown domain: {domain}. Expected 'real' or 'sim'."
        )

    if df.empty:
        return _empty_phase_result(-1)

    grip = grip_signal(df, domain)

    if len(grip) == 0:
        return _empty_phase_result(len(df) - 1)

    threshold = _get_grip_threshold(grip, domain)

    closed = grip > threshold

    if not closed.any():
        return _empty_phase_result(len(df) - 1)

    # Detect transitions between open and closed states.
    changes = np.diff(closed.astype(int))

    grasp_indices = np.flatnonzero(changes == 1) + 1

    if closed[0]:
        grasp_indices = np.insert(
            grasp_indices,
            0,
            0,
        )

    release_indices = np.flatnonzero(changes == -1)

    # Pair each grasp with its corresponding release.
    events = []
    release_cursor = 0

    for grasp_idx in grasp_indices:

        while (
            release_cursor < len(release_indices)
            and release_indices[release_cursor] < grasp_idx
        ):
            release_cursor += 1

        if release_cursor < len(release_indices):

            release_idx = int(
                release_indices[release_cursor]
            )

            open_idx = release_idx + 1
            release_cursor += 1

        else:
            release_idx = None
            open_idx = None

        events.append({
            "grasp_idx": int(grasp_idx),
            "release_idx": release_idx,
            "open_idx": open_idx,
        })

    first_event = events[0]

    completed_events = [
        event
        for event in events
        if event["release_idx"] is not None
    ]

    latest_completed = (
        completed_events[-1]
        if completed_events
        else None
    )

    return {
        "grasp_idx": first_event["grasp_idx"],
        "release_idx": (
            latest_completed["release_idx"]
            if latest_completed
            else None
        ),
        "release_grasp_idx": (
            latest_completed["grasp_idx"]
            if latest_completed
            else None
        ),
        "open_idx": (
            latest_completed["open_idx"]
            if latest_completed
            else None
        ),
        "n_grasps": len(events),
        "end_idx": len(df) - 1,
        "grasp_events": events,
    }
