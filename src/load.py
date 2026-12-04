
"""
Loading and validating real and simulation episodes.

Owner: Akif (Data & Pipeline Lead)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import LABELS


DOMAINS = ("real", "sim")


def episode_id(path: Path, domain: str | None = None) -> str:
    """
    Convert episode_000012.csv into an episode ID.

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


def _load_labeled_folder(
    folder: Path,
    domain: str | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, int | None]]:
    """Load success/fail CSV files from one dataset folder."""

    episodes = {}
    labels = {}

    for label_name, label_value in LABELS.items():
        label_folder = folder / label_name

        if not label_folder.is_dir():
            continue

        for file_path in sorted(label_folder.glob("*.csv")):
            eid = episode_id(file_path, domain)

            if eid in episodes:
                raise ValueError(
                    f"Duplicate episode ID detected: {eid}"
                )

            episodes[eid] = pd.read_csv(file_path)
            labels[eid] = label_value

    return episodes, labels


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

    4. Unlabeled:
       folder/*.csv

    Returns:
        episodes: {episode_id: DataFrame}
        labels:   {episode_id: 1, 0, or None}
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

    # Case 1: Combined real + simulation datasets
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

    # Case 3: Legacy success/fail folder structure
    elif any(
        (folder / label).is_dir()
        for label in LABELS
    ):

        episodes, labels = _load_labeled_folder(folder)

    # Case 4: Unlabeled CSV folder
    else:

        for file_path in sorted(folder.glob("*.csv")):

            eid = episode_id(file_path)

            if eid in episodes:
                raise ValueError(
                    f"Duplicate episode ID detected: {eid}"
                )

            episodes[eid] = pd.read_csv(file_path)
            labels[eid] = None

    if not episodes:
        raise FileNotFoundError(
            f"No CSV files found in {folder}"
        )

    return episodes, labels


def _get_domain(eid: str) -> str:
    """Identify the dataset domain from a prefixed episode ID."""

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

    Real and simulation schemas are checked separately.
    FPS is estimated from timestamps instead of assuming 30 FPS.
    """

    rows = []
    reference_columns = {}

    for eid, df in episodes.items():

        domain = _get_domain(eid)

        # Compare schemas within the same domain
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

        # Missing values
        missing_values = int(
            df.isna().sum().sum()
        )

        # Timestamp validation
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

                # Check whether frame intervals are stable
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
