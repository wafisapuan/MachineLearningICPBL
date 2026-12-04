
"""Build the shared feature table from development data only.

Usage:
    python scripts/build_features.py
    python scripts/build_features.py --data data/raw --out results/features.csv
"""

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DATA_RAW, FEATURES_CSV
from src.features import build_table
from src.load import load_folder


EXPECTED_DOMAIN_COUNTS = {
    "real": 40,
    "sim": 35,
}

EXPECTED_LABEL_COUNTS = {
    ("real", 1): 23,
    ("real", 0): 17,
    ("sim", 1): 13,
    ("sim", 0): 22,
}


def normalize_episode_id(value):
    """Normalize paths while preserving the real/sim domain prefix."""
    normalized = str(value).replace("\\", "/")
    parts = normalized.split("/")

    filename = Path(parts[-1]).stem

    if filename.startswith("episode_"):
        filename = filename.removeprefix("episode_")

    # Already normalized: real_000014 or sim_000014
    if filename.startswith(("real_", "sim_")):
        return filename

    # Paths such as real/success/episode_000014.csv
    domain = parts[0] if parts[0] in ("real", "sim") else None

    if domain:
        return f"{domain}_{filename}"

    return filename


def read_holdout_ids(path):
    """Read canonical domain-prefixed holdout IDs."""
    if not path.exists():
        raise FileNotFoundError(f"Holdout ID file not found: {path}")

    holdout_ids = {
        normalize_episode_id(line.strip())
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

    if len(holdout_ids) != 16:
        raise ValueError(
            f"Expected 16 unique holdout IDs, found {len(holdout_ids)}"
        )

    return holdout_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_RAW))
    parser.add_argument("--out", default=str(FEATURES_CSV))
    args = parser.parse_args()

    holdout_file = ROOT / "docs" / "holdout_ids.txt"
    holdout_ids = read_holdout_ids(holdout_file)

    episodes, labels = load_folder(args.data)

    # Verify that domain prefixes make every episode ID unique.
    canonical_ids = [normalize_episode_id(eid) for eid in episodes]

    if len(canonical_ids) != len(set(canonical_ids)):
        raise ValueError("Duplicate episode IDs detected after normalization.")

    # Identify holdout episodes if any are still inside the data folder.
    found_holdout = set(canonical_ids) & holdout_ids

    # Exclude holdout episodes before feature extraction.
    dev_episodes = {
        eid: df
        for eid, df in episodes.items()
        if normalize_episode_id(eid) not in holdout_ids
    }

    dev_labels = {
        eid: labels.get(eid)
        for eid in dev_episodes
    }

    missing_labels = [
        eid for eid, label in dev_labels.items()
        if label not in (0, 1)
    ]

    if missing_labels:
        raise ValueError(
            f"Missing or invalid labels for episodes: {missing_labels}"
        )

    table = build_table(dev_episodes, dev_labels)

    # Strict holdout leakage check.
    output_ids = {
        normalize_episode_id(eid)
        for eid in table["episode"]
    }

    leaked_ids = output_ids & holdout_ids

    if leaked_ids:
        raise ValueError(
            f"Holdout leakage detected: {sorted(leaked_ids)}"
        )

    # Verify the generated table.
    domain_counts = table["domain"].value_counts().to_dict()

    for domain, expected in EXPECTED_DOMAIN_COUNTS.items():
        actual = domain_counts.get(domain, 0)

        if actual != expected:
            warnings.warn(
                f"Expected {expected} {domain} episodes, found {actual}.",
                UserWarning,
            )

    for (domain, label), expected in EXPECTED_LABEL_COUNTS.items():
        actual = len(
            table[
                (table["domain"] == domain)
                & (table["label"] == label)
            ]
        )

        if actual != expected:
            warnings.warn(
                f"Expected {expected} {domain} label={label} episodes, "
                f"found {actual}.",
                UserWarning,
            )

    # Save only after all checks pass.
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)

    print(f"Loaded episodes: {len(episodes)}")
    print(f"Holdout IDs found in raw data: {len(found_holdout)}")
    print(f"Development episodes: {len(table)}")
    print(f"Holdout leakage: {len(leaked_ids)}")

    print("\nDomain counts:")
    print(table.groupby("domain").size())

    print("\nLabel counts:")
    print(table.groupby(["domain", "label"]).size())

    print(
        f"\nFeature table: {table.shape[0]} episodes × "
        f"{table.shape[1] - 3} features"
    )
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
