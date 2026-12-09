
"""
Move the fixed test-set episodes from data/raw to data/holdout.

Supports both real and simulation datasets.

Everyone runs this script on their own laptop after placing all
91 episodes (48 real + 43 simulation) in data/raw.

The test set is fixed by docs/holdout_ids.txt. If that file does
not exist, the script selects 4 success and 4 fail episodes per
domain using a fixed random seed.

If the dataset is copied into data/raw again later, rerunning this
script removes duplicate test episodes from raw so they cannot
leak into training.

Run:
    python scripts/make_holdout.py
"""

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    DATA_HOLDOUT,
    DATA_RAW,
    HOLDOUT_IDS,
    RANDOM_STATE,
)

DOMAINS = ["real", "sim"]
LABELS = ["success", "fail"]
PER_CLASS = 4


def read_list():
    """Read the committed holdout list."""
    entries = [
        line.strip().replace("\\", "/")
        for line in HOLDOUT_IDS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    seen = set()

    for rel in entries:
        parts = Path(rel).parts

        if len(parts) != 3:
            sys.exit(f"Invalid holdout path: {rel}")

        domain, label, filename = parts

        if domain not in DOMAINS:
            sys.exit(f"Invalid domain in holdout list: {domain}")

        if label not in LABELS:
            sys.exit(f"Invalid label in holdout list: {label}")

        if not filename.lower().endswith(".csv"):
            sys.exit(f"Expected a CSV file: {rel}")

        if rel in seen:
            sys.exit(f"Duplicate entry in holdout list: {rel}")

        seen.add(rel)

    expected_count = len(DOMAINS) * len(LABELS) * PER_CLASS

    if len(entries) != expected_count:
        sys.exit(
            f"Expected {expected_count} holdout episodes, "
            f"but found {len(entries)} in {HOLDOUT_IDS}."
        )

    for domain in DOMAINS:
        for label in LABELS:
            count = sum(
                1 for rel in entries
                if Path(rel).parts[:2] == (domain, label)
            )

            if count != PER_CLASS:
                sys.exit(
                    f"Expected {PER_CLASS} {domain}/{label} episodes, "
                    f"but found {count}."
                )

    return entries


def pick_new():
    """Generate a fixed-seed holdout list if none exists."""
    rng = np.random.default_rng(RANDOM_STATE)
    chosen = []

    for domain in DOMAINS:
        for label in LABELS:
            folder = DATA_RAW / domain / label
            files = sorted(folder.glob("*.csv"))

            if len(files) < PER_CLASS:
                sys.exit(
                    f"Not enough files in {folder}. "
                    f"Expected at least {PER_CLASS}."
                )

            indices = sorted(
                rng.choice(len(files), PER_CLASS, replace=False)
            )

            chosen.extend(
                f"{domain}/{label}/{files[i].name}"
                for i in indices
            )

    HOLDOUT_IDS.parent.mkdir(parents=True, exist_ok=True)
    HOLDOUT_IDS.write_text(
        "\n".join(chosen) + "\n",
        encoding="utf-8",
    )

    print(f"Created {HOLDOUT_IDS}")
    return chosen


def main():
    chosen = read_list() if HOLDOUT_IDS.exists() else pick_new()

    # Validate every episode before changing any files.
    actions = []

    for rel in chosen:
        src = DATA_RAW / rel
        dst = DATA_HOLDOUT / rel

        if src.exists() and dst.exists():
            actions.append(("duplicate", src, dst))
        elif dst.exists():
            actions.append(("already", src, dst))
        elif src.exists():
            actions.append(("move", src, dst))
        else:
            sys.exit(
                f"Missing episode: {src}\n"
                "Check that all original episodes are in data/raw."
            )

    moved = 0
    already = 0
    removed = 0

    for status, src, dst in actions:
        if status == "duplicate":
            src.unlink()
            removed += 1
            already += 1
            print(f"Removed duplicate from raw/: {src.relative_to(DATA_RAW)}")

        elif status == "already":
            already += 1

        elif status == "move":
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved += 1
            print(f"Moved: {src.relative_to(DATA_RAW)}")

    print(
        f"\nTest set ({len(chosen)} episodes): "
        f"{moved} moved, {already} already in holdout, "
        f"{removed} duplicates removed."
    )

    print("\nFixed holdout episodes:")
    for rel in chosen:
        print(f"  {rel}")


if __name__ == "__main__":
    main()
