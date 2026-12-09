
"""make_holdout.py: moves listed episodes without leaving copies in data/raw."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "make_holdout",
    ROOT / "scripts" / "make_holdout.py",
)

if spec is None or spec.loader is None:
    raise ImportError("Could not load scripts/make_holdout.py")

make_holdout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_holdout)


DOMAINS = ["real", "sim"]
LABELS = ["success", "fail"]
SELECTED_PER_GROUP = 4


def setup(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    hold = tmp_path / "holdout"
    ids = tmp_path / "holdout_ids.txt"

    selected_paths = []

    for domain in DOMAINS:
        for label in LABELS:
            folder = raw / domain / label
            folder.mkdir(parents=True)

            for i in range(6):
                filename = f"episode_{domain}_{label}_{i:05d}.csv"
                (folder / filename).write_text("x")

                if i < SELECTED_PER_GROUP:
                    selected_paths.append(
                        f"{domain}/{label}/{filename}"
                    )

    ids.write_text(
        "# fixed test set\n"
        + "\n".join(selected_paths)
        + "\n  # indented comment\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(make_holdout, "DATA_RAW", raw)
    monkeypatch.setattr(make_holdout, "DATA_HOLDOUT", hold)
    monkeypatch.setattr(make_holdout, "HOLDOUT_IDS", ids)

    return raw, hold, selected_paths


def test_comments_are_ignored(tmp_path, monkeypatch):
    _, _, selected_paths = setup(tmp_path, monkeypatch)

    assert make_holdout.read_list() == selected_paths


def test_moves_listed_episodes(tmp_path, monkeypatch):
    raw, hold, selected_paths = setup(tmp_path, monkeypatch)

    make_holdout.main()

    for rel in selected_paths:
        assert (hold / rel).exists()
        assert not (raw / rel).exists()

    assert len(list(raw.glob("*/*/*.csv"))) == 8
    assert len(list(hold.glob("*/*/*.csv"))) == 16


def test_duplicate_in_raw_is_removed(tmp_path, monkeypatch):
    raw, hold, selected_paths = setup(tmp_path, monkeypatch)

    make_holdout.main()

    rel = selected_paths[0]
    duplicate = raw / rel

    duplicate.parent.mkdir(parents=True, exist_ok=True)
    duplicate.write_text("duplicate")

    make_holdout.main()

    assert not duplicate.exists()
    assert (hold / rel).exists()
