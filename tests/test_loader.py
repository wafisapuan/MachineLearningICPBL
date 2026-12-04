
import pandas as pd

from src.load import load_folder, check_episodes


def create_episode(folder, filename, timestamps):
    """Create a small synthetic episode CSV."""
    folder.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "timestamp": timestamps,
        "x": [0.1, 0.2, 0.3],
        "y": [0.4, 0.5, 0.6],
    }).to_csv(folder / filename, index=False)


def create_dataset(root):
    """Create a temporary real + simulation dataset."""
    # Real: 2 success, 1 fail
    create_episode(
        root / "real" / "success",
        "episode_000001.csv",
        [0.0, 0.033, 0.066],
    )
    create_episode(
        root / "real" / "success",
        "episode_000002.csv",
        [0.0, 0.033, 0.066],
    )
    create_episode(
        root / "real" / "fail",
        "episode_000003.csv",
        [0.0, 0.033, 0.066],
    )

    # Simulation: 1 success, 2 fail
    create_episode(
        root / "sim" / "success",
        "episode_000001.csv",
        [0.0, 0.02, 0.04],
    )
    create_episode(
        root / "sim" / "fail",
        "episode_000002.csv",
        [0.0, 0.02, 0.04],
    )
    create_episode(
        root / "sim" / "fail",
        "episode_000003.csv",
        [0.0, 0.02, 0.04],
    )


def test_load_real_and_sim(tmp_path):
    create_dataset(tmp_path)

    episodes, labels = load_folder(tmp_path)

    assert len(episodes) == 6
    assert len(labels) == 6

    real_ids = [
        eid for eid in episodes
        if eid.startswith("real_")
    ]
    sim_ids = [
        eid for eid in episodes
        if eid.startswith("sim_")
    ]

    assert len(real_ids) == 3
    assert len(sim_ids) == 3

    assert sum(labels[eid] == 1 for eid in real_ids) == 2
    assert sum(labels[eid] == 0 for eid in real_ids) == 1

    assert sum(labels[eid] == 1 for eid in sim_ids) == 1
    assert sum(labels[eid] == 0 for eid in sim_ids) == 2


def test_episode_ids_are_unique(tmp_path):
    create_dataset(tmp_path)

    episodes, _ = load_folder(tmp_path)

    # Same filename is allowed across different domains.
    assert "real_000001" in episodes
    assert "sim_000001" in episodes

    # IDs within each domain must be unique.
    assert len(episodes) == len(set(episodes))


def test_check_episodes(tmp_path):
    create_dataset(tmp_path)

    episodes, _ = load_folder(tmp_path)
    report = check_episodes(episodes)

    assert len(report) == 6
    assert "domain" in report.columns
    assert "estimated_fps" in report.columns

    assert set(report["domain"]) == {"real", "sim"}
    assert report["estimated_fps"].notna().all()
