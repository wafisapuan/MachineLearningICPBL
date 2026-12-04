
from src.load import load_folder, check_episodes


def test_load_real_and_sim():
    episodes, labels = load_folder("data/raw")

    # Expected development dataset
    assert len(episodes) == 75
    assert len(labels) == 75

    # Check both domains
    real_ids = [eid for eid in episodes if eid.startswith("real_")]
    sim_ids = [eid for eid in episodes if eid.startswith("sim_")]

    assert len(real_ids) == 40
    assert len(sim_ids) == 35

    # Check labels
    assert sum(labels[eid] == 1 for eid in real_ids) == 23
    assert sum(labels[eid] == 0 for eid in real_ids) == 17

    assert sum(labels[eid] == 1 for eid in sim_ids) == 13
    assert sum(labels[eid] == 0 for eid in sim_ids) == 22

    print("Real episodes:", len(real_ids))
    print("Simulation episodes:", len(sim_ids))
    print("Total episodes:", len(episodes))


def test_episode_ids_are_unique():
    episodes, _ = load_folder("data/raw")

    # Both domains contain episode 000009 in development data
    assert "real_000009" in episodes
    assert "sim_000009" in episodes

    # Real episode 000003 belongs to holdout, not development
    assert "real_000003" not in episodes
    assert "sim_000003" in episodes


def test_check_episodes():
    episodes, _ = load_folder("data/raw")
    report = check_episodes(episodes)

    assert len(report) == 75
    assert "domain" in report.columns
    assert "estimated_fps" in report.columns

    print(report.groupby("domain")["estimated_fps"].median())


if __name__ == "__main__":
    test_load_real_and_sim()
    test_episode_ids_are_unique()
    test_check_episodes()

    print("\nAll loader tests passed!")
