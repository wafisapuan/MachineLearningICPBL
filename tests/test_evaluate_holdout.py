"""Checks for scripts/evaluate_holdout.py (no dataset or trained models needed)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("evaluate_holdout", ROOT / "scripts" / "evaluate_holdout.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def preds():
    """real: 4 episodes, 3 right. sim: 4 episodes, 2 right."""
    return pd.DataFrame({
        "episode": ["real_1", "real_2", "real_3", "real_4", "sim_1", "sim_2", "sim_3", "sim_4"],
        "domain": ["real"] * 4 + ["sim"] * 4,
        "true_label": [1, 1, 0, 0, 1, 1, 0, 0],
        "predicted_label": ["success", "success", "fail", "success", "success", "fail", "success", "fail"],
        "success_prob": [0.9, 0.8, 0.2, 0.6, 0.7, 0.4, 0.6, 0.3],
    })


def test_summary_per_domain_and_overall():
    s = ev.summarize(preds()).set_index("domain")
    assert list(s.index) == ["real", "sim", "all"]
    assert s.loc["real", "accuracy"] == 0.75 and s.loc["sim", "accuracy"] == 0.5
    assert s.loc["all", "n"] == 8 and s.loc["all", "accuracy"] == pytest.approx(5 / 8)
    assert s.loc["real", "balanced_accuracy"] == pytest.approx((1.0 + 0.5) / 2)
    assert s.loc["real", "roc_auc"] == 1.0                       # every success ranked above every fail
    assert (s.loc["real", "success_caught"], s.loc["real", "success_missed"]) == (2, 0)
    assert (s.loc["real", "fail_caught"], s.loc["real", "fail_missed"]) == (1, 1)
    assert (s.loc["sim", "success_missed"], s.loc["sim", "fail_missed"]) == (1, 1)
    assert s.loc["real", "brier"] == pytest.approx(np.mean([0.1 ** 2, 0.2 ** 2, 0.2 ** 2, 0.6 ** 2]))


def test_one_class_domain_gives_na_instead_of_crashing():
    p = preds()
    p = p[~((p.domain == "sim") & (p.true_label == 0))]          # sim: successes only
    s = ev.summarize(p).set_index("domain")
    assert np.isnan(s.loc["sim", "roc_auc"]) and np.isnan(s.loc["sim", "balanced_accuracy"])
    assert "n/a" in ev.to_markdown(ev.summarize(p))


def test_markdown_table_has_one_row_per_domain():
    md = ev.to_markdown(ev.summarize(preds())).splitlines()
    assert len(md) == 2 + 3 and md[2].startswith("| real | 4 (2 success / 2 fail) | 0.75 |")


def test_holdout_is_refused_without_final(tmp_path, monkeypatch):
    hold = tmp_path / "holdout"
    (hold / "sim" / "fail").mkdir(parents=True)
    monkeypatch.setattr(ev, "DATA_HOLDOUT", hold)
    for path in (hold, hold / "sim", hold / "sim" / "fail"):
        with pytest.raises(SystemExit, match="evaluated once"):
            ev.check_target(str(path), final=False)


def test_final_always_means_the_holdout(tmp_path, monkeypatch):
    hold = tmp_path / "holdout"
    hold.mkdir()
    monkeypatch.setattr(ev, "DATA_HOLDOUT", hold)
    assert ev.check_target(None, final=True) == hold
    assert ev.check_target(str(hold), final=True) == hold
    with pytest.raises(SystemExit, match="leave out --data"):
        ev.check_target(str(tmp_path / "raw"), final=True)


def test_other_folders_are_allowed_and_a_folder_is_required(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "DATA_HOLDOUT", tmp_path / "holdout")
    assert ev.check_target(str(tmp_path / "raw"), final=False) == tmp_path / "raw"
    with pytest.raises(SystemExit, match="--data"):
        ev.check_target(None, final=False)


def test_failure_types_only_for_sim_fails():
    assert ev.failure_type("sim_000014", "sim", 0) == "bad grasp"
    assert ev.failure_type("sim_000017", "sim", 0) == "spin at release"
    assert ev.failure_type("sim_000041", "sim", 0) == "hits box"
    assert ev.failure_type("sim_000099", "sim", 0) == "not reviewed"
    assert ev.failure_type("sim_000014", "sim", 1) is None          # successes have no failure type
    assert ev.failure_type("real_000014", "real", 0) is None        # real fails were not reviewed per episode


def test_sim_holdout_fails_all_have_a_reviewed_type():
    for n in (14, 17, 35, 40):                                      # sim hold-out fails (docs/holdout_ids.txt)
        assert ev.failure_type(f"sim_{n:06d}", "sim", 0) != "not reviewed"


def test_failure_breakdown_counts_caught_and_missed():
    p = pd.DataFrame({"episode": ["sim_000014", "sim_000040", "sim_000017", "sim_000003"],
                      "predicted_label": ["fail", "success", "fail", "success"],
                      "failure_type": ["bad grasp", "bad grasp", "spin at release", None]})
    b = ev.failure_breakdown(p).set_index("failure_type")
    assert b.loc["bad grasp"].tolist() == [2, 1, 1] and b.loc["spin at release"].tolist() == [1, 1, 0]
    assert ev.failure_breakdown(p.iloc[3:]).empty
