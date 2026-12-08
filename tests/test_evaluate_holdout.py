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
