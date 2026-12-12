"""Final refit: after the holdout evaluation, the classifiers may be retrained
on all labeled episodes. These tests check that the option stays separate from the
normal (holdout-guarded) pipeline. They need the dataset in data/raw and data/holdout,
so they are skipped on a clean clone."""
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA_HOLDOUT, DATA_RAW, FEATURES_CSV  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (any(DATA_RAW.glob("*/*/*.csv")) and any(DATA_HOLDOUT.glob("*/*/*.csv"))),
    reason="needs the dataset in data/raw and data/holdout",
)


def _build_features_module():
    spec = importlib.util.spec_from_file_location("build_features", ROOT / "scripts" / "build_features.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_final_refit_table_has_all_episodes(tmp_path):
    bf = _build_features_module()
    out = tmp_path / "features_all.csv"
    table = bf.build_all_episodes_table(DATA_RAW, DATA_HOLDOUT, out)

    holdout_ids = bf.read_holdout_ids(ROOT / "docs" / "holdout_ids.txt")
    assert holdout_ids <= set(table["episode"])                  # holdout episodes included
    assert table.groupby("domain").size().to_dict() == {"real": 48, "sim": 43}
    assert out.exists()


def test_final_refit_does_not_touch_the_development_table(tmp_path):
    before = FEATURES_CSV.read_bytes() if FEATURES_CSV.exists() else None
    _build_features_module().build_all_episodes_table(DATA_RAW, DATA_HOLDOUT, tmp_path / "all.csv")
    after = FEATURES_CSV.read_bytes() if FEATURES_CSV.exists() else None
    assert before == after


def test_development_table_still_excludes_the_holdout():
    if not FEATURES_CSV.exists():
        pytest.skip("results/features.csv not built")
    bf = _build_features_module()
    holdout_ids = bf.read_holdout_ids(ROOT / "docs" / "holdout_ids.txt")
    dev = pd.read_csv(FEATURES_CSV, dtype={"episode": str})
    assert not (set(dev["episode"]) & holdout_ids)


def test_final_refit_rejects_a_holdout_folder_that_does_not_match_the_list(tmp_path):
    import shutil
    bf = _build_features_module()
    partial = tmp_path / "holdout"
    shutil.copytree(DATA_HOLDOUT, partial)
    next(partial.glob("*/*/*.csv")).unlink()                    # one documented episode missing
    with pytest.raises(ValueError, match="does not match docs/holdout_ids.txt"):
        bf.build_all_episodes_table(DATA_RAW, partial, tmp_path / "all.csv")


def test_final_refit_rejects_extra_episodes_in_the_holdout_folder(tmp_path):
    import shutil
    bf = _build_features_module()
    extra = tmp_path / "holdout"
    shutil.copytree(DATA_HOLDOUT, extra)
    src = next(DATA_RAW.glob("real/success/*.csv"))              # a development episode
    shutil.copy(src, extra / "real" / "success" / src.name)
    with pytest.raises(ValueError, match="does not match docs/holdout_ids.txt"):
        bf.build_all_episodes_table(DATA_RAW, extra, tmp_path / "all.csv")
