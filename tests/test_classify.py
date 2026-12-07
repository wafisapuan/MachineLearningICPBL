"""Checks for src/classify.py on a small synthetic feature table (no dataset needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classify  # noqa: E402

COLS = ["f1", "f2", "f3"]


@pytest.fixture(autouse=True)
def temp_model_path(tmp_path, monkeypatch):
    """Never touch the real models/ folder in tests."""
    monkeypatch.setattr(classify, "MODEL_PATH", tmp_path / "classifier.joblib")


def table(n=40, seed=0) -> pd.DataFrame:
    """Separable toy data: label 1 has higher f1."""
    r = np.random.default_rng(seed)
    y = np.array([1, 0] * (n // 2))
    return pd.DataFrame({"episode": [f"{i:06d}" for i in range(n)], "label": y,
                         "f1": y * 2.0 + r.normal(0, 0.5, n), "f2": r.normal(0, 1, n), "f3": r.normal(0, 1, n)})


def test_train_and_predict_output_format():
    F = table()
    classify.train(F, COLS)
    out = classify.predict(F.drop(columns="label"))
    assert list(out.columns) == ["episode", "predicted_label", "success_prob"]
    assert list(out.episode) == list(F.episode)
    assert set(out.predicted_label) <= {"success", "fail"}
    assert out.success_prob.between(0, 1).all()
    assert (out.predicted_label == np.where(F.label == 1, "success", "fail")).mean() > 0.8


def test_missing_values_in_training_and_new_data_do_not_crash():
    F = table()
    F.loc[[0, 5, 9], "f2"] = np.nan                 # training rows with gaps are kept, not dropped
    classify.train(F, COLS)
    new = table(6, seed=1).drop(columns="label")
    new.loc[:, "f3"] = np.nan                       # a whole feature missing in new data
    new.loc[2, "f1"] = np.nan
    out = classify.predict(new)
    assert out.success_prob.notna().all() and len(out) == 6


def test_missing_feature_column_in_new_data_does_not_crash():
    classify.train(table(), COLS)
    out = classify.predict(table(4, seed=2).drop(columns=["label", "f2"]))
    assert out.success_prob.notna().all()


def test_unlabeled_rows_are_ignored_when_training():
    F = table()
    F["label"] = F["label"].astype(float)
    F.loc[[1, 2], "label"] = np.nan
    classify.train(F, COLS)
    assert classify.predict(F).success_prob.notna().all()


def test_final_model_is_tuned_svm_with_feature_selection():
    F = table()
    model = classify.train(F, COLS)[classify.ALL]
    best = model.best_estimator_
    assert best.named_steps["clf"].kernel == "rbf"
    assert model.best_params_["select__k"] in (3, "all") or model.best_params_["select__k"] < len(COLS)
    assert model.best_params_["clf__C"] in classify.C_GRID


def test_refuses_to_train_without_both_classes():
    F = table()
    F["label"] = 1
    with pytest.raises(ValueError, match="40 success and 0 fail"):
        classify.train(F, COLS)


def two_domains() -> pd.DataFrame:
    """Real: success has high f1. Sim: success has LOW f2 (a different reason), f3 only in sim."""
    real = table(40, seed=3).assign(domain="real", f3=np.nan)
    r = np.random.default_rng(4)
    sim = table(30, seed=5).assign(domain="sim")
    sim["f1"] = r.normal(0, 1, 30)
    sim["f2"] = np.where(sim.label == 1, -2.0, 0.0) + r.normal(0, 0.5, 30)
    sim["episode"] = "sim_" + sim["episode"]
    return pd.concat([real, sim], ignore_index=True)


@pytest.mark.filterwarnings("ignore:classifier \\(sim\\)")  # toy sim data has no finger gap -> SVM fallback (expected)
def test_one_model_per_domain_and_each_episode_uses_its_own():
    F = two_domains()
    models = classify.train(F, COLS)
    assert set(models) == {"real", "sim"}
    out = classify.predict(F.drop(columns="label")).set_index("episode")
    truth = np.where(F.label == 1, "success", "fail")
    for d in ("real", "sim"):
        rows = (F.domain == d).to_numpy()
        assert (out.predicted_label.to_numpy()[rows] == truth[rows]).mean() > 0.8, d


@pytest.mark.filterwarnings("ignore:classifier \\(sim\\)")  # toy sim data has no finger gap -> SVM fallback (expected)
def test_feature_empty_in_a_domain_is_left_out_of_that_model():
    classify.train(two_domains(), COLS)
    bundle = classify._load()
    assert "f3" not in bundle["models"]["real"]["feature_cols"]
    assert "f3" in bundle["models"]["sim"]["feature_cols"]


@pytest.mark.filterwarnings("ignore:classifier \\(sim\\)")  # toy sim data has no finger gap -> SVM fallback (expected)
def test_unknown_or_missing_domain_falls_back_to_the_biggest_model():
    classify.train(two_domains(), COLS)
    new = table(4, seed=9).drop(columns="label").assign(domain=["real", "lab", None, "SIM "])
    out = classify.predict(new)
    assert out.success_prob.notna().all() and list(out.episode) == list(new.episode)
    assert classify._load()["default"] == "real"


def test_old_single_model_file_still_loads():
    import joblib
    model = classify.make_model(len(COLS), table().label).fit(table()[COLS], table().label)
    joblib.dump({"model": model, "feature_cols": COLS}, classify.MODEL_PATH)
    assert classify.predict(table(4)).success_prob.notna().all()


@pytest.mark.filterwarnings("ignore:classifier \\(sim\\)")  # toy sim data has no finger gap -> SVM fallback (expected)
def test_saved_model_records_metadata_and_describe_shows_it():
    classify.train(two_domains(), COLS)
    info = classify.describe().set_index("domain")
    assert set(info.index) == {"real", "sim"}
    assert info.loc["real", "n_train"] == 40 and info.loc["sim", "n_train"] == 30
    assert info.loc["real", "n_success"] == 20 and info.loc["real", "n_fail"] == 20
    assert info.loc["real", "default"] and not info.loc["sim", "default"]
    assert 0 <= info.loc["sim", "inner_cv_accuracy"] <= 1
    assert set(info.loc["real", "best_params"]) == {"select__k", "clf__C"}


def test_warns_when_scikit_learn_version_differs():
    import joblib
    classify.train(table(), COLS)
    bundle = joblib.load(classify.MODEL_PATH)
    bundle["sklearn_version"] = "0.0.1"
    joblib.dump(bundle, classify.MODEL_PATH)
    with pytest.warns(UserWarning, match="scikit-learn 0.0.1"):
        classify.predict(table(4))


def test_simple_model_is_regularised_balanced_logistic_regression():
    F = table()
    model = classify.make_simple_model(F.label).fit(F[["f1"]], F.label)
    clf = model.best_estimator_.named_steps["clf"]
    assert clf.class_weight == "balanced" and model.best_params_["clf__C"] in classify.SIMPLE_C_GRID
    p = model.predict_proba(F[["f1"]])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
    assert p[F.label == 1].mean() > p[F.label == 0].mean()


def test_simple_model_refuses_one_class():
    with pytest.raises(ValueError, match="2 success and 2 fail"):
        classify.make_simple_model([1, 1, 1, 0])


@pytest.fixture
def sim_uses_f2(monkeypatch):
    """In two_domains(), sim success depends on f2 only."""
    monkeypatch.setattr(classify, "DOMAIN_MODELS", {"sim": {"model": "simple", "features": ["f2"]}})


def test_sim_uses_simple_model_on_its_chosen_feature_and_real_keeps_svm(sim_uses_f2):
    F = two_domains()
    classify.train(F, COLS)
    bundle = classify._load()
    sim, real = bundle["models"]["sim"], bundle["models"]["real"]
    assert sim["model_type"] == "simple" and sim["feature_cols"] == ["f2"]
    assert real["model_type"] == "svm" and real["model"].best_estimator_.named_steps["clf"].kernel == "rbf"
    out = classify.predict(F.drop(columns="label"))
    rows = (F.domain == "sim").to_numpy()
    truth = np.where(F.label == 1, "success", "fail")[rows]
    assert (out.predicted_label.to_numpy()[rows] == truth).mean() > 0.8


def test_sim_falls_back_to_svm_with_a_warning_if_its_feature_is_missing(monkeypatch):
    monkeypatch.setattr(classify, "DOMAIN_MODELS", {"sim": {"model": "simple", "features": ["not_in_table"]}})
    with pytest.warns(UserWarning, match="falling back to the SVM"):
        classify.train(two_domains(), COLS)
    assert classify._load()["models"]["sim"]["model_type"] == "svm"


def test_sim_falls_back_if_its_feature_is_empty_for_sim(monkeypatch):
    monkeypatch.setattr(classify, "DOMAIN_MODELS", {"sim": {"model": "simple", "features": ["f3"]}})
    F = two_domains()
    F.loc[F.domain == "sim", "f3"] = np.nan
    with pytest.warns(UserWarning, match="falling back"):
        classify.train(F, COLS)
    assert classify._load()["models"]["sim"]["model_type"] == "svm"


def test_default_config_puts_the_finger_gap_model_on_sim():
    assert classify.DOMAIN_MODELS["sim"] == {"model": "simple", "features": ["fingers_gap_release"]}
    assert "real" not in classify.DOMAIN_MODELS


def test_describe_shows_model_type_and_features_per_domain(sim_uses_f2):
    classify.train(two_domains(), COLS)
    info = classify.describe().set_index("domain")
    assert info.loc["sim", "model_type"] == "simple" and info.loc["sim", "features"] == "f2"
    assert info.loc["real", "model_type"] == "svm"
    assert pd.isna(info.loc["sim", "inner_cv_accuracy"])
    assert set(info.loc["sim", "best_params"]) == {"clf__C"}
