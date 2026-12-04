"""Success/fail classification. Owner: Imran (final model due Dec 8)

Experiments go in notebooks/imran_*.ipynb; the FINAL model code lives here.

Demo-day safety:
  - Missing feature values (NaN) are filled with the training median inside the model.
  - A feature column that is missing from the new data is added as NaN (then filled),
    so a feature that only exists in one environment can't crash predict().
"""
import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, RANDOM_STATE

MODEL_PATH = MODELS_DIR / "classifier.joblib"


def make_model() -> Pipeline:
    """Baseline. TODO (Imran): replace with the best model after comparison."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


def _X(features: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """The model's columns in training order; columns missing from `features` become NaN."""
    return features.reindex(columns=feature_cols).astype(float)


def train(features: pd.DataFrame, feature_cols: list[str]) -> Pipeline:
    """Fit on every labeled episode (rows with missing feature values are kept)."""
    labeled = features[features["label"].notna()]
    model = make_model().fit(_X(labeled, feature_cols), labeled["label"].astype(int))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_cols": feature_cols}, MODEL_PATH)
    return model


def predict(features: pd.DataFrame) -> pd.DataFrame:
    """Returns episode, predicted_label, success_prob."""
    bundle = joblib.load(MODEL_PATH)
    prob = bundle["model"].predict_proba(_X(features, bundle["feature_cols"]))[:, 1]
    return pd.DataFrame({
        "episode": features["episode"].to_numpy(),
        "predicted_label": ["success" if p >= 0.5 else "fail" for p in prob],
        "success_prob": prob.round(3),
    })
