"""Success/fail classification. Owner: Imran (final model due Dec 8)

Experiments go in notebooks/imran_*.ipynb; the FINAL model code lives here.

Final model (chosen with nested cross-validation on the 40 real training episodes,
22 features; 5-fold x 6 outer, 5-fold inner; see scripts/compare_classifiers.py):
  model                 accuracy   AUC    Brier (probability error, lower = better)
  always "success"        0.575     -     0.244
  logistic regression     0.67     0.68   0.236
  random forest           0.69     0.74   0.226
  SVM (RBF)               0.71     0.78   0.209   <- chosen: best on all three
The model is the whole procedure that was scored: impute -> scale -> keep the k most
informative features -> SVM, where k and C are picked by 5-fold CV inside training.
With ~40 episodes, choosing them on the same data without inner CV would overfit.

One model per environment: if the feature table has a "domain" column ("real" / "sim"),
train() fits a separate model for each domain (real bottle and sim cube fail for different
reasons), and predict() sends each episode to its own domain's model. Episodes with an
unknown or missing domain go to the model trained on the most episodes. Without a "domain"
column everything is one model, as before.

Demo-day safety:
  - Missing feature values (NaN) are filled with the training median inside the model.
  - A feature column that is missing from the new data is added as NaN (then filled),
    so a feature that only exists in one environment can't crash predict().
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import MODELS_DIR, RANDOM_STATE

MODEL_PATH = MODELS_DIR / "classifier.joblib"
K_GRID = (3, 5, 8)          # how many features to keep (plus "all")
C_GRID = (0.3, 1.0, 3.0)    # SVM regularisation: smaller = simpler boundary


def make_model(n_features: int, y) -> GridSearchCV:
    """impute -> scale -> keep k best features -> SVM (RBF); k and C chosen by inner CV."""
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif)),
        ("clf", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
    ])
    grid = {"select__k": [k for k in K_GRID if k < n_features] + ["all"], "clf__C": list(C_GRID)}
    folds = int(min(5, np.bincount(np.asarray(y, dtype=int)).min()))
    if folds < 2:
        raise ValueError("need at least 2 success and 2 fail episodes to train")
    return GridSearchCV(pipe, grid, cv=StratifiedKFold(folds, shuffle=True, random_state=RANDOM_STATE),
                        scoring="accuracy")


def _X(features: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """The model's columns in training order; columns missing from `features` become NaN."""
    return features.reindex(columns=feature_cols).astype(float)


ALL = "all"     # domain key used when the table has no "domain" column


def _domains(features: pd.DataFrame) -> pd.Series:
    if "domain" in features.columns:
        return features["domain"].astype("string").fillna("").str.strip().str.lower()
    return pd.Series(ALL, index=features.index)


def train(features: pd.DataFrame, feature_cols: list[str]) -> dict:
    """Fit one model per domain on every labeled episode (rows with missing values are kept).
    Features that are empty for a whole domain (e.g. sim-only clues on real data) are left
    out of that domain's model. Returns {domain: fitted model}."""
    labeled = features[features["label"].notna()]
    dom = _domains(labeled)
    models = {}
    for d in sorted(set(dom) - {""}):
        part = labeled[dom == d]
        cols = [c for c in feature_cols if part[c].notna().any()] if set(feature_cols) <= set(part) else feature_cols
        y = part["label"].astype(int)
        models[d] = {"model": make_model(len(cols), y).fit(_X(part, cols), y),
                     "feature_cols": cols, "n_train": int(len(part))}
    if not models:
        raise ValueError("no labeled episodes with a domain to train on")
    default = max(models, key=lambda d: models[d]["n_train"])
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "default": default}, MODEL_PATH)
    return {d: m["model"] for d, m in models.items()}


def _load() -> dict:
    bundle = joblib.load(MODEL_PATH)
    if "models" not in bundle:                       # file saved by an older version: one model
        bundle = {"models": {ALL: {"model": bundle["model"], "feature_cols": bundle["feature_cols"]}},
                  "default": ALL}
    return bundle


def predict(features: pd.DataFrame) -> pd.DataFrame:
    """Returns episode, predicted_label, success_prob (in the same row order as `features`)."""
    bundle = _load()
    dom = _domains(features)
    route = dom.where(dom.isin(list(bundle["models"])), bundle["default"])
    prob = pd.Series(np.nan, index=features.index)
    for d, rows in route.groupby(route).groups.items():
        m = bundle["models"][d]
        prob.loc[rows] = m["model"].predict_proba(_X(features.loc[rows], m["feature_cols"]))[:, 1]
    return pd.DataFrame({
        "episode": features["episode"].to_numpy(),
        "predicted_label": ["success" if p >= 0.5 else "fail" for p in prob],
        "success_prob": prob.round(3).to_numpy(),
    })
