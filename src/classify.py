
"""
Success/fail classification.

Owner: Imran
Final model code: src/classify.py

Architecture:
    - One classifier for real robot episodes.
    - One classifier for simulation episodes.
    - Each classifier uses only features available in its own domain.
    - Unknown or missing domains fall back to the default model.

Models (one per domain, see DOMAIN_MODELS):
    real: median imputation -> standardisation -> SelectKBest -> RBF SVM,
          k and C tuned by inner CV. Chosen by nested CV on 40 real
          development episodes (accuracy 0.75, AUC 0.79, Brier 0.199).
    sim:  median imputation -> standardisation -> logistic regression
          (balanced class weights, C tuned on Brier score) on one feature,
          fingers_gap_release. On 35 sim episodes the SVM was no better than
          guessing; this model reaches balanced accuracy 0.70, AUC 0.68.
    Evidence: results/classification.md (sections 1 and 3.6).

Real-data results do not represent simulation performance, and vice versa.
"""

import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import MODELS_DIR, RANDOM_STATE


# ============================================================
# Configuration
# ============================================================

MODEL_PATH = MODELS_DIR / "classifier.joblib"

K_GRID = (3, 5, 8)
C_GRID = (0.3, 1.0, 3.0)
SIMPLE_C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)   # logistic regression: small C = strong regularisation

# Per-domain model choice. Domains not listed use the SVM procedure (make_model)
# on all usable features. Evidence: results/classification.md section 3.6 and
# notebooks/imran_sim_classifier.ipynb (sim, 35 episodes, out-of-fold):
#   SVM on all sim features          balanced acc 0.49-0.58, AUC 0.42-0.58
#   logistic regression, finger gap  balanced acc 0.70,      AUC 0.68 (p = 0.023)
DOMAIN_MODELS = {
    "sim": {"model": "simple", "features": ["fingers_gap_release"]},
}

ALL = "all"

VALID_DOMAINS = {"real", "sim"}


# ============================================================
# Model construction
# ============================================================

def make_model(n_features: int, y) -> GridSearchCV:
    """
    Build an SVM pipeline and select hyperparameters using
    stratified cross-validation.

    Pipeline:
        1. Median imputation
        2. Standardisation
        3. SelectKBest feature selection
        4. RBF SVM
    """

    if n_features < 1:
        raise ValueError("At least one usable feature is required.")

    y = np.asarray(y, dtype=int)

    class_counts = np.bincount(y, minlength=2)
    min_class_count = int(class_counts.min())

    folds = min(5, min_class_count)

    if folds < 2:
        raise ValueError(
            "Need at least 2 success and 2 fail episodes to train."
        )

    pipeline = Pipeline([
        (
            "impute",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        (
            "scale",
            StandardScaler()
        ),
        (
            "select",
            SelectKBest(score_func=f_classif)
        ),
        (
            "clf",
            SVC(
                kernel="rbf",
                probability=True,
                random_state=RANDOM_STATE
            )
        ),
    ])

    # Avoid selecting more features than are available.
    k_values = [
        k for k in K_GRID
        if k < n_features
    ]

    k_values.append("all")

    param_grid = {
        "select__k": k_values,
        "clf__C": list(C_GRID),
    }

    inner_cv = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    return GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=inner_cv,
        scoring="accuracy",
        n_jobs=-1
    )


def make_simple_model(y) -> GridSearchCV:
    """
    Strongly regularised logistic regression for domains with very little
    data (sim: 35 episodes), where the SVM's probabilities are unreliable.

    Pipeline:
        1. Median imputation
        2. Standardisation
        3. Logistic regression with balanced class weights; C is chosen
           by inner CV on probability quality (Brier score), because the
           score metric uses success_prob directly.

    Same model as notebooks/imran_sim_classifier.ipynb.
    """

    y = np.asarray(y, dtype=int)
    folds = min(5, int(np.bincount(y, minlength=2).min()))

    if folds < 2:
        raise ValueError(
            "Need at least 2 success and 2 fail episodes to train."
        )

    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=5000)),
    ])

    return GridSearchCV(
        estimator=pipeline,
        param_grid={"clf__C": list(SIMPLE_C_GRID)},
        cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE),
        scoring="neg_brier_score",
    )


# ============================================================
# Feature preparation
# ============================================================

def _X(
    features: pd.DataFrame,
    feature_cols: list[str]
) -> pd.DataFrame:
    """
    Select features in the same order used during training.

    Missing columns are added as NaN.
    Missing values are handled by the model's imputer.
    """

    if not feature_cols:
        raise ValueError("The model has no feature columns.")

    return features.reindex(
        columns=feature_cols
    ).astype(float)


# ============================================================
# Domain handling
# ============================================================

def _domains(
    features: pd.DataFrame,
    allow_unknown: bool = False
) -> pd.Series:
    """
    Return a normalised domain for each episode.

    Supported values:
        real
        sim

    If no domain column exists, use the legacy single-model mode.
    Missing domains are represented by an empty string.
    """

    if "domain" not in features.columns:
        return pd.Series(
            ALL,
            index=features.index,
            dtype="string"
        )

    domains = (
        features["domain"]
        .astype("string")
        .fillna("")
        .str.strip()
        .str.lower()
    )

    invalid = sorted(
        set(domains) - VALID_DOMAINS - {""}
    )

    if invalid and not allow_unknown:
        raise ValueError(
            f"Unknown domain values: {invalid}. "
            f"Expected 'real', 'sim', or missing."
        )

    return domains


# ============================================================
# Training
# ============================================================

def _choose_model(domain: str, usable_cols: list[str]) -> tuple[str, list[str]]:
    """
    Pick the model type and features for one domain (see DOMAIN_MODELS).

    If a domain's chosen features are missing or empty in the training data,
    fall back to the SVM on all usable features and warn, so training never
    fails right before the demo.
    """

    spec = DOMAIN_MODELS.get(domain)

    if spec is None:
        return "svm", usable_cols

    chosen = [col for col in spec["features"] if col in usable_cols]

    if not chosen:
        warnings.warn(
            f"classifier ({domain}): features {spec['features']} are missing or empty; "
            f"falling back to the SVM on {len(usable_cols)} features",
            stacklevel=3,
        )
        return "svm", usable_cols

    return spec["model"], chosen


def train(
    features: pd.DataFrame,
    feature_cols: list[str]
) -> dict:
    """
    Train and save one classifier per domain.

    Each domain receives:
        - Its own training episodes.
        - Only features available in that domain.
        - Its own imputer, scaler, feature selector, and SVM.

    Returns:
        Dictionary containing fitted GridSearchCV models.
    """

    if "label" not in features.columns:
        raise ValueError(
            "Feature table must contain a 'label' column."
        )

    if features.empty:
        raise ValueError("Feature table is empty.")

    # Domain is routing information, not a model feature.
    feature_cols = [
        col for col in feature_cols
        if col not in ("episode", "label", "domain")
    ]

    if not feature_cols:
        raise ValueError("No numerical feature columns provided.")

    missing_cols = [
        col for col in feature_cols
        if col not in features.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing feature columns: {missing_cols}"
        )

    # Keep only episodes with known labels.
    labeled = features[
        features["label"].notna()
    ].copy()

    if labeled.empty:
        raise ValueError("No labeled episodes available.")

    # Check that labels are binary.
    labels = set(labeled["label"].unique())

    if not labels.issubset({0, 1, 0.0, 1.0}):
        raise ValueError(
            f"Labels must be 0 or 1. Found: {labels}"
        )

    domains = _domains(labeled)

    models = {}

    # Train each domain independently.
    for domain in sorted(set(domains) - {""}):

        part = labeled.loc[
            domains == domain
        ].copy()

        if part.empty:
            continue

        # Keep only features that contain valid values
        # and have more than one unique value in this domain.
        usable_cols = [
            col for col in feature_cols
            if part[col].notna().any()
            and part[col].nunique(dropna=True) > 1
        ]

        if not usable_cols:
            raise ValueError(
                f"No usable features available for domain '{domain}'."
            )

        y = part["label"].astype(int)

        # Check both classes are represented.
        if y.nunique() != 2:
            n_success = int((y == 1).sum())
            n_fail = int((y == 0).sum())

            raise ValueError(
                f"Training data must contain both classes: "
                f"found {n_success} success and {n_fail} fail."
            )

        model_type, usable_cols = _choose_model(domain, usable_cols)

        X = _X(part, usable_cols)

        if model_type == "simple":
            model = make_simple_model(y)
        else:
            model = make_model(n_features=len(usable_cols), y=y)

        model.fit(X, y)

        models[domain] = {
            "model": model,
            "model_type": model_type,
            "feature_cols": usable_cols,
            "n_train": int(len(part)),
            "n_success": int(y.sum()),
            "n_fail": int((y == 0).sum()),
            "best_params": model.best_params_,
            "inner_cv_accuracy": (
                round(float(model.best_score_), 3) if model_type == "svm" else None
            ),
        }

        print(
            f"[{domain}] Trained on {len(part)} episodes "
            f"({int(y.sum())} success, {int((y == 0).sum())} fail)"
        )

    if not models:
        raise ValueError(
            "No models were trained. "
            "Check the domain column and episode labels."
        )

    # The largest domain becomes the fallback model.
    default_domain = max(
        models,
        key=lambda d: models[d]["n_train"]
    )

    # Save all models together.
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    bundle = {
        "models": models,
        "default": default_domain,
        "sklearn_version": sklearn.__version__,
    }

    joblib.dump(
        bundle,
        MODEL_PATH
    )

    print(f"\nSaved classifier to: {MODEL_PATH}")
    print(f"Default domain: {default_domain}")

    return {
        domain: info["model"]
        for domain, info in models.items()
    }


# ============================================================
# Model loading
# ============================================================

def _load() -> dict:
    """
    Load saved classifier models.

    Supports older single-model bundles for backward compatibility.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Classifier model not found: {MODEL_PATH}\n"
            "Run: python scripts/train_models.py"
        )

    bundle = joblib.load(MODEL_PATH)

    # Backward compatibility with an older single-model file.
    if "models" not in bundle:

        bundle = {
            "models": {
                ALL: {
                    "model": bundle["model"],
                    "feature_cols": bundle["feature_cols"],
                }
            },
            "default": ALL,
        }

    saved_version = bundle.get("sklearn_version")

    if (
        saved_version
        and saved_version != sklearn.__version__
    ):
        warnings.warn(
            f"Classifier was trained with scikit-learn "
            f"{saved_version}, but the current version is "
            f"{sklearn.__version__}. "
            "Install the project's requirements or retrain.",
            stacklevel=2
        )

    if not bundle["models"]:
        raise ValueError("Saved classifier contains no models.")

    return bundle


# ============================================================
# Model information
# ============================================================

def describe() -> pd.DataFrame:
    """
    Return information about every saved domain classifier.
    """

    bundle = _load()

    rows = []

    for domain, info in bundle["models"].items():

        rows.append({
            "domain": domain,
            "model_type": info.get("model_type", "svm"),
            "features": ", ".join(info["feature_cols"]) if len(info["feature_cols"]) <= 3
                        else f"{len(info['feature_cols'])} features",
            "default": domain == bundle["default"],
            "n_train": info.get("n_train"),
            "n_success": info.get("n_success"),
            "n_fail": info.get("n_fail"),
            "n_features": len(info["feature_cols"]),
            "best_params": info.get("best_params"),
            "inner_cv_accuracy": info.get(
                "inner_cv_accuracy"
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# Prediction
# ============================================================

def predict(features: pd.DataFrame) -> pd.DataFrame:
    """
    Predict success/fail for each episode.

    Episodes are routed to their matching domain model.

    Unknown or missing domains use the default model.

    Returns:
        episode
        predicted_label
        success_prob
    """

    if "episode" not in features.columns:
        raise ValueError(
            "Input feature table must contain an 'episode' column."
        )

    if features.empty:
        return pd.DataFrame(
            columns=[
                "episode",
                "predicted_label",
                "success_prob"
            ]
        )

    bundle = _load()

    models = bundle["models"]
    default_domain = bundle["default"]

    domains = _domains(features, allow_unknown=True)

    # Route each episode to its own model.
    route = domains.where(
        domains.isin(list(models)),
        default_domain
    )

    probabilities = pd.Series(
        np.nan,
        index=features.index,
        dtype=float
    )

    for domain, row_indices in route.groupby(
        route,
        sort=False
    ).groups.items():

        model_info = models[domain]

        model = model_info["model"]
        feature_cols = model_info["feature_cols"]

        X = _X(
            features.loc[row_indices],
            feature_cols
        )

        # Find the probability column for label 1 (success).
        class_labels = model.classes_
        success_position = np.flatnonzero(
            class_labels == 1
        )

        if len(success_position) != 1:
            raise ValueError(
                f"Model for '{domain}' does not contain "
                "a success class (label 1)."
            )

        probs = model.predict_proba(X)[
            :, success_position[0]
        ]

        probabilities.loc[row_indices] = probs

    if probabilities.isna().any():
        raise ValueError(
            "Some episodes did not receive a prediction."
        )

    return pd.DataFrame({
        "episode": features["episode"].to_numpy(),
        "predicted_label": [
            "success" if p >= 0.5 else "fail"
            for p in probabilities
        ],
        "success_prob": probabilities.round(3).to_numpy(),
    })
