"""Compare classifiers with nested cross-validation (honest scores for the report).

    python scripts/compare_classifiers.py

Reads results/features.csv (training episodes only; the hold-out is never in it).
If the table has a "domain" column, each domain (real / sim) is compared separately.
Every model is the full procedure: impute -> scale -> keep k best features -> model,
with k and the model's main setting picked by inner 5-fold CV (so the outer score
doesn't reward choices made on the same data). The SVM is exactly src/classify.py's model.

Writes results/classifier_comparison.csv.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classify  # noqa: E402
from src.config import FEATURES_CSV, RANDOM_STATE, RESULTS_DIR  # noqa: E402

warnings.filterwarnings("ignore")
OUT = RESULTS_DIR / "classifier_comparison.csv"
SKIP = ("episode", "label", "domain", "n_grasps")   # n_grasps is constant -> no information


def tuned(model, grid, n_features, y, scale=True):
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    steps += [("scale", StandardScaler())] if scale else []
    steps += [("select", SelectKBest(f_classif)), ("clf", model)]
    grid = {"select__k": [k for k in classify.K_GRID if k < n_features] + ["all"], **grid}
    folds = int(min(5, np.bincount(y).min()))
    return GridSearchCV(Pipeline(steps), grid, cv=StratifiedKFold(folds, shuffle=True, random_state=RANDOM_STATE))


def compare(F: pd.DataFrame, repeats: int = 6) -> pd.DataFrame:
    cols = [c for c in F.columns if c not in SKIP and F[c].notna().any()]
    X, y = F[cols].astype(float), F["label"].astype(int).to_numpy()
    models = {
        "Logistic regression": tuned(LogisticRegression(max_iter=5000), {"clf__C": [0.03, 0.1, 0.3, 1]}, len(cols), y),
        "Random forest": tuned(RandomForestClassifier(300, random_state=RANDOM_STATE),
                               {"clf__min_samples_leaf": [1, 3]}, len(cols), y, scale=False),
        "SVM (RBF) [final]": classify.make_model(len(cols), y),
    }
    outer = RepeatedStratifiedKFold(n_splits=int(min(5, np.bincount(y).min())), n_repeats=repeats,
                                    random_state=RANDOM_STATE + 1)
    rows = [{"model": "Always majority class", "accuracy": max(y.mean(), 1 - y.mean()), "accuracy_std": 0.0,
             "roc_auc": 0.5, "brier": float(((y.mean() - y) ** 2).mean())}]
    for name, m in models.items():
        s = cross_validate(m, X, y, cv=outer, scoring={"acc": "accuracy", "auc": "roc_auc", "brier": "neg_brier_score"})
        rows.append({"model": name, "accuracy": s["test_acc"].mean(), "accuracy_std": s["test_acc"].std(),
                     "roc_auc": s["test_auc"].mean(), "brier": -s["test_brier"].mean()})
    out = pd.DataFrame(rows)
    out.insert(0, "n_features", len(cols))
    out.insert(0, "n_episodes", len(F))
    return out


if __name__ == "__main__":
    F = pd.read_csv(FEATURES_CSV, dtype={"episode": str})
    F = F[F["label"].notna()]
    groups = F.groupby("domain") if "domain" in F.columns else [("all", F)]
    results = []
    for domain, part in groups:
        r = compare(part)
        r.insert(0, "domain", domain)
        results.append(r)
        print(f"\n== {domain}: {len(part)} episodes ==")
        print(r.drop(columns=["domain"]).round(3).to_string(index=False))
    pd.concat(results).round(3).to_csv(OUT, index=False)
    print(f"\n-> {OUT}")
