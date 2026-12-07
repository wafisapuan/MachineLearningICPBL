"""Compare classifiers with nested cross-validation (honest scores for the report).

    python scripts/compare_classifiers.py

Reads results/features.csv (training episodes only; the hold-out is never in it).
If the table has a "domain" column, each domain (real / sim) is compared separately.
Every model is the full procedure: impute -> scale -> (keep k best features) -> model,
with k and the model's main setting picked by inner 5-fold CV (so the outer score
doesn't reward choices made on the same data). The row marked [final] is exactly the
model src/classify.py trains for that domain (see classify.DOMAIN_MODELS).

Writes results/classifier_comparison.csv. Takes about 15 minutes (the random forest
and SVM are re-tuned inside every outer fold).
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


def compare(F: pd.DataFrame, domain: str = "all", repeats: int = 6) -> pd.DataFrame:
    cols = [c for c in F.columns if c not in SKIP and F[c].notna().any() and F[c].nunique() > 1]
    y = F["label"].astype(int).to_numpy()
    model_type, final_cols = classify._choose_model(domain, cols)   # what classify.train() uses
    svm_name = "SVM (RBF), all features" + (" [final]" if model_type == "svm" else "")
    models = {
        "Logistic regression, all features": (tuned(LogisticRegression(max_iter=5000), {"clf__C": [0.03, 0.1, 0.3, 1]}, len(cols), y), cols),
        "Random forest, all features": (tuned(RandomForestClassifier(300, random_state=RANDOM_STATE),
                                              {"clf__min_samples_leaf": [1, 3]}, len(cols), y, scale=False), cols),
        svm_name: (classify.make_model(len(cols), y), cols),
    }
    if model_type == "simple":
        models[f"Simple logistic regression on {', '.join(final_cols)} [final]"] = (classify.make_simple_model(y), final_cols)
    outer = RepeatedStratifiedKFold(n_splits=int(min(5, np.bincount(y).min())), n_repeats=repeats,
                                    random_state=RANDOM_STATE + 1)
    rows = [{"model": "Always majority class", "accuracy": max(y.mean(), 1 - y.mean()), "accuracy_std": 0.0,
             "roc_auc": 0.5, "brier": float(((y.mean() - y) ** 2).mean())}]
    for name, (m, mcols) in models.items():
        s = cross_validate(m, F[mcols].astype(float), y, cv=outer,
                           scoring={"acc": "accuracy", "bal": "balanced_accuracy", "auc": "roc_auc", "brier": "neg_brier_score"})
        rows.append({"model": name, "n_features": len(mcols), "accuracy": s["test_acc"].mean(),
                     "accuracy_std": s["test_acc"].std(), "balanced_accuracy": s["test_bal"].mean(),
                     "roc_auc": s["test_auc"].mean(), "brier": -s["test_brier"].mean()})
    rows[0].update({"n_features": 0, "balanced_accuracy": 0.5})
    out = pd.DataFrame(rows)
    out.insert(0, "n_episodes", len(F))
    return out


if __name__ == "__main__":
    F = pd.read_csv(FEATURES_CSV, dtype={"episode": str})
    F = F[F["label"].notna()]
    groups = F.groupby("domain") if "domain" in F.columns else [("all", F)]
    results = []
    for domain, part in groups:
        r = compare(part, domain)
        r.insert(0, "domain", domain)
        results.append(r)
        print(f"\n== {domain}: {len(part)} episodes ==")
        print(r.drop(columns=["domain"]).round(3).to_string(index=False))
    pd.concat(results).round(3).to_csv(OUT, index=False)
    print(f"\n-> {OUT}")
