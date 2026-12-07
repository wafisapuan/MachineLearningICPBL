"""Clustering robot episodes into human-readable attempt types.

Owner: Elisya (Clustering & Visualization Lead)

How it works (one model per environment):
    1. Real and sim episodes are clustered SEPARATELY, because they use different
       robots arms, objects and features, and they fail for different reasons.
    2. For each environment we take a small set of features that describe HOW the
       robot moved (speed, time, path, how closely the arm follows its command...).
    3. Missing values are filled with the training median, then every feature is
       standardised (mean 0, std 1) so no feature dominates just because of its units.
    4. k-means (Lecture 06) groups similar episodes together.
    5. Clusters are renumbered from slowest to fastest arm (mean_speed), so the
       cluster numbers, and therefore the names, are always the same after retraining.

The success/fail label is NEVER used to build the clusters. It is only used
afterwards, in describe(), to explain them.

Used by:
    scripts/train_models.py  -> cluster.fit(all_rows)
    demo.py                  -> cluster.assign(features)
    notebooks/elisya_clustering.ipynb -> cluster.describe(...)
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, RANDOM_STATE

MODEL_PATH = MODELS_DIR / "cluster.joblib"

# ----------------------------------------------------------------------
# Settings per environment. Chosen in notebooks/elisya_clustering.ipynb.
# ----------------------------------------------------------------------

DOMAIN_SETTINGS = {
    "real": {
        "k": 3,
        "features": [
            "duration",         # total time of the attempt (s)
            "mean_speed",       # average arm speed
            "path_length",      # total distance travelled by the arm joints
            "track_err",        # how far the arm lags behind its command (mean)
            "carry_err_max",    # biggest lag while carrying the bottle
            "release_speed",    # arm speed around the moment the hand opens
            "settle_abs",       # |shoulder pitch change| in the last 1 s before release
        ],
        # Cluster 0 = slowest arm ... cluster k-1 = fastest arm.
        "names": {
            0: "Slow attempt",
            1: "Medium-speed, compact attempt",
            2: "Fast attempt",
        },
    },
    "sim": {
        "k": 3,
        "features": [
            "duration",
            "mean_speed",
            "path_length",
            "track_err",
            "finger_closure_mean",
            "finger_closure_max",
            "finger_action_state_gap_mean",
        ],
        "names": {
            0: "Standard attempt",
            1: "Long attempt (re-grasp or extra reaching)",
            2: "Fast attempt with large command lag",
        },
    },
}

ORDER_FEATURE = "mean_speed"  # used to renumber clusters from slow to fast


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def add_derived_features(features: pd.DataFrame) -> pd.DataFrame:
    """Add features that clustering needs but the feature table doesn't have yet."""
    out = features.copy()
    if "shoulder_settle_last1s" in out.columns:
        # Direction of the shoulder movement doesn't matter, only how much it moved.
        out["settle_abs"] = out["shoulder_settle_last1s"].abs()
    return out


def _domains(features: pd.DataFrame) -> pd.Series:
    if "domain" in features.columns:
        return features["domain"].astype(str)
    return features["episode"].astype(str).str.split("_").str[0]


def make_model(k: int) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("km", KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE)),
    ])


def _order_map(model: Pipeline, cols: list[str]) -> dict[int, int]:
    """Map raw k-means ids to ids sorted by the cluster centre's mean_speed."""
    centres = model.named_steps["km"].cluster_centers_
    speed = centres[:, cols.index(ORDER_FEATURE)]
    return {int(raw): new for new, raw in enumerate(np.argsort(speed))}


# ----------------------------------------------------------------------
# Main functions
# ----------------------------------------------------------------------

def fit(features: pd.DataFrame, save: bool = True) -> dict:
    """Train one k-means model per environment on the development feature table."""
    features = add_derived_features(features)
    domains = _domains(features)
    bundle = {}

    for domain, settings in DOMAIN_SETTINGS.items():
        rows = features[domains == domain]
        cols = [c for c in settings["features"] if c in rows.columns and rows[c].notna().any()]
        missing = set(settings["features"]) - set(cols)
        if missing:
            print(f"[cluster] {domain}: features not available, skipped: {sorted(missing)}")
        if len(rows) < settings["k"] or ORDER_FEATURE not in cols:
            print(f"[cluster] {domain}: not enough data, no model trained")
            continue

        model = make_model(settings["k"]).fit(rows[cols])
        bundle[domain] = {
            "model": model,
            "feature_cols": cols,
            "order": _order_map(model, cols),
            "names": settings["names"],
            "n_train": len(rows),
        }
        print(f"[cluster] {domain}: k={settings['k']}, {len(rows)} episodes, {len(cols)} features")

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)
    return bundle


def predict(features: pd.DataFrame, bundle: dict | None = None) -> pd.DataFrame:
    """Cluster id and name for every episode (uses the saved model by default)."""
    if bundle is None:
        bundle = joblib.load(MODEL_PATH)
    features = add_derived_features(features).reset_index(drop=True)
    domains = _domains(features)

    ids = pd.Series(-1, index=features.index, dtype=int)
    names = pd.Series("Unknown (no cluster model)", index=features.index, dtype=object)

    for domain, info in bundle.items():
        mask = domains == domain
        if not mask.any():
            continue
        X = features.loc[mask].reindex(columns=info["feature_cols"])  # missing column -> NaN -> median
        raw = info["model"].predict(X)
        new = [info["order"][int(r)] for r in raw]
        ids[mask] = new
        names[mask] = [info["names"].get(i, f"{domain} cluster {i}") for i in new]

    return pd.DataFrame({
        "episode": features["episode"].to_numpy(),
        "cluster_id": ids.to_numpy(),
        "cluster_name": names.to_numpy(),
    })


def assign(features: pd.DataFrame) -> pd.DataFrame:
    """Used by demo.py: returns episode, cluster_id, cluster_name."""
    return predict(features)


def describe(features: pd.DataFrame, bundle: dict | None = None, domain: str = "real") -> pd.DataFrame:
    """Evidence table for one environment: average (standardised) feature values per cluster,
    cluster size and success rate. Positive = above the average episode, negative = below."""
    if bundle is None:
        bundle = joblib.load(MODEL_PATH)
    info = bundle[domain]
    rows = add_derived_features(features)
    rows = rows[_domains(rows) == domain].reset_index(drop=True)
    pred = predict(rows, bundle)

    X = info["model"][:-1].transform(rows.reindex(columns=info["feature_cols"]))  # impute + scale
    table = pd.DataFrame(X, columns=info["feature_cols"]).groupby(pred["cluster_id"]).mean().round(2)
    table.insert(0, "name", [info["names"].get(i, "") for i in table.index])
    table["n_episodes"] = pred["cluster_id"].value_counts().sort_index()
    if "label" in rows.columns and rows["label"].notna().any():
        table["success_rate"] = rows["label"].groupby(pred["cluster_id"]).mean().round(2)
    table.index.name = "cluster_id"
    return table
