"""0–100 quality score. Owner: Wafi. Design and justification: results/metric.md

    score = 100 × ( w_success · success_prob  +  Σ w_term · percentile(term) )

- Each environment (domain) has its own terms and weights, because real and sim fail
  for different reasons (real: bottle tips because the arm is still moving at release;
  sim: cube spins because the fingers lag behind the "open" command, or is pinched).
- success_prob comes from that domain's classifier (src/classify.py).
- percentile(term) = where the episode's value falls among that domain's TRAINING
  episodes: 0 = worst seen, 1 = best seen (flipped when lower is better).
  fit_scaling() saves those training values to models/metric_reference.json, so test
  episodes are always compared with the training data, never with each other.

Missing-data rules (so the demo never crashes or returns NaN for one bad feature):
- No "domain" column -> every row is "real".
- A term whose feature column is missing at fit time is dropped for that domain and
  the remaining weights are rescaled to sum to 1 (a warning says which term).
- A single missing value (e.g. no release found) counts as 0.5 = an average episode.
- A domain with no saved reference (unknown or not trained) is scored on
  success_prob alone.

Usage:
    metric.fit_scaling(train_features)               # scripts/train_models.py
    metric.score(features, success_prob)             # 0–100 per episode (demo.py)
    metric.breakdown(features, success_prob)         # points per term + weakest term
"""
import json
import warnings

import numpy as np
import pandas as pd

from src.config import MODELS_DIR

REFERENCE_PATH = MODELS_DIR / "metric_reference.json"

# Weight of the classifier's success probability, per domain.
SUCCESS_WEIGHT = {"real": 0.50, "sim": 0.40}

# Quality terms per domain: term name -> (feature column, better when, weight).
# Weights of each domain (success weight + its terms) add up to 1.
TERMS = {
    "real": {
        "release_stability": ("shoulder_settle_last1s", "lower", 0.25),  # arm still at release
        "efficiency":        ("duration", "lower", 0.15),                # no hesitation
        "grip_quality":      ("thumb_carry_mean", "lower", 0.10),        # no thumb pinch
    },
    "sim": {
        "release_smoothness": ("fingers_gap_release", "higher", 0.30),   # fingers follow "open"
        "grasp_quality":      ("thumb_hold", "lower", 0.30),             # cube in the hand, not pinched
    },
}

NEUTRAL = 0.5   # percentile used for a missing value


def _check_weights():
    for d, terms in TERMS.items():
        total = SUCCESS_WEIGHT[d] + sum(w for _, _, w in terms.values())
        assert abs(total - 1) < 1e-9, f"{d} weights add up to {total}, not 1"


_check_weights()


def _domains(features: pd.DataFrame) -> pd.Series:
    if "domain" not in features.columns:
        return pd.Series("real", index=features.index)
    return features["domain"].astype("string").fillna("").str.strip().str.lower()


def fit_scaling(train_features: pd.DataFrame) -> dict:
    """Save each domain's training values of every term's feature (TRAINING data only)."""
    dom = _domains(train_features)
    reference = {}
    for d, terms in TERMS.items():
        rows = train_features[dom == d]
        if rows.empty:
            continue
        values, dropped = {}, []
        for term, (feat, _, _) in terms.items():
            col = rows[feat].dropna().astype(float) if feat in rows.columns else pd.Series(dtype=float)
            if col.empty:
                dropped.append(term)
            else:
                values[feat] = sorted(col.tolist())
        if dropped:
            warnings.warn(f"metric ({d}): no training values for {dropped}; these terms are "
                          f"left out and the other weights rescaled", stacklevel=2)
        reference[d] = {"n_train": int(len(rows)), "values": values}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REFERENCE_PATH.write_text(json.dumps(reference, indent=1))
    return reference


def _percentile(x: np.ndarray, ref: list, better: str) -> np.ndarray:
    """Share of training values below x (ties count half); flipped if lower is better."""
    ref = np.asarray(ref, dtype=float)
    below = np.searchsorted(ref, x, side="left")
    equal = np.searchsorted(ref, x, side="right") - below
    p = (below + 0.5 * equal) / len(ref)
    p = 1 - p if better == "lower" else p
    return np.where(np.isnan(x), NEUTRAL, p)


def _active_weights(d: str, reference: dict) -> tuple[float, dict]:
    """Success weight and {term: (feat, better, weight)} after dropping unfitted terms."""
    if d not in reference:
        return 1.0, {}
    fitted = reference[d]["values"]
    terms = {t: v for t, v in TERMS[d].items() if v[0] in fitted}
    total = SUCCESS_WEIGHT[d] + sum(w for _, _, w in terms.values())
    return SUCCESS_WEIGHT[d] / total, {t: (f, b, w / total) for t, (f, b, w) in terms.items()}


def breakdown(features: pd.DataFrame, success_prob) -> pd.DataFrame:
    """One row per episode: domain, points from each part, score, and the weakest part."""
    reference = json.loads(REFERENCE_PATH.read_text())
    prob = np.asarray(success_prob, dtype=float)
    dom = _domains(features).to_numpy()
    out = pd.DataFrame({"domain": dom}, index=features.index)
    lost = pd.DataFrame(index=features.index)          # points lost per part (for "weakest")

    out["success_points"] = np.nan
    for d in pd.unique(dom):
        rows = dom == d
        w_success, terms = _active_weights(d, reference)
        out.loc[rows, "success_points"] = 100 * w_success * prob[rows]
        lost.loc[rows, "success"] = 100 * w_success * (1 - prob[rows])
        for term, (feat, better, w) in terms.items():
            x = (features.loc[rows, feat].to_numpy(dtype=float) if feat in features.columns
                 else np.full(rows.sum(), np.nan))
            pct = _percentile(x, reference[d]["values"][feat], better)
            out.loc[rows, f"{term}_points"] = 100 * w * pct
            lost.loc[rows, term] = 100 * w * (1 - pct)

    point_cols = [c for c in out.columns if c.endswith("_points")]
    out["score"] = out[point_cols].sum(axis=1, min_count=1).where(~np.isnan(prob)).round(1)
    out["weakest"] = lost.idxmax(axis=1, skipna=True).where(~np.isnan(prob))
    return out


def score(features: pd.DataFrame, success_prob) -> pd.Series:
    """Return a 0–100 score per episode (NaN only if success_prob is NaN)."""
    return breakdown(features, success_prob)["score"].rename("score")