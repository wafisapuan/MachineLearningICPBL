"""Evaluate the trained models on a labeled folder: the Dec 12 hold-out check. Owner: Imran

Reports, separately for real and sim (and overall):
  accuracy, balanced accuracy (mean of the success and fail hit rates; 0.5 = guessing),
  ROC AUC (ranking quality of success_prob), Brier score (probability error, lower = better),
  and the four kinds of answers: success caught, success missed, fail caught, fail missed.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, roc_auc_score


def summarize(pred: pd.DataFrame) -> pd.DataFrame:
    """One row per domain plus "all".

    `pred` needs columns: domain, true_label (1 = success, 0 = fail),
    predicted_label ("success" / "fail"), success_prob.
    """
    rows = []
    groups = [(d, part) for d, part in pred.groupby("domain", sort=True)] + [("all", pred)]
    for domain, part in groups:
        y = part["true_label"].astype(int).to_numpy()
        yhat = (part["predicted_label"] == "success").astype(int).to_numpy()
        p = part["success_prob"].astype(float).to_numpy()
        both = len(np.unique(y)) == 2
        rows.append({
            "domain": domain,
            "n": len(part),
            "n_success": int(y.sum()),
            "n_fail": int((y == 0).sum()),
            "accuracy": accuracy_score(y, yhat),
            "balanced_accuracy": balanced_accuracy_score(y, yhat) if both else np.nan,
            "roc_auc": roc_auc_score(y, p) if both else np.nan,
            "brier": brier_score_loss(y, p, labels=[0, 1]),
            "success_caught": int(((y == 1) & (yhat == 1)).sum()),
            "success_missed": int(((y == 1) & (yhat == 0)).sum()),
            "fail_caught": int(((y == 0) & (yhat == 0)).sum()),
            "fail_missed": int(((y == 0) & (yhat == 1)).sum()),
        })
    return pd.DataFrame(rows)


def to_markdown(summary: pd.DataFrame) -> str:
    """Summary as a markdown table, ready to paste into results/classification.md."""
    def f(x):
        return "n/a" if pd.isna(x) else f"{x:.2f}"

    lines = ["| Domain | Episodes | Accuracy | Balanced acc | ROC AUC | Brier | Success caught / missed | Fail caught / missed |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary.itertuples():
        lines.append(f"| {r.domain} | {r.n} ({r.n_success} success / {r.n_fail} fail) | {f(r.accuracy)} | "
                     f"{f(r.balanced_accuracy)} | {f(r.roc_auc)} | {f(r.brier)} | "
                     f"{r.success_caught} / {r.success_missed} | {r.fail_caught} / {r.fail_missed} |")
    return "\n".join(lines)
