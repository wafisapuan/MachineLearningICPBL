"""Evaluate the trained models on a labeled folder: the Dec 12 hold-out check. Owner: Imran

    python scripts/evaluate_holdout.py --final            # the hold-out, ONCE, on Dec 12
    python scripts/evaluate_holdout.py --data data/raw    # any other labeled folder (pipeline check)

Run scripts/train_models.py first: this script never trains, it only loads models/.
The hold-out folder is refused without --final, so the test set can't be looked at by
accident (it happened twice during development; see classification.md section 4).

Writes <prefix>_predictions.csv (one row per episode) and <prefix>_summary.csv, and prints
a markdown table. Prefix: results/holdout with --final, otherwise results/evaluation.

Reports, separately for real and sim (and overall):
  accuracy, balanced accuracy (mean of the success and fail hit rates; 0.5 = guessing),
  ROC AUC (ranking quality of success_prob), Brier score (probability error, lower = better),
  and the four kinds of answers: success caught, success missed, fail caught, fail missed.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import classify, cluster, metric  # noqa: E402
from src.config import DATA_HOLDOUT, RESULTS_DIR  # noqa: E402
from src.features import build_table  # noqa: E402
from src.load import load_folder  # noqa: E402


# Sim failure types from the team's video review (sim_dataset_update.md), training + hold-out.
# Real failures were not reviewed one by one, so real episodes get no type.
SIM_FAILURE_TYPES = {
    **{n: "spin at release" for n in (13, 16, 17, 18, 19, 22, 26, 29, 35, 37, 38, 42, 45, 46, 50)},
    **{n: "bad grasp" for n in (11, 14, 23, 25, 34, 40, 53, 55)},
    **{n: "hits box" for n in (41, 47, 51)},
}


def failure_type(episode: str, domain: str, true_label: int):
    """The reviewed failure type of a sim fail episode, else None."""
    if domain != "sim" or true_label != 0:
        return None
    return SIM_FAILURE_TYPES.get(int(str(episode)[-6:]), "not reviewed")


def failure_breakdown(pred: pd.DataFrame) -> pd.DataFrame:
    """For each sim failure type: how many fails, how many caught (predicted fail)."""
    fails = pred[pred["failure_type"].notna()]
    if fails.empty:
        return pd.DataFrame(columns=["failure_type", "fails", "caught", "missed"])
    caught = fails["predicted_label"] == "fail"
    out = (fails.assign(caught=caught, missed=~caught)
                .groupby("failure_type")[["caught", "missed"]].sum().astype(int))
    out.insert(0, "fails", out["caught"] + out["missed"])
    return out.reset_index()


def check_target(data_dir, final: bool) -> Path:
    """Which folder to evaluate. The hold-out needs --final; --final means the hold-out."""
    if final:
        if data_dir is not None and Path(data_dir).resolve() != DATA_HOLDOUT.resolve():
            raise SystemExit("--final always evaluates data/holdout; leave out --data.")
        return DATA_HOLDOUT
    if data_dir is None:
        raise SystemExit("Give --data <labeled folder>, or --final for the one-time hold-out check.")
    target = Path(data_dir)
    if target.resolve() == DATA_HOLDOUT.resolve() or DATA_HOLDOUT.resolve() in target.resolve().parents:
        raise SystemExit("This is the hold-out (test set). It is evaluated once, on Dec 12, with --final.")
    return target


def per_episode(data_dir) -> pd.DataFrame:
    """Run the trained pipeline (as demo.py does) and keep the true label and domain."""
    episodes, labels = load_folder(data_dir)
    unlabeled = sorted(e for e, y in labels.items() if y is None)
    if unlabeled:
        raise SystemExit(f"{len(unlabeled)} episodes have no success/fail label (e.g. {unlabeled[0]}); "
                         f"evaluation needs success/ and fail/ folders.")
    features = build_table(episodes)
    out = classify.predict(features).merge(cluster.assign(features), on="episode")
    out["score"] = metric.score(features, out["success_prob"]).to_numpy()
    out.insert(1, "domain", features["domain"].to_numpy())
    out.insert(2, "true_label", out["episode"].map(labels).astype(int))
    out["correct"] = (out["predicted_label"] == np.where(out["true_label"] == 1, "success", "fail"))
    out["failure_type"] = [failure_type(e, d, y) for e, d, y in zip(out["episode"], out["domain"], out["true_label"])]
    return out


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


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate the trained models on a labeled folder, per domain.")
    ap.add_argument("--data", help="labeled folder (success/ and fail/ subfolders, any domain layout)")
    ap.add_argument("--final", action="store_true", help="the one-time hold-out check (data/holdout)")
    args = ap.parse_args(argv)

    target = check_target(args.data, args.final)
    pred = per_episode(target)
    summary = summarize(pred)

    prefix = RESULTS_DIR / ("holdout" if args.final else "evaluation")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(f"{prefix}_predictions.csv", index=False)
    summary.round(3).to_csv(f"{prefix}_summary.csv", index=False)

    print(f"\nEvaluated {len(pred)} episodes from {target}\n")
    print(to_markdown(summary))
    types = failure_breakdown(pred)
    if len(types):
        print("\nSim failures by type (from the team's video review):")
        print(types.to_string(index=False))
    wrong = pred[~pred["correct"]]
    print(f"\nWrong predictions ({len(wrong)}):")
    print(wrong[["episode", "domain", "true_label", "predicted_label", "success_prob", "failure_type",
                 "cluster_name", "score"]]
          .to_string(index=False) if len(wrong) else "  none")
    print(f"\n-> {prefix}_predictions.csv, {prefix}_summary.csv")


if __name__ == "__main__":
    main()
