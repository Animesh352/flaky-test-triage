"""Train on FlakeFlagger, test on IDoFT projects the models have never seen.

Only the code-only models are scored, since IDoFT has no FlakeFlagger metrics.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from .evaluate import bootstrap_ci, per_project_chance, per_project_pr_auc, point_metrics
from .features import MODELS
from .train import load


def top_share_recall(y, s, groups, top: float = 0.1) -> float:
    """Share of flaky tests that land in the top `top` of their own project's scores."""
    pct = pd.Series(s).groupby(np.asarray(groups)).rank(pct=True, method="first").to_numpy()
    y = np.asarray(y)
    return float((pct[y == 1] > 1 - top).mean())


def summarize(y, s, groups) -> dict[str, float | str]:
    y, groups = np.asarray(y), np.asarray(groups)
    ci = bootstrap_ci(y, s, groups=groups)
    m = point_metrics(y, s)
    return {"n_tests": len(y), "n_flaky": int(y.sum()), "n_projects": len(np.unique(groups)),
            "pr_auc": m["pr_auc"], "pr_auc_ci": "{:.3f}-{:.3f}".format(*ci["pr_auc"]),
            "pooled_chance": float(y.mean()), "roc_auc": m["roc_auc"],
            "roc_auc_ci": "{:.3f}-{:.3f}".format(*ci["roc_auc"]),
            "pr_auc_per_project": per_project_pr_auc(y, s, groups),
             "per_project_chance": per_project_chance(y, groups),
            "recall_top10": top_share_recall(y, s, groups)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/tests.csv.gz")
    ap.add_argument("--test", default="data/idoft_tests.csv.gz")
    ap.add_argument("--out", default="results/cross_dataset_idoft.csv")
    ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    args = ap.parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("flaky-triage")
    train, test = load(args.train), pd.read_csv(args.test)
    # One project has 336 of the 580 flaky tests, so results are also shown without it.
    biggest = test.groupby("repo")["flaky"].sum().idxmax()
    rows = []
    for name in ("code", "shared"):
        model = MODELS[name]().fit(train, train["flaky"])
        s = model.predict_proba(test[["source"]].assign(repo=test["repo"]))[:, 1]
        for subset, mask in (("all", np.ones(len(test), bool)),
                             (f"without {biggest}", (test["repo"] != biggest).to_numpy())):
            row = {"model": name, "subset": subset,
                   **summarize(test["flaky"].to_numpy()[mask], s[mask], test["repo"].to_numpy()[mask])}
            rows.append(row)
            with mlflow.start_run(run_name=f"cross-idoft-{name}-{'all' if subset == 'all' else 'trimmed'}"):
                mlflow.log_params({"model": name, "train": "FlakeFlagger", "test": "IDoFT NOD",
                                   "subset": subset})
                mlflow.log_metrics({k: v for k, v in row.items() if isinstance(v, (int, float))})
    table = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
