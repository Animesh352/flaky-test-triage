"""Does the test class's setup code help? Compare the code model with and without it.

Both models are scored on the same tests: those whose class setup code was found
(see context.py). Tests without it are left out rather than given an empty
context, because a missing context is itself linked to flakiness in this data
and would leak the label.
"""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from .evaluate import bootstrap_ci, out_of_fold, per_project_chance, per_project_pr_auc, point_metrics
from .features import code_model, setup_model
from .train import load

VARIANTS = {"code": code_model, "code+setup": setup_model}
SCHEMES = ("stratified", "leave_project_out")


def _interval(values) -> tuple[float, float]:
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def paired_gain(y, a, b, groups, n: int = 1000, seed: int = 0) -> dict[str, tuple[float, float]]:
    """95% project-cluster bootstrap intervals for b minus a, pooled and per project."""
    rng = np.random.default_rng(seed)
    y, a, b, groups = map(np.asarray, (y, a, b, groups))
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    pooled, per = [], []
    for _ in range(n):
        picks = rng.choice(uniq, len(uniq))
        idx = np.concatenate([index[g] for g in picks])
        if y[idx].sum() == 0:
            continue
        pooled.append(point_metrics(y[idx], b[idx])["pr_auc"] - point_metrics(y[idx], a[idx])["pr_auc"])
        g = np.concatenate([np.full(len(index[p]), i) for i, p in enumerate(picks)])
        per.append(per_project_pr_auc(y[idx], b[idx], g) - per_project_pr_auc(y[idx], a[idx], g))
    return {"pooled": _interval(pooled), "per_project": _interval(per)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tests.csv.gz")
    ap.add_argument("--out", default="results/setup_code.csv")
    ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    args = ap.parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("flaky-triage")
    df = load(args.data)
    df = df[df["context"].notna()].reset_index(drop=True)
    y, groups = df["flaky"].to_numpy(), df["repo"].to_numpy()
    rows = []
    for scheme in SCHEMES:
        scores = {name: out_of_fold(partial(f), df, scheme) for name, f in VARIANTS.items()}
        gain = paired_gain(y, scores["code"], scores["code+setup"], groups)
        for name, s in scores.items():
            ci = bootstrap_ci(y, s, groups=groups)
            row = {"model": name, "scheme": scheme, "n_tests": len(df), "n_flaky": int(y.sum()),
                   "pr_auc": point_metrics(y, s)["pr_auc"],
                   "pr_auc_ci": "{:.3f}-{:.3f}".format(*ci["pr_auc"]),
                   "pr_auc_per_project": per_project_pr_auc(y, s, groups),
                   "per_project_chance": per_project_chance(y, groups)}
            if name == "code+setup":
                row["gain_ci"] = "{:+.3f} to {:+.3f}".format(*gain["pooled"])
                row["gain_per_project_ci"] = "{:+.3f} to {:+.3f}".format(*gain["per_project"])
            rows.append(row)
            with mlflow.start_run(run_name=f"setup-{name}-{scheme}"):
                mlflow.log_params({"model": name, "scheme": scheme, "subset": "context_found",
                                   "n_tests": len(df)})
                mlflow.log_metrics({k: v for k, v in row.items() if isinstance(v, float)})
            print(row, flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
