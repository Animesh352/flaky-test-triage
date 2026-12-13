"""Train and evaluate the flakiness models, tracked in MLflow.

Every model is scored two ways. Stratified 5-fold CV mixes projects, which is
how the FlakeFlagger paper evaluated. Leave-one-project-out trains on 22
projects and tests on the one left out, which is closer to using the model on
a codebase it has never seen.
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient

from .evaluate import bootstrap_ci, out_of_fold, point_metrics
from .features import MODELS

REGISTERED_NAME = "flaky-triage-code"
SCHEMES = ("stratified", "leave_project_out")
# Our own transformer and tokenizer, which MLflow asks us to allow when loading.
TRUSTED_TYPES = ["flaky_triage.features.CodeStats", "flaky_triage.features.tokenize"]


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # The code model needs the test body, so every model is scored on the same tests.
    return df[df["source"].notna()].reset_index(drop=True)


def run(data: str, out_dir: str, tracking_uri: str, C: float) -> pd.DataFrame:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("flaky-triage")
    df = load(data)
    y = df["flaky"].to_numpy()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    oof = df[["test_id", "repo", "flaky", "fail_rate"]].copy()
    rows = []
    for name, factory in MODELS.items():
        for scheme in SCHEMES:
            with mlflow.start_run(run_name=f"{name}-{scheme}"):
                mlflow.log_params({"model": name, "scheme": scheme, "C": C,
                                   "n_tests": len(df), "n_flaky": int(y.sum())})
                s = out_of_fold(partial(factory, C=C), df, scheme)
                groups = df["repo"] if scheme == "leave_project_out" else None
                m = point_metrics(y, s)
                ci = bootstrap_ci(y, s, groups=groups)
                mlflow.log_metrics(m)
                mlflow.log_metrics({f"{k}_ci_low": v[0] for k, v in ci.items()})
                mlflow.log_metrics({f"{k}_ci_high": v[1] for k, v in ci.items()})
                oof[f"{name}_{scheme}"] = s
                rows.append({"model": name, "scheme": scheme, **m,
                             **{f"{k}_ci": f"{v[0]:.3f}-{v[1]:.3f}" for k, v in ci.items()}})
                print(name, scheme, {k: round(v, 3) for k, v in m.items()})
    oof.to_csv(out / "oof_scores.csv.gz", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out / "cv_metrics.csv", index=False)
    return table


def register(data: str, tracking_uri: str, C: float) -> str:
    """Fit the code model on all tests and register it as the served model."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("flaky-triage")
    df = load(data)
    model = MODELS["code"](C=C)
    with mlflow.start_run(run_name="code-final"):
        mlflow.log_params({"model": "code", "C": C, "n_tests": len(df)})
        model.fit(df, df["flaky"])
        example = df[["source"]].head(2)
        info = mlflow.sklearn.log_model(model, name="model", input_example=example,
                                        registered_model_name=REGISTERED_NAME,
                                        skops_trusted_types=TRUSTED_TYPES)
    client = MlflowClient()
    version = max(int(v.version) for v in client.search_model_versions(f"name='{REGISTERED_NAME}'"))
    client.set_registered_model_alias(REGISTERED_NAME, "champion", str(version))
    return info.model_uri


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tests.csv.gz")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--skip-cv", action="store_true")
    args = ap.parse_args()
    if not args.skip_cv:
        table = run(args.data, args.out, args.tracking_uri, args.C)
        print(table.to_string(index=False))
    uri = register(args.data, args.tracking_uri, args.C)
    print(json.dumps({"registered": REGISTERED_NAME, "alias": "champion", "uri": uri}))


if __name__ == "__main__":
    main()
