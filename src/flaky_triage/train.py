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

from .evaluate import bootstrap_ci, out_of_fold, per_project_pr_auc, point_metrics
from .features import MODELS, setup_model

REGISTERED_NAME = "flaky-triage-code"
# Served models and the registry name each one goes under. "code" is best on
# projects the training data covers; "shared" holds up better on new ones.
SERVED = {"code": REGISTERED_NAME, "shared": "flaky-triage-shared"}
# Used by the MCP server when it can read the test class's setup code.
SETUP_REGISTERED_NAME = "flaky-triage-setup"
SCHEMES = ("stratified", "leave_project_out")
# Types MLflow asks us to allow when loading: our own transformers and tokenizer,
# and the tree internals of the gradient boosted model in "shared".
TRUSTED_TYPES = ["flaky_triage.features.CodeStats", "flaky_triage.features.SharedTokens",
                 "flaky_triage.features.FillMissing",
                 "flaky_triage.features.tokenize",
                 "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
                 "sklearn.utils._bunch.Bunch"]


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
                m["pr_auc_per_project"] = per_project_pr_auc(y, s, df["repo"])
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


def register(data: str, tracking_uri: str, C: float) -> dict[str, str]:
    """Fit each served model on all tests and register it with the champion alias."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("flaky-triage")
    df = load(data)
    client = MlflowClient()
    uris = {}
    jobs = [(name, registered, MODELS[name], df, ["source"]) for name, registered in SERVED.items()]
    if "context" in df:
        # Trained only on tests whose setup code was found; see setup_eval.py.
        found = df[df["context"].notna()]
        jobs.append(("code+setup", SETUP_REGISTERED_NAME, setup_model, found, ["source", "context"]))
    for name, registered, factory, subset, columns in jobs:
        model = factory(C=C)
        with mlflow.start_run(run_name=f"{name.replace('+', '-')}-final"):
            mlflow.log_params({"model": name, "C": C, "n_tests": len(subset)})
            model.fit(subset, subset["flaky"])
            example = subset[columns].head(2)
            info = mlflow.sklearn.log_model(model, name="model", input_example=example,
                                            registered_model_name=registered,
                                            skops_trusted_types=TRUSTED_TYPES)
        version = max(int(v.version) for v in client.search_model_versions(f"name='{registered}'"))
        client.set_registered_model_alias(registered, "champion", str(version))
        uris[registered] = info.model_uri
    return uris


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
    print(json.dumps(register(args.data, args.tracking_uri, args.C)))


if __name__ == "__main__":
    main()
