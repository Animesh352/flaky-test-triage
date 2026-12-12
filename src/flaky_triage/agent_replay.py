"""Replay CI failures through the MCP server, the way an agent would use it.

The model is trained without one project, saved, and served by the real MCP
server over stdio. Failures from the held-out project are sampled (a share
from flaky tests by failure rate, the rest real regressions), and for each one
the client calls classify_failure, follows the recommendation, and draws the
rerun outcome from the test's failure rate. This checks the whole path end to
end; the expected-value numbers in simulate.py are the main result.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mcp import Client, StdioServerParameters

from .features import code_model
from .train import TRUSTED_TYPES, load


def sample_failures(df: pd.DataFrame, n: int, flaky_share: float, rng) -> pd.DataFrame:
    flaky = df[(df["flaky"] == 1) & (df["fail_rate"] > 0)]
    n_flaky = rng.binomial(n, flaky_share)
    f = flaky.sample(n_flaky, replace=True, weights=flaky["fail_rate"], random_state=rng.integers(1 << 31))
    r = df.sample(n - n_flaky, replace=True, random_state=rng.integers(1 << 31))
    f = f.assign(cause="flaky")
    r = r.assign(cause="real")
    return pd.concat([f, r]).sample(frac=1, random_state=rng.integers(1 << 31)).reset_index(drop=True)


async def replay(events: pd.DataFrame, model_dir: str, rng) -> pd.DataFrame:
    env = {**os.environ, "FLAKY_TRIAGE_MODEL_URI": model_dir}
    params = StdioServerParameters(command=sys.executable, args=["-m", "flaky_triage.mcp_server"], env=env)
    rows = []
    async with Client(params) as client:
        for ev in events.itertuples():
            t0 = time.perf_counter()
            res = await client.call_tool("classify_failure", {"test_source": ev.source})
            latency = (time.perf_counter() - t0) * 1000
            verdict = json.loads(res.content[0].text)
            # Each policy sees the same rerun draw for this failure.
            rerun_fails = True if ev.cause == "real" else bool(rng.random() < ev.fail_rate)
            rows.append({"cause": ev.cause, "recommendation": verdict["recommendation"],
                         "rerun_fails": rerun_fails, "latency_ms": latency})
    return pd.DataFrame(rows)


def summarize(log: pd.DataFrame) -> pd.DataFrame:
    flaky = log["cause"] == "flaky"
    gated = log["recommendation"] == "rerun"
    out = {
        "fix_all": (flaky.sum(), 0),
        "rerun_all": ((flaky & log["rerun_fails"]).sum(), len(log)),
        "model": ((flaky & (~gated | log["rerun_fails"])).sum(), gated.sum()),
        "oracle": ((flaky & log["rerun_fails"]).sum(), flaky.sum()),
    }
    return pd.DataFrame([{"policy": k, "wasted_fixes": int(v[0]), "reruns": int(v[1])} for k, v in out.items()])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tests.csv.gz")
    ap.add_argument("--holdout", default="spring-projects-spring-boot")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--flaky-share", type=float, default=0.3)
    ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    df = load(args.data)
    train, test = df[df["repo"] != args.holdout], df[df["repo"] == args.holdout]
    model = code_model().fit(train, train["flaky"])
    events = sample_failures(test, args.n, args.flaky_share, rng)

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("flaky-triage")
    with tempfile.TemporaryDirectory() as tmp, mlflow.start_run(run_name=f"agent-replay-{args.holdout}"):
        model_dir = str(Path(tmp) / "model")
        mlflow.sklearn.save_model(model, model_dir, skops_trusted_types=TRUSTED_TYPES)
        log = asyncio.run(replay(events, model_dir, rng))
        summary = summarize(log)
        mlflow.log_params({"holdout": args.holdout, "n_failures": args.n, "flaky_share": args.flaky_share})
        for row in summary.itertuples():
            mlflow.log_metrics({f"{row.policy}_wasted_fixes": row.wasted_fixes, f"{row.policy}_reruns": row.reruns})
        mlflow.log_metrics({"latency_ms_p50": float(log["latency_ms"].median()),
                            "latency_ms_p95": float(log["latency_ms"].quantile(0.95))})
    summary.to_csv(Path(args.out) / f"agent_replay_{args.holdout}.csv", index=False)
    print(summary.to_string(index=False))
    print(f"tool latency p50 {log['latency_ms'].median():.1f} ms, p95 {log['latency_ms'].quantile(0.95):.1f} ms")


if __name__ == "__main__":
    main()
