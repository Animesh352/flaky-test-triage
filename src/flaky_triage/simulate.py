"""How many wasted fix attempts does flaky triage save?

Setup. CI produces a stream of test failures. A share of them (flaky_share) come
from flaky tests, in proportion to how often each test failed in FlakeFlagger's
10,000 reruns. The rest are real regressions, which can land on any test and
reproduce on every rerun. An agent handles each failure with one policy:

  fix_all      try a fix right away
  rerun_all    rerun up to k times and only fix if every rerun fails
  model        rerun first only when the flaky score is at or above the threshold
  model_top    rerun first when the score is in the top share (top) of the test's own
               project; uses no labels, only how the project's tests score
  oracle       rerun exactly the flaky failures (upper bound)

A fix attempt on a flaky failure is wasted. Real failures are never dropped by
these policies, since a real failure fails its reruns too, so the trade-off is
wasted fix attempts against extra reruns. Counts are expected values per 1,000
failures, computed exactly from each test's failure rate. Scores are
out-of-fold, so no test is scored by a model that saw it. Intervals come from
resampling projects.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

POLICIES = ("fix_all", "rerun_all", "model", "model_top", "oracle")
SCORE_SETS = (
    ("code_stratified", "code, seen projects"),
    ("code_leave_project_out", "code, unseen project"),
    ("shared_leave_project_out", "shared, unseen project"),
    ("suite_leave_project_out", "suite, unseen project"),
)


def expected_costs(df: pd.DataFrame, score_col: str, policy: str, threshold: float,
                   flaky_share: float, k: int = 1, top: float = 0.1) -> dict[str, float]:
    if policy == "model_top":
        df = df.assign(_pct=df.groupby("repo")[score_col].rank(pct=True, method="first"))
    flaky = df[(df["flaky"] == 1) & (df["fail_rate"] > 0)]
    r = flaky["fail_rate"].to_numpy()
    w_flaky = r / r.sum()                          # which flaky test produced the failure
    w_real = np.full(len(df), 1.0 / len(df))       # which test caught the regression

    if policy == "fix_all":
        gate_f, gate_r = np.zeros(len(flaky), bool), np.zeros(len(df), bool)
    elif policy == "rerun_all":
        gate_f, gate_r = np.ones(len(flaky), bool), np.ones(len(df), bool)
    elif policy == "model":
        gate_f = flaky[score_col].to_numpy() >= threshold
        gate_r = df[score_col].to_numpy() >= threshold
    elif policy == "model_top":
        gate_f = flaky["_pct"].to_numpy() > 1 - top
        gate_r = df["_pct"].to_numpy() > 1 - top
    elif policy == "oracle":
        gate_f, gate_r = np.ones(len(flaky), bool), np.zeros(len(df), bool)
    else:
        raise ValueError(policy)

    # Flaky failure: if gated, rerun until it passes (at most k times); a fix is
    # wasted only when all k reruns fail too.
    reruns_f = np.where(gate_f, sum(r ** i for i in range(k)), 0.0)
    wasted_f = np.where(gate_f, r ** k, 1.0)
    # Real failure: gated ones spend k reruns, then get fixed.
    reruns_r = np.where(gate_r, k, 0.0)

    n = 1000.0
    return {
        "wasted_fixes": n * flaky_share * float(w_flaky @ wasted_f),
        "reruns": n * (flaky_share * float(w_flaky @ reruns_f) + (1 - flaky_share) * float(w_real @ reruns_r)),
        "real_fixes": n * (1 - flaky_share),
    }


def table(df: pd.DataFrame, score_col: str, threshold: float, flaky_shares, k: int = 1,
          top: float = 0.1, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    projects = df["repo"].unique()
    by_project = {p: df[df["repo"] == p] for p in projects}
    rows = []
    for share in flaky_shares:
        for policy in POLICIES:
            point = expected_costs(df, score_col, policy, threshold, share, k, top)
            boot = []
            for _ in range(n_boot):
                sample = pd.concat([by_project[p] for p in rng.choice(projects, len(projects))])
                if ((sample["flaky"] == 1) & (sample["fail_rate"] > 0)).sum() == 0:
                    continue
                boot.append(expected_costs(sample, score_col, policy, threshold, share, k, top))
            boot = pd.DataFrame(boot)
            row = {"flaky_share": share, "policy": policy}
            for key in ("wasted_fixes", "reruns"):
                lo, hi = boot[key].quantile([0.025, 0.975])
                row[key] = round(point[key], 1)
                row[f"{key}_ci"] = f"{lo:.1f}-{hi:.1f}"
            rows.append(row)
    return pd.DataFrame(rows)


def threshold_sweep(df: pd.DataFrame, thresholds, flaky_share: float = 0.3, k: int = 1) -> pd.DataFrame:
    rows = []
    for col, label in (("code_stratified", "seen projects"), ("code_leave_project_out", "unseen project")):
        for t in thresholds:
            c = expected_costs(df, col, "model", t, flaky_share, k)
            rows.append({"scores": label, "threshold": t, "wasted_fixes": round(c["wasted_fixes"], 1),
                         "reruns": round(c["reruns"], 1)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="results/oof_scores.csv.gz")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--reruns", type=int, default=1)
    ap.add_argument("--top", type=float, default=0.1, help="share of each project flagged by model_top")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    df = pd.read_csv(args.scores)
    shares = (0.1, 0.3, 0.5)
    out = []
    for col, label in SCORE_SETS:
        if col not in df:
            continue
        t = table(df, col, args.threshold, shares, k=args.reruns, top=args.top)
        t.insert(0, "scores", label)
        out.append(t)
    result = pd.concat(out)
    Path(args.out).mkdir(exist_ok=True)
    result.to_csv(Path(args.out) / f"fix_attempts_k{args.reruns}.csv", index=False)
    print(result.to_string(index=False))
    sweep = threshold_sweep(df, (0.05, 0.1, 0.2, 0.3, 0.5), k=args.reruns)
    sweep.to_csv(Path(args.out) / f"threshold_sweep_k{args.reruns}.csv", index=False)


if __name__ == "__main__":
    main()
