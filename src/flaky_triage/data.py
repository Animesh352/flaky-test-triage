"""Build one table of tests from the FlakeFlagger dataset.

Each row is one test method with its label (flaky or not), how often it failed
in 10,000 reruns, the FlakeFlagger static and dynamic features, and the test
source code when the dataset includes it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

FEATURE_COLUMNS = [
    "assertion-roulette", "conditional-test-logic", "eager-test", "fire-and-forget",
    "indirect-testing", "mystery-guest", "resource-optimism", "test-run-war",
    "testLength", "numAsserts", "numCoveredLines", "ExecutionTime",
    "projectSourceLinesCovered", "projectSourceClassesCovered",
    "hIndexModificationsPerCoveredLine_window5", "hIndexModificationsPerCoveredLine_window10",
    "hIndexModificationsPerCoveredLine_window25", "hIndexModificationsPerCoveredLine_window50",
    "hIndexModificationsPerCoveredLine_window75", "hIndexModificationsPerCoveredLine_window100",
    "hIndexModificationsPerCoveredLine_window500", "hIndexModificationsPerCoveredLine_window10000",
    "num_third_party_libs",
]


def _load_sources(root: Path) -> pd.DataFrame:
    rows = []
    for project_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for sub in ("flakyMethods", "nonFlakyMethods"):
            folder = project_dir / sub
            if not folder.is_dir():
                continue
            for f in folder.glob("*.java"):
                cls, _, method = f.stem.rpartition("-")
                rows.append({
                    "key": f"{cls}#{method}",
                    "source_project": project_dir.name,
                    "source": f.read_text(errors="replace"),
                })
    return pd.DataFrame(rows).drop_duplicates("key")


def build(raw: Path) -> pd.DataFrame:
    pred = raw / "flakiness-predicter"
    feats = pd.read_csv(pred / "result" / "processed_data.csv")
    feats["key"] = feats["testClassName"] + "#" + feats["testMethodName"]
    feats = feats.drop_duplicates("key")

    runs = pd.read_csv(raw / "test-rerun-scripts" / "test_results.csv")
    runs = runs.rename(columns={"Project": "repo", "Test": "key"})
    runs = runs[["repo", "key", "NumFailingRuns", "NumPassingRuns"]].drop_duplicates("key")

    df = feats.merge(runs, on="key", how="inner")
    sources = _load_sources(pred / "input_data" / "original_tests")
    df = df.merge(sources[["key", "source"]], on="key", how="left")

    total = df["NumFailingRuns"] + df["NumPassingRuns"]
    df["fail_rate"] = (df["NumFailingRuns"] / total.where(total > 0)).fillna(0.0)
    out = df[["key", "repo", "flaky", "fail_rate", "NumFailingRuns", "NumPassingRuns", *FEATURE_COLUMNS, "source"]]
    return out.rename(columns={"key": "test_id"}).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/FlakeFlagger")
    ap.add_argument("--out", default="data/tests.csv.gz")
    args = ap.parse_args()
    df = build(Path(args.raw))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    has_src = df["source"].notna()
    print(f"{len(df)} tests, {int(df.flaky.sum())} flaky, {df.repo.nunique()} projects, "
          f"source code for {int(has_src.sum())}")


if __name__ == "__main__":
    main()
