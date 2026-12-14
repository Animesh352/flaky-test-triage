"""Build a second test set from IDoFT, the International Dataset of Flaky Tests.

IDoFT (Illinois) collects flaky tests found by iDFlakies and later tools across
hundreds of open-source Java projects. It lists each flaky test with the commit
where it was found and a category. This module keeps the NOD tests
(non-order-dependent: they pass and fail on the same code and order), which is
the kind FlakeFlagger labels with its reruns. Order-dependent and
implementation-dependent tests fail for other reasons and are left out.

IDoFT only lists flaky tests, so the other test methods in the same modules
serve as non-flaky examples. Some of them may be flaky without having
been caught, so treat the labels as noisy. Projects FlakeFlagger already
covers are excluded so no codebase is seen in training.

The test folders of those modules are fetched from each project at the listed
commit with a sparse, blobless git fetch, so only those files are downloaded.
"""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import pandas as pd

# FlakeFlagger projects, by the repo name part, including later renames.
FLAKEFLAGGER_REPOS = {
    "alluxio", "activiti", "ambari", "hbase", "httpcore", "incubator-dubbo", "dubbo",
    "achilles", "elastic-job-lite", "shardingsphere-elasticjob", "handlebars.java",
    "assertj-core", "http-request", "ninja", "orbit", "hector", "spring-boot", "okhttp",
    "java-websocket", "logback", "undertow", "wildfly", "wro4j", "zxing",
}

_TEST_ANNOTATION = re.compile(r"@(?:org\.junit\.(?:jupiter\.api\.)?)?Test\b")


def strip_comments(src: str) -> str:
    """Drop // and /* */ comments, leaving string and char literals alone."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1])
            i = j + 1
        elif src.startswith("//", i):
            i = src.find("\n", i)
            i = n if i < 0 else i
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            i = n if j < 0 else j + 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _matching_brace(src: str, open_at: int) -> int:
    depth, i, n = 0, open_at, len(src)
    while i < n:
        c = src[i]
        if c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            i = j
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def find_test_methods(java: str) -> dict[str, str]:
    """Map method name to source for each JUnit test method in a Java file."""
    src = strip_comments(java)
    methods = {}
    for m in _TEST_ANNOTATION.finditer(src):
        sig = re.compile(r"\b(?:void|[\w<>\[\]]+)\s+(\w+)\s*\(").search(src, m.end())
        if sig is None:
            continue
        brace = src.find("{", sig.end())
        semi = src.find(";", sig.end())
        if brace < 0 or (0 <= semi < brace):
            continue
        end = _matching_brace(src, brace)
        if end > 0:
            methods.setdefault(sig.group(1), src[m.start():end + 1].strip() + "\n")
    return methods


def load_list(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d.columns = ["url", "sha", "module", "test", "category", "status", "pr", "notes"]
    d = d.dropna(subset=["url", "sha", "test", "category"])
    d["name"] = d["url"].str.rstrip("/").str.split("/").str[-1].str.lower()
    d["repo"] = d["url"].str.replace("https://github.com/", "", regex=False).str.replace("/", "-")
    d["cls"] = d["test"].str.rpartition(".")[0].str.split("$").str[0]
    d["method"] = d["test"].str.rpartition(".")[2].str.split("[").str[0]
    return d[~d["name"].isin(FLAKEFLAGGER_REPOS)]


def fetch(url: str, sha: str, modules: list[str], dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    git = ["git", "-C", str(dest)]
    if not (dest / ".git").exists():
        subprocess.run(git + ["init", "-q"], check=True)
        subprocess.run(git + ["remote", "add", "origin", url], check=True)
    patterns = [f"/{m.strip('./')}/src/test/".replace("//", "/") for m in modules]
    subprocess.run(git + ["sparse-checkout", "set", "--no-cone", *patterns], check=True)
    subprocess.run(git + ["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", sha],
                   check=True, timeout=600)
    subprocess.run(git + ["checkout", "-q", "FETCH_HEAD"], check=True, timeout=600)


def build(list_path: Path, work: Path, category: str = "NOD") -> pd.DataFrame:
    d = load_list(list_path)
    rows = []
    for (url, sha), g in d.groupby(["url", "sha"]):
        target = g[g["category"].str.split(";").apply(lambda cats: category in cats)]
        if target.empty:
            continue
        modules = sorted(target["module"].fillna(".").unique())
        dest = work / g["repo"].iloc[0] / sha[:12]
        try:
            fetch(url, sha, modules, dest)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"skip {url}@{sha[:7]}: {e}")
            continue
        flaky = set(zip(target["cls"], target["method"]))
        other = set(zip(g["cls"], g["method"])) - flaky   # flaky in another way: leave out
        for f in dest.rglob("*.java"):
            path = f.as_posix()
            if "/src/test/java/" not in path:
                continue
            cls = path.split("/src/test/java/", 1)[1][:-5].replace("/", ".")
            for name, source in find_test_methods(f.read_text(errors="replace")).items():
                if (cls, name) in other:
                    continue
                rows.append({"repo": g["repo"].iloc[0], "test_id": f"{cls}#{name}",
                             "flaky": int((cls, name) in flaky), "source": source})
    out = pd.DataFrame(rows).drop_duplicates("test_id")
    return out[out.groupby("repo")["flaky"].transform("sum") > 0].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default="data/raw/idoft/pr-data.csv")
    ap.add_argument("--work", default="data/raw/idoft-projects")
    ap.add_argument("--out", default="data/idoft_tests.csv.gz")
    args = ap.parse_args()
    df = build(Path(args.list), Path(args.work))
    df.to_csv(args.out, index=False)
    print(f"{len(df)} tests, {df['flaky'].sum()} flaky, {df['repo'].nunique()} projects")


if __name__ == "__main__":
    main()
