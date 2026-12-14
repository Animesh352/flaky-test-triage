"""Collect the setup code around each test method.

A test method often looks harmless while the flakiness sits in its class: a
@Before that starts a server, a static field shared between tests, a @Rule with
a timeout, or a base class that connects to a database. For each test class
this module gathers that code into one "context" string: class annotations,
field declarations, setup and teardown methods, initializer blocks, and the same
from each superclass found in the repository (up to three levels).

Files are read from a git checkout of the project at the commit the dataset
used. Trees are fetched without file contents, and only the files needed are
checked out, so even large projects download little.
"""
from __future__ import annotations

import argparse
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .idoft import strip_comments

SETUP_ANNOTATION = re.compile(
    r"@(?:\w+\.)*(Before|BeforeEach|BeforeClass|BeforeAll|After|AfterEach|AfterClass|AfterAll)\b")
SETUP_NAME = re.compile(r"\b(setUp|tearDown|setUpClass|tearDownClass)\s*\(")
MAX_DEPTH = 3


@dataclass
class ClassInfo:
    context: str
    superclass: str | None = None
    package: str = ""
    imports: dict[str, str] = field(default_factory=dict)


def _skip_literal(src: str, i: int) -> int:
    quote, j = src[i], i + 1
    while j < len(src) and src[j] != quote:
        j += 2 if src[j] == "\\" else 1
    return j


def parse_class(java: str) -> ClassInfo:
    """Pull the setup-related parts of the first top-level class in a Java file."""
    src = strip_comments(java)
    pkg = re.search(r"^\s*package\s+([\w.]+)\s*;", src, re.MULTILINE)
    imports = {m.group(1).rsplit(".", 1)[-1]: m.group(1)
               for m in re.finditer(r"^\s*import\s+(?:static\s+)?([\w.]+)\s*;", src, re.MULTILINE)}
    head = re.search(r"((?:@[\w.]+(?:\([^)]*\))?\s*)*)(?:public\s+|abstract\s+|final\s+)*class\s+(\w+)"
                     r"(?:\s*<[^{]*?>)?(?:\s+extends\s+([\w.]+))?[^{]*\{", src)
    if head is None:
        return ClassInfo("", package=pkg.group(1) if pkg else "", imports=imports)
    parts = [head.group(1).strip()] if head.group(1).strip() else []
    i, start, n = head.end(), head.end(), len(src)
    while i < n:
        c = src[i]
        if c in "\"'":
            i = _skip_literal(src, i) + 1
            continue
        if c == ";":
            member = src[start:i + 1].strip()
            if member:
                parts.append(member)            # field declaration
            start = i + 1
        elif c == "{":
            header = src[start:i].strip()
            depth, j = 0, i
            while j < n:
                if src[j] in "\"'":
                    j = _skip_literal(src, j)
                elif src[j] == "{":
                    depth += 1
                elif src[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            is_initializer = header in ("", "static")
            if is_initializer or SETUP_ANNOTATION.search(header) or SETUP_NAME.search(header + "("):
                parts.append(src[start:j + 1].strip())
            elif "=" in header and "(" not in header.split("=", 1)[0]:
                # a field whose initializer has a body, e.g. new TestRule() {...}
                k = src.find(";", j)
                parts.append(src[start:k + 1].strip())
                j = k
            i = start = j + 1
            continue
        elif c == "}":
            break                               # end of the class body
        i += 1
    superclass = head.group(3)
    return ClassInfo("\n".join(parts) + "\n", superclass, pkg.group(1) if pkg else "", imports)


class Repo:
    """A partial clone at one commit. Files are checked out on demand."""

    def __init__(self, path: Path, url: str, sha: str):
        self.path, self.sha = path, sha
        git = ["git", "-C", str(path)]
        if not (path / ".git").exists():
            path.mkdir(parents=True, exist_ok=True)
            subprocess.run(git + ["init", "-q"], check=True)
            subprocess.run(git + ["remote", "add", "origin", url], check=True)
        subprocess.run(git + ["sparse-checkout", "set", "--no-cone", "/.nothing"], check=True)
        subprocess.run(git + ["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", sha],
                       check=True, timeout=1800)
        subprocess.run(git + ["checkout", "-q", sha], check=True)
        files = subprocess.run(git + ["ls-tree", "-r", "--name-only", sha], check=True,
                               capture_output=True, text=True).stdout.splitlines()
        self.by_suffix: dict[str, list[str]] = {}
        for f in files:
            if f.endswith(".java") and "/java/" in f:
                self.by_suffix.setdefault(f.split("/java/", 1)[1], []).append(f)
        self._git = git

    def find(self, qualified: str) -> str | None:
        paths = self.by_suffix.get(qualified.replace(".", "/") + ".java", [])
        tests = [p for p in paths if "/test/" in p]
        return (tests or paths or [None])[0]

    def read(self, paths: list[str]) -> dict[str, str]:
        paths = [p for p in paths if p]
        if paths:
            subprocess.run(self._git + ["sparse-checkout", "add", *("/" + p for p in paths)],
                           check=True, timeout=1800)
        return {p: (self.path / p).read_text(errors="replace") for p in paths if (self.path / p).exists()}


class LocalRepo:
    """A source tree already on disk, such as the checkout a coding agent is working in."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.by_suffix: dict[str, list[str]] = {}
        for f in self.root.rglob("*.java"):
            rel = f.relative_to(self.root).as_posix()
            if "/java/" in "/" + rel:
                self.by_suffix.setdefault(("/" + rel).split("/java/", 1)[1], []).append(rel)

    find = Repo.find

    def read(self, paths: list[str]) -> dict[str, str]:
        return {p: (self.root / p).read_text(errors="replace") for p in paths if p}


def _repo_root(test_file: Path, package: str) -> Path:
    """The enclosing git checkout, or failing that the source folder the package starts in."""
    for parent in test_file.parents:
        if (parent / ".git").exists():
            return parent
    up = len(package.split(".")) if package else 0
    return test_file.parents[up]


def local_context(test_file: str | Path, repo_root: str | Path | None = None) -> str:
    """Setup context for the class in test_file, following base classes found under the repo root."""
    test_file = Path(test_file).resolve()
    if test_file.suffix != ".java" or not test_file.is_file():
        raise ValueError(f"not a Java file: {test_file}")
    info = parse_class(test_file.read_text(errors="replace"))
    root = Path(repo_root).resolve() if repo_root else _repo_root(test_file, info.package)
    repo = LocalRepo(root)
    qualified = f"{info.package}.{test_file.stem}" if info.package else test_file.stem
    rel = test_file.relative_to(root).as_posix() if test_file.is_relative_to(root) else None
    if rel is None:
        return info.context
    repo.by_suffix.setdefault(qualified.replace(".", "/") + ".java", []).insert(0, rel)
    return contexts(repo, [qualified]).get(qualified, info.context)


def contexts(repo: Repo, classes: list[str]) -> dict[str, str]:
    """Map each fully qualified test class to its setup context."""
    paths = {c: repo.find(c) for c in classes}
    texts = repo.read(list(paths.values()))
    info = {p: parse_class(t) for p, t in texts.items()}
    chain = {c: [paths[c]] for c in classes if paths[c] in info}
    for _ in range(MAX_DEPTH):
        wanted = {}
        for c, links in chain.items():
            last = info.get(links[-1])
            if last and last.superclass:
                name = last.superclass
                qualified = (last.imports.get(name.split(".")[0], "") if "." not in name else name) \
                    or f"{last.package}.{name}"
                p = repo.find(qualified)
                if p and p not in links:
                    wanted[c] = p
        new = [p for p in set(wanted.values()) if p not in info]
        for p, t in repo.read(new).items():
            info[p] = parse_class(t)
        for c, p in wanted.items():
            if p in info:
                chain[c].append(p)
    return {c: "".join(info[p].context for p in links) for c, links in chain.items()}


def add_context(df: pd.DataFrame, commits: pd.DataFrame, work: Path,
                folder: str | None = None) -> pd.DataFrame:
    df = df.copy()
    df["cls"] = df["test_id"].str.split("#").str[0].str.split("$").str[0]
    found = {}
    for row in commits.itertuples():
        classes = sorted(df.loc[df["repo"] == row.repo, "cls"].unique())
        try:
            repo = Repo(work / (folder or row.repo), row.url, row.sha)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"skip {row.repo}: {e}")
            continue
        for c, text in contexts(repo, classes).items():
            found[(row.repo, c)] = text
        print(row.repo, sum(k[0] == row.repo for k in found), "/", len(classes), flush=True)
    df["context"] = [found.get(k) for k in zip(df["repo"], df["cls"])]
    return df.drop(columns="cls")


def idoft_commits(list_path: Path, df: pd.DataFrame) -> pd.DataFrame:
    """The IDoFT commits each project's tests were taken from, in the order build() read them."""
    from .idoft import load_list
    d = load_list(list_path)
    d = d[d["repo"].isin(set(df["repo"]))]
    return d.drop_duplicates(["url", "sha"])[["repo", "url", "sha"]]


def add_idoft_context(df: pd.DataFrame, list_path: Path, work: Path) -> pd.DataFrame:
    """Same as add_context, reusing the IDoFT checkouts (one folder per commit).

    A project can appear at several commits. Each class takes its context from the
    first commit where the class is found.
    """
    parts = []
    for row in idoft_commits(list_path, df).itertuples():
        one = pd.DataFrame([{"repo": row.repo, "url": row.url, "sha": row.sha}])
        sub = work / row.repo
        parts.append(add_context(df[df["repo"] == row.repo], one, sub, folder=row.sha[:12]))
    out = pd.concat(parts)
    found_first = out["context"].isna().to_numpy().argsort(kind="stable")
    out = out.iloc[found_first].drop_duplicates(["repo", "test_id"])
    return df.merge(out[["repo", "test_id", "context"]], on=["repo", "test_id"], how="left")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tests.csv.gz")
    ap.add_argument("--commits", default="scripts/flakeflagger_commits.csv")
    ap.add_argument("--work", default="data/raw/ff-projects")
    ap.add_argument("--idoft-list", help="pr-data.csv; when given, --data is the IDoFT test set")
    args = ap.parse_args()
    if args.idoft_list:
        df = pd.read_csv(args.data).drop(columns="context", errors="ignore")
        df = add_idoft_context(df, Path(args.idoft_list), Path(args.work))
    else:
        df = add_context(pd.read_csv(args.data), pd.read_csv(args.commits), Path(args.work))
    df.to_csv(args.data, index=False)
    print(f"context found for {df['context'].notna().sum()} of {len(df)} tests")


if __name__ == "__main__":
    main()
