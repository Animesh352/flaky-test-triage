"""Turn a Java test method into model inputs.

The code model only needs the test source, so it works on tests outside the
FlakeFlagger dataset. The metrics model also uses the runtime and history
features FlakeFlagger collected (coverage, execution time, churn).
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .data import FEATURE_COLUMNS

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")

# Patterns the flaky-test literature links to nondeterminism.
CODE_SIGNALS = {
    "sleep": r"\bsleep\s*\(|Thread\.sleep|TimeUnit\.\w+\.sleep",
    "wait_poll": r"\bawait\w*\s*\(|\bwaitFor\w*\s*\(|\.wait\s*\(|CountDownLatch|Awaitility",
    "threads": r"\bThread\b|Executor|Runnable|Callable|Future\b|CompletableFuture|synchronized",
    "network": r"Socket|\bhttp|Http|URL\b|localhost|\bport\b|Port\b|Server\b",
    "time": r"currentTimeMillis|nanoTime|new Date\s*\(|Calendar\.|Clock|Instant\.now|LocalDateTime\.now",
    "random": r"\bRandom\b|Math\.random|UUID\.randomUUID",
    "filesystem": r"\bFile\b|Files\.|Path\b|tmp|Temp",
    "timeout": r"[Tt]imeout",
    "static_state": r"\bstatic\b|System\.setProperty|getInstance\(",
}


def tokenize(source: str) -> list[str]:
    tokens = []
    for ident in _IDENT.findall(source or ""):
        tokens.append(ident.lower())
        parts = _CAMEL.findall(ident)
        if len(parts) > 1:
            tokens.extend(p.lower() for p in parts)
    return tokens


def code_stats(sources: pd.Series) -> pd.DataFrame:
    s = sources.fillna("")
    out = pd.DataFrame(index=s.index)
    out["lines"] = s.str.count("\n") + 1
    out["asserts"] = s.str.count(r"\bassert\w*\s*\(")
    for name, pattern in CODE_SIGNALS.items():
        out[name] = s.str.count(pattern)
    return np.log1p(out)


class CodeStats(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return code_stats(pd.Series(X).reset_index(drop=True)).to_numpy(dtype=float)


def _log1p(x):
    return np.log1p(np.clip(np.asarray(x, dtype=float), 0, None))


def code_model(C: float = 1.0) -> Pipeline:
    """Logistic regression on test-code tokens plus a few code signals."""
    text = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                           min_df=3, max_features=20000, sublinear_tf=True)
    feats = ColumnTransformer([
        ("tokens", text, "source"),
        ("signals", make_pipeline(CodeStats(), StandardScaler()), "source"),
    ])
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    return Pipeline([("features", feats), ("clf", clf)])


class FillMissing(BaseEstimator, TransformerMixin):
    """Turn a missing text column into empty strings."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return pd.Series(np.asarray(X).ravel()).fillna("").astype(str)


def setup_model(C: float = 1.0) -> Pipeline:
    """The code model plus the test class's setup and fixture code (the "context" column).

    Context is the class's setUp/@Before methods, fields and initializers, and the
    same from its base classes. A missing context is treated as empty.
    """
    def text():
        return TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                               min_df=3, max_features=20000, sublinear_tf=True)
    feats = ColumnTransformer([
        ("tokens", text(), "source"),
        ("signals", make_pipeline(CodeStats(), StandardScaler()), "source"),
        ("setup_tokens", make_pipeline(FillMissing(), text()), "context"),
        ("setup_signals", make_pipeline(FillMissing(), CodeStats(), StandardScaler()), "context"),
    ])
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
    return Pipeline([("features", feats), ("clf", clf)])


def metrics_model(C: float = 1.0) -> Pipeline:
    """Gradient boosted trees on FlakeFlagger's static and dynamic test metrics.

    C is unused and kept so every model factory has the same signature.
    """
    feats = ColumnTransformer([("metrics", "passthrough", FEATURE_COLUMNS)])
    clf = HistGradientBoostingClassifier(class_weight="balanced", max_iter=300,
                                         learning_rate=0.05, random_state=0)
    return Pipeline([("features", feats), ("clf", clf)])


def combined_model(C: float = 1.0) -> Pipeline:
    """Code tokens, code signals and FlakeFlagger metrics in one model."""
    text = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                           min_df=3, max_features=20000, sublinear_tf=True)
    num = make_pipeline(FunctionTransformer(_log1p), StandardScaler())
    feats = ColumnTransformer([
        ("tokens", text, "source"),
        ("signals", make_pipeline(CodeStats(), StandardScaler()), "source"),
        ("metrics", num, FEATURE_COLUMNS),
    ])
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    return Pipeline([("features", feats), ("clf", clf)])


class SharedTokens(BaseEstimator, TransformerMixin):
    """TF-IDF over tokens that appear in at least min_projects training projects.

    Names that only one codebase uses (its classes, its helpers) help on that
    codebase and mislead on a new one, so they are left out. Fitting needs the
    repo column; transforming only needs the source.
    """

    def __init__(self, min_projects: int = 5):
        self.min_projects = min_projects

    def fit(self, X, y=None):
        seen = Counter()
        for _, sources in X.groupby("repo")["source"]:
            seen.update({tok for src in sources for tok in tokenize(src)})
        vocab = sorted(tok for tok, n in seen.items() if n >= self.min_projects)
        self.vectorizer_ = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                           vocabulary=vocab, sublinear_tf=True).fit(X["source"])
        return self

    def transform(self, X):
        return self.vectorizer_.transform(X["source"])


class ProjectRank(BaseEstimator, TransformerMixin):
    """Code stats and metrics, raw and as percentiles within each test's project.

    A test that is long for its project is suspicious even if the project's
    tests are all long, so the percentile carries over between codebases better
    than the raw value. Needs the repo column and the project's other tests.
    """

    def __init__(self, metrics: bool = True):
        self.metrics = metrics

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = code_stats(X["source"]).reset_index(drop=True)
        if self.metrics:
            frame = pd.concat([frame, X[FEATURE_COLUMNS].reset_index(drop=True)], axis=1)
        ranks = frame.groupby(X["repo"].to_numpy()).rank(pct=True)
        return np.hstack([frame.to_numpy(dtype=float), ranks.to_numpy(dtype=float)])


def _trees() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(class_weight="balanced", max_iter=300, learning_rate=0.05,
                                          max_depth=4, l2_regularization=1.0, random_state=0)


def _shared_logreg(C: float) -> Pipeline:
    feats = FeatureUnion([
        ("tokens", SharedTokens()),
        ("signals", ColumnTransformer([("s", make_pipeline(CodeStats(), StandardScaler()), "source")])),
    ])
    return Pipeline([("features", feats),
                     ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=2000))])


def shared_model(C: float = 1.0) -> VotingClassifier:
    """Code only, built to carry over to new codebases: shared tokens plus trees on code stats.

    Needs nothing but the test source at prediction time, so the MCP server can use it.
    """
    trees = Pipeline([("features", ColumnTransformer([("s", CodeStats(), "source")])), ("clf", _trees())])
    return VotingClassifier([("logreg", _shared_logreg(C)), ("trees", trees)], voting="soft")


def suite_model(C: float = 1.0) -> VotingClassifier:
    """For scoring a whole test suite at once: adds FlakeFlagger metrics and in-project ranks."""
    trees = Pipeline([("features", ProjectRank()), ("clf", _trees())])
    return VotingClassifier([("logreg", _shared_logreg(C)), ("trees", trees)], voting="soft")


MODELS = {"code": code_model, "metrics": metrics_model, "combined": combined_model,
          "shared": shared_model, "suite": suite_model}
