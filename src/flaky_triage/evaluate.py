"""Out-of-fold evaluation with confidence intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold


def out_of_fold(make_model, df: pd.DataFrame, scheme: str, seed: int = 0) -> np.ndarray:
    y = df["flaky"].to_numpy()
    if scheme == "stratified":
        splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(df, y)
    elif scheme == "leave_project_out":
        groups = df["repo"].to_numpy()
        splits = GroupKFold(n_splits=len(np.unique(groups))).split(df, y, groups)
    else:
        raise ValueError(scheme)
    scores = np.zeros(len(df))
    for train_idx, test_idx in splits:
        model = make_model()
        model.fit(df.iloc[train_idx], y[train_idx])
        scores[test_idx] = model.predict_proba(df.iloc[test_idx])[:, 1]
    return scores


def point_metrics(y: np.ndarray, s: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = s >= threshold
    return {
        "pr_auc": average_precision_score(y, s),
        "roc_auc": roc_auc_score(y, s),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
    }


def per_project_pr_auc(y, s, groups) -> float:
    """Mean PR-AUC over projects with at least one flaky test.

    Pooled PR-AUC also rewards scores that line up across projects. This one
    only asks whether the model ranks a project's own tests well, which is what
    matters when one team triages one codebase.
    """
    y, s, groups = np.asarray(y), np.asarray(s), np.asarray(groups)
    vals = [average_precision_score(y[groups == g], s[groups == g])
            for g in np.unique(groups) if y[groups == g].any()]
    return float(np.mean(vals))


def per_project_chance(y, groups, n: int = 200, seed: int = 0) -> float:
    """What per_project_pr_auc gives for random scores.

    For a project with only a few tests, a random ranking scores well above
    the flaky share, so the share alone understates chance.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    return float(np.mean([per_project_pr_auc(y, rng.random(len(y)), groups) for _ in range(n)]))


def bootstrap_ci(y, s, groups=None, n: int = 1000, seed: int = 0, threshold: float = 0.5):
    """95% intervals. With groups, resample whole projects (cluster bootstrap)."""
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    if groups is not None:
        groups = np.asarray(groups)
        uniq = np.unique(groups)
        index = {g: np.flatnonzero(groups == g) for g in uniq}
    draws = []
    for _ in range(n):
        if groups is None:
            idx = rng.integers(0, len(y), len(y))
        else:
            idx = np.concatenate([index[g] for g in rng.choice(uniq, len(uniq))])
        if y[idx].sum() == 0 or y[idx].sum() == len(idx):
            continue
        draws.append(point_metrics(y[idx], s[idx], threshold))
    frame = pd.DataFrame(draws)
    return {k: (float(frame[k].quantile(0.025)), float(frame[k].quantile(0.975))) for k in frame}
