"""Score a failing test and recommend what to do with the failure."""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field

import pandas as pd

from .features import CODE_SIGNALS

DEFAULT_MODEL_URI = "models:/flaky-triage-code@champion"
DEFAULT_THRESHOLD = 0.5


@dataclass
class Verdict:
    flaky_probability: float
    recommendation: str  # "rerun" or "investigate"
    reason: str
    signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def load_model(uri: str | None = None):
    """Load from MLflow (registry alias or a saved model folder)."""
    import mlflow
    import mlflow.sklearn

    uri = uri or os.environ.get("FLAKY_TRIAGE_MODEL_URI", DEFAULT_MODEL_URI)
    tracking = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking)
    return mlflow.sklearn.load_model(uri)


def found_signals(source: str) -> list[str]:
    return [name for name, pattern in CODE_SIGNALS.items() if re.search(pattern, source or "")]


class Triage:
    def __init__(self, model, threshold: float = DEFAULT_THRESHOLD):
        self.model = model
        self.threshold = threshold

    def score(self, sources: list[str]) -> list[float]:
        frame = pd.DataFrame({"source": sources})
        return self.model.predict_proba(frame)[:, 1].tolist()

    def classify(self, test_source: str, recent_results: list[str] | None = None) -> Verdict:
        """recent_results: outcomes of this test on the same commit, e.g. ["fail", "pass"]."""
        signals = found_signals(test_source)
        outcomes = {r.strip().lower() for r in (recent_results or [])}
        if {"pass", "fail"} <= outcomes:
            return Verdict(1.0, "rerun",
                           "The test both passed and failed on the same code, so it is flaky.", signals)
        p = self.score([test_source])[0]
        if p >= self.threshold:
            return Verdict(p, "rerun",
                           f"Flaky score {p:.2f} is at or above {self.threshold:.2f}. "
                           "Rerun before trying a fix.", signals)
        return Verdict(p, "investigate",
                       f"Flaky score {p:.2f} is below {self.threshold:.2f}. "
                       "Treat the failure as real.", signals)
