"""Score a failing test and recommend what to do with the failure."""
from __future__ import annotations

import os
import re
import sys
from dataclasses import asdict, dataclass, field

import pandas as pd

from .features import CODE_SIGNALS

DEFAULT_MODEL_URI = "models:/flaky-triage-code@champion"
DEFAULT_SETUP_MODEL_URI = "models:/flaky-triage-setup@champion"
DEFAULT_THRESHOLD = 0.5


@dataclass
class Verdict:
    flaky_probability: float
    recommendation: str  # "rerun" or "investigate"
    reason: str
    signals: list[str] = field(default_factory=list)
    model: str = "code"  # "code+setup" when the test class's setup code was used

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


def load_setup_model(uri: str | None = None):
    """The setup-code model, or None if it was never registered."""
    from mlflow.exceptions import MlflowException

    uri = uri or os.environ.get("FLAKY_TRIAGE_SETUP_MODEL_URI", DEFAULT_SETUP_MODEL_URI)
    try:
        return load_model(uri)
    except (MlflowException, OSError) as e:  # not registered: serve the body-only model
        print(f"setup-code model not loaded ({type(e).__name__}); using the body-only model",
              file=sys.stderr)
        return None


def found_signals(source: str) -> list[str]:
    return [name for name, pattern in CODE_SIGNALS.items() if re.search(pattern, source or "")]


class Triage:
    def __init__(self, model, threshold: float = DEFAULT_THRESHOLD, setup_model=None):
        self.model = model
        self.setup_model = setup_model
        self.threshold = threshold

    def score(self, sources: list[str], setups: list[str] | None = None) -> list[float]:
        if setups is not None and self.setup_model is not None:
            frame = pd.DataFrame({"source": sources, "context": setups})
            return self.setup_model.predict_proba(frame)[:, 1].tolist()
        return self.model.predict_proba(pd.DataFrame({"source": sources}))[:, 1].tolist()

    def classify(self, test_source: str, recent_results: list[str] | None = None,
                 setup_source: str | None = None) -> Verdict:
        """recent_results: outcomes of this test on the same commit, e.g. ["fail", "pass"].

        setup_source: the test class's setup code (setUp/@Before methods, fields, base-class
        setup). Used when given and the setup-code model is loaded.
        """
        use_setup = bool(setup_source and setup_source.strip()) and self.setup_model is not None
        name = "code+setup" if use_setup else "code"
        signals = found_signals(test_source)
        if use_setup:
            signals += [f"setup:{s}" for s in found_signals(setup_source)]
        outcomes = {r.strip().lower() for r in (recent_results or [])}
        if {"pass", "fail"} <= outcomes:
            return Verdict(1.0, "rerun",
                           "The test both passed and failed on the same code, so it is flaky.",
                           signals, name)
        p = self.score([test_source], [setup_source] if use_setup else None)[0]
        if p >= self.threshold:
            return Verdict(p, "rerun",
                           f"Flaky score {p:.2f} is at or above {self.threshold:.2f}. "
                           "Rerun before trying a fix.", signals, name)
        return Verdict(p, "investigate",
                       f"Flaky score {p:.2f} is below {self.threshold:.2f}. "
                       "Treat the failure as real.", signals, name)
