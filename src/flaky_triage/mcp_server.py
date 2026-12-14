"""MCP server that lets a coding agent ask whether a failing test is flaky.

Run over stdio:  python -m flaky_triage.mcp_server
"""
from __future__ import annotations

import os

from mcp.server.mcpserver import MCPServer

from .context import local_context
from .predictor import DEFAULT_THRESHOLD, Triage, load_model, load_setup_model

INSTRUCTIONS = (
    "Call classify_failure when a test fails, before you try to fix it. "
    "Pass test_file, the path to the test's .java file, so the server can read the class's setup code. "
    "If the recommendation is rerun, rerun the test first and only fix it if it fails again."
)


def build_server(triage: Triage | None = None) -> MCPServer:
    server = MCPServer(name="flaky-triage", instructions=INSTRUCTIONS)
    state: dict[str, Triage] = {}

    def get() -> Triage:
        if "t" not in state:
            threshold = float(os.environ.get("FLAKY_TRIAGE_THRESHOLD", DEFAULT_THRESHOLD))
            state["t"] = triage or Triage(load_model(), threshold, load_setup_model())
        return state["t"]

    @server.tool()
    def classify_failure(test_source: str, recent_results: list[str] | None = None,
                         test_file: str | None = None, setup_source: str | None = None) -> dict:
        """Estimate whether a failing Java test is flaky.

        test_source: the body of the failing test method.
        recent_results: optional outcomes of this test on the same commit, such as ["fail", "pass"].
        test_file: optional path to the test's .java file in your checkout. The server reads the
            class's setup methods, fields and base-class setup from it, which improves the score.
        setup_source: optional setup code to use instead, if you have it but not the file.
        Returns flaky_probability, a recommendation ("rerun" or "investigate"), a reason, the
        flakiness-related patterns found, and which model scored it ("code" or "code+setup").
        """
        note = None
        if setup_source is None and test_file:
            try:
                setup_source = local_context(test_file)
            except (OSError, ValueError) as e:
                note = f"Could not read setup code from test_file: {e}"
        out = get().classify(test_source, recent_results, setup_source).to_dict()
        if note:
            out["note"] = note
        return out

    @server.tool()
    def model_info() -> dict:
        """Which models and threshold the server is using."""
        t = get()
        return {"model_uri": os.environ.get("FLAKY_TRIAGE_MODEL_URI", "models:/flaky-triage-code@champion"),
                "setup_model_uri": os.environ.get("FLAKY_TRIAGE_SETUP_MODEL_URI",
                                                  "models:/flaky-triage-setup@champion"),
                "setup_model_loaded": t.setup_model is not None,
                "threshold": t.threshold}

    return server


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
