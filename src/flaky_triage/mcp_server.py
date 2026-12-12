"""MCP server that lets a coding agent ask whether a failing test is flaky.

Run over stdio:  python -m flaky_triage.mcp_server
"""
from __future__ import annotations

import os

from mcp.server.mcpserver import MCPServer

from .predictor import DEFAULT_THRESHOLD, Triage, load_model

INSTRUCTIONS = (
    "Call classify_failure when a test fails, before you try to fix it. "
    "If the recommendation is rerun, rerun the test first and only fix it if it fails again."
)


def build_server(triage: Triage | None = None) -> MCPServer:
    server = MCPServer(name="flaky-triage", instructions=INSTRUCTIONS)
    state: dict[str, Triage] = {}

    def get() -> Triage:
        if "t" not in state:
            threshold = float(os.environ.get("FLAKY_TRIAGE_THRESHOLD", DEFAULT_THRESHOLD))
            state["t"] = triage or Triage(load_model(), threshold)
        return state["t"]

    @server.tool()
    def classify_failure(test_source: str, recent_results: list[str] | None = None) -> dict:
        """Estimate whether a failing Java test is flaky.

        test_source: the body of the failing test method.
        recent_results: optional outcomes of this test on the same commit, such as ["fail", "pass"].
        Returns flaky_probability, a recommendation ("rerun" or "investigate"), a reason,
        and the flakiness-related patterns found in the code.
        """
        return get().classify(test_source, recent_results).to_dict()

    @server.tool()
    def model_info() -> dict:
        """Which model and threshold the server is using."""
        t = get()
        return {"model_uri": os.environ.get("FLAKY_TRIAGE_MODEL_URI", "models:/flaky-triage-code@champion"),
                "threshold": t.threshold}

    return server


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
