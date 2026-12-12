import asyncio
import json

from mcp import Client

from flaky_triage.mcp_server import build_server
from flaky_triage.predictor import Triage


class FixedModel:
    """Stands in for the trained model: scores tests that sleep as flaky."""

    def predict_proba(self, frame):
        import numpy as np

        p = np.array([0.9 if "sleep" in s else 0.1 for s in frame["source"]])
        return np.column_stack([1 - p, p])


def call(tool, args):
    async def run():
        async with Client(build_server(Triage(FixedModel()))) as client:
            result = await client.call_tool(tool, args)
            return json.loads(result.content[0].text)
    return asyncio.run(run())


def test_flaky_looking_test_gets_rerun():
    out = call("classify_failure", {"test_source": "void t() { Thread.sleep(10); }"})
    assert out["recommendation"] == "rerun"
    assert "sleep" in out["signals"]


def test_plain_test_gets_investigated():
    out = call("classify_failure", {"test_source": "void t() { assertEquals(1, 1); }"})
    assert out["recommendation"] == "investigate"


def test_pass_and_fail_on_same_code_is_flaky():
    out = call("classify_failure", {"test_source": "void t() { assertEquals(1, 1); }",
                                    "recent_results": ["fail", "pass"]})
    assert out["flaky_probability"] == 1.0
    assert out["recommendation"] == "rerun"
