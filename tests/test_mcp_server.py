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


class FixedSetupModel:
    """Stands in for the setup-code model: a test whose setup opens a server is flaky."""

    def predict_proba(self, frame):
        import numpy as np

        p = np.array([0.8 if "Server" in c else 0.2 for c in frame["context"]])
        return np.column_stack([1 - p, p])


def call(tool, args, setup_model=None):
    async def run():
        async with Client(build_server(Triage(FixedModel(), setup_model=setup_model))) as client:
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


def test_setup_code_from_test_file_is_used(tmp_path):
    f = tmp_path / "FooTest.java"
    f.write_text("public class FooTest {\n  @Before public void up() { s = new Server(8080); }\n"
                 "  @Test public void t() { assertEquals(1, s.get()); }\n}\n")
    args = {"test_source": "void t() { assertEquals(1, s.get()); }", "test_file": str(f)}
    out = call("classify_failure", args, setup_model=FixedSetupModel())
    assert out["model"] == "code+setup"
    assert out["recommendation"] == "rerun"
    assert "setup:network" in out["signals"]


def test_falls_back_to_body_only_model():
    out = call("classify_failure", {"test_source": "void t() { assertEquals(1, 1); }",
                                    "setup_source": "s = new Server(8080);"})
    assert out["model"] == "code"


def test_bad_test_file_is_reported_not_fatal():
    out = call("classify_failure", {"test_source": "void t() { }", "test_file": "/nope/Missing.java"},
               setup_model=FixedSetupModel())
    assert out["model"] == "code" and "note" in out
