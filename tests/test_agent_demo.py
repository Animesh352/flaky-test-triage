import asyncio
import json
from types import SimpleNamespace

import pandas as pd

from flaky_triage.agent_demo import run_episode, summarize


def call(name, **args):
    return {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


async def scripted(messages, tools):
    """Asks the triage tool when it has one, reruns on its advice, and fixes anything else."""
    names = {t["function"]["name"] for t in tools}
    results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
    if not results:
        return {"tool_calls": [call("classify_failure", test_source="x")]} if "classify_failure" in names \
            else {"tool_calls": [call("start_fix")]}, 10
    last = results[-1]
    if last.get("recommendation") == "rerun":
        return {"tool_calls": [call("rerun_test")]}, 10
    if last.get("result") == "pass":
        return {"tool_calls": [call("mark_flaky")]}, 10
    return {"tool_calls": [call("start_fix")]}, 10


async def flaky_verdict(args):
    return {"recommendation": "rerun"}


def failure(cause):
    return SimpleNamespace(test_id=f"a.B#{cause}", cause=cause, test_file="B.java", source="void t() {}")


def test_triage_tool_saves_a_fix_on_a_flaky_failure():
    ep = asyncio.run(run_episode(scripted, failure("flaky"), [False, False, False], flaky_verdict, "p"))
    assert ep.decision == "flaky" and ep.reruns == 1 and ep.triage_calls == 1
    ep = asyncio.run(run_episode(scripted, failure("flaky"), [False] * 3, None, "p"))
    assert ep.decision == "fix" and ep.triage_calls == 0


def test_real_failure_fails_again_and_gets_fixed():
    ep = asyncio.run(run_episode(scripted, failure("real"), [True] * 3, flaky_verdict, "p"))
    assert ep.decision == "fix" and ep.reruns == 1


def test_summary_counts_wasted_fixes_and_bugs_let_through():
    eps = pd.DataFrame({"arm": ["a"] * 3, "cause": ["flaky", "real", "real"], "decision": ["fix", "flaky", "fix"],
                        "reruns": [0, 1, 1], "triage_calls": [1, 1, 1], "llm_calls": [2, 3, 3], "tokens": [5, 5, 5]})
    row = summarize(eps).iloc[0]
    assert row["wasted_fixes"] == 1 and row["bugs_let_through"] == 1 and row["reruns"] == 2
