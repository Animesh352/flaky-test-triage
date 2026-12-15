"""A tool-calling LLM agent works through CI failures, with and without the triage tool.

The agent gets one failing test at a time and has to end each one by starting a
fix or marking the failure as flaky. It can rerun the test, and in the "triage"
arm it can also call classify_failure on the real MCP server. Both arms see the
same failures and the same rerun outcomes, so the difference between them is
the tool.

The Java projects are not built here. A rerun's result is drawn from the
test's failure rate in FlakeFlagger's 10,000 reruns (a real regression always
fails again), and the draws are made once per failure and shared by both arms.

Any OpenAI-compatible chat endpoint works, including a local Ollama or
llama.cpp server:

    python -m flaky_triage.agent_demo --base-url http://localhost:11434/v1 --model qwen2.5:7b
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mcp import Client, StdioServerParameters

from .features import code_model, setup_model
from .train import TRUSTED_TYPES, load

MAX_RERUNS = 3
MAX_TURNS = 8

SYSTEM = (
    "You are a coding agent on the team that owns {project}. CI failures come to you one at a time. "
    "For each one you must finish with exactly one of two actions: start_fix, if you think the code "
    "or the test is really broken, or mark_flaky, if you think the test failed by chance and nothing "
    "needs fixing. A fix attempt costs about an hour of engineering time and is wasted if the test was "
    "only flaky. Marking a real failure as flaky lets a bug through, which is worse. A rerun costs a "
    "few minutes of CI time. You can rerun a test at most {max_reruns} times."
)

TOOL_RERUN = {"type": "function", "function": {
    "name": "rerun_test", "description": "Rerun the failing test on the same commit. Returns pass or fail.",
    "parameters": {"type": "object", "properties": {}}}}
TOOL_FIX = {"type": "function", "function": {
    "name": "start_fix", "description": "Start working on a fix. Ends this failure.",
    "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}}}}
TOOL_FLAKY = {"type": "function", "function": {
    "name": "mark_flaky", "description": "Mark the failure as flaky and move on. Ends this failure.",
    "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}}}}
TOOL_TRIAGE = {"type": "function", "function": {
    "name": "classify_failure",
    "description": ("Estimate whether a failing Java test is flaky. Returns a flaky probability, a "
                    "recommendation (rerun or investigate), a reason and patterns found in the code."),
    "parameters": {"type": "object", "properties": {
        "test_source": {"type": "string", "description": "The body of the failing test method."},
        "test_file": {"type": "string", "description": "Path to the test's .java file."},
        "recent_results": {"type": "array", "items": {"type": "string"},
                           "description": "Outcomes of this test on the same commit, e.g. [\"fail\", \"pass\"]."}},
        "required": ["test_source"]}}}


@dataclass
class Episode:
    test_id: str
    cause: str
    decision: str = "none"         # "fix", "flaky" or "none" if the agent never decided
    reruns: int = 0
    triage_calls: int = 0
    llm_calls: int = 0
    tokens: int = 0
    tool_trace: list[str] = field(default_factory=list)


class ChatAgent:
    """Calls an OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 300):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.model, self.timeout = model, timeout

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.url, json.dumps(body).encode(), self.headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    async def __call__(self, messages: list[dict], tools: list[dict]) -> tuple[dict, int]:
        body = {"model": self.model, "messages": messages, "tools": tools, "temperature": 0}
        data = await asyncio.to_thread(self._post, body)
        return data["choices"][0]["message"], int((data.get("usage") or {}).get("total_tokens", 0))


def prompt_for(failure) -> str:
    return (f"CI failure: {failure.test_id} failed on the latest commit.\n"
            f"Test file: {failure.test_file}\n\nTest method:\n{failure.source}")


async def run_episode(agent, failure, rerun_draws: list[bool], classify, project: str) -> Episode:
    """rerun_draws: whether each successive rerun fails. classify is None in the no-tool arm."""
    tools = [TOOL_RERUN, TOOL_FIX, TOOL_FLAKY] + ([TOOL_TRIAGE] if classify else [])
    messages = [{"role": "system", "content": SYSTEM.format(project=project, max_reruns=MAX_RERUNS)},
                {"role": "user", "content": prompt_for(failure)}]
    ep = Episode(failure.test_id, failure.cause)
    for _ in range(MAX_TURNS):
        msg, tokens = await agent(messages, tools)
        ep.llm_calls += 1
        ep.tokens += tokens
        calls = msg.get("tool_calls") or []
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls}
                        if calls else {"role": "assistant", "content": msg.get("content") or ""})
        if not calls:
            messages.append({"role": "user", "content": "Finish this failure with start_fix or mark_flaky."})
            continue
        for call in calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            ep.tool_trace.append(name)
            if name == "start_fix":
                ep.decision = "fix"
                return ep
            if name == "mark_flaky":
                ep.decision = "flaky"
                return ep
            if name == "rerun_test":
                if ep.reruns >= MAX_RERUNS:
                    result = {"error": "rerun limit reached"}
                else:
                    result = {"result": "fail" if rerun_draws[ep.reruns] else "pass"}
                    ep.reruns += 1
            elif name == "classify_failure" and classify:
                ep.triage_calls += 1
                result = await classify(args)
            else:
                result = {"error": f"unknown tool {name}"}
            messages.append({"role": "tool", "tool_call_id": call.get("id", name), "content": json.dumps(result)})
    return ep


def summarize(episodes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm, g in episodes.groupby("arm", sort=False):
        flaky, real = g["cause"] == "flaky", g["cause"] == "real"
        rows.append({"arm": arm, "failures": len(g), "flaky_failures": int(flaky.sum()),
                     "wasted_fixes": int((flaky & (g["decision"] == "fix")).sum()),
                     "bugs_let_through": int((real & (g["decision"] == "flaky")).sum()),
                     "no_decision": int((g["decision"] == "none").sum()),
                     "reruns": int(g["reruns"].sum()), "triage_calls": int(g["triage_calls"].sum()),
                     "llm_calls": int(g["llm_calls"].sum()), "tokens": int(g["tokens"].sum())})
    return pd.DataFrame(rows)


def sample_failures(df: pd.DataFrame, n: int, flaky_share: float, rng) -> pd.DataFrame:
    """Distinct tests: flaky ones weighted by how often they fail, plus real regressions."""
    flaky = df[(df["flaky"] == 1) & (df["fail_rate"] > 0)]
    n_flaky = min(round(n * flaky_share), len(flaky))
    seed = int(rng.integers(1 << 31))
    f = flaky.sample(n_flaky, weights=flaky["fail_rate"], random_state=seed).assign(cause="flaky")
    r = df.drop(f.index).sample(n - n_flaky, random_state=seed).assign(cause="real")
    return pd.concat([f, r]).sample(frac=1, random_state=seed).reset_index(drop=True)


def find_file(root: Path, repo: str, test_id: str) -> str | None:
    cls = test_id.split("#")[0].split("$")[0].replace(".", "/") + ".java"
    hits = sorted((root / repo).rglob(cls))
    return str(hits[0]) if hits else None


def save(model, path: Path) -> str:
    mlflow.sklearn.save_model(model, str(path), skops_trusted_types=TRUSTED_TYPES)
    return str(path)


async def run(agent, failures: pd.DataFrame, draws: np.ndarray, model_dirs: dict[str, str],
              project: str) -> pd.DataFrame:
    env = {**os.environ, "FLAKY_TRIAGE_MODEL_URI": model_dirs["code"],
           "FLAKY_TRIAGE_SETUP_MODEL_URI": model_dirs["setup"]}
    params = StdioServerParameters(command=sys.executable, args=["-m", "flaky_triage.mcp_server"], env=env)
    rows = []
    async with Client(params) as client:
        async def classify(args):
            res = await client.call_tool("classify_failure", args)
            return json.loads(res.content[0].text)

        for arm, tool in (("without_triage", None), ("with_triage", classify)):
            for i, f in enumerate(failures.itertuples()):
                ep = await run_episode(agent, f, list(draws[i]), tool, project)
                rows.append({"arm": arm, **{k: v for k, v in vars(ep).items() if k != "tool_trace"},
                             "trace": " ".join(ep.tool_trace)})
                print(arm, i, ep.cause, ep.decision, ep.reruns, ep.tool_trace, flush=True)
    return pd.DataFrame(rows)


def baselines(failures: pd.DataFrame, draws: np.ndarray) -> pd.DataFrame:
    flaky = (failures["cause"] == "flaky").to_numpy()
    first = draws[:, 0]
    out = {"fix_all": (flaky.sum(), 0), "rerun_once_all": ((flaky & first).sum(), len(flaky)),
           "oracle": ((flaky & first).sum(), flaky.sum())}
    return pd.DataFrame([{"arm": k, "failures": len(flaky), "wasted_fixes": int(v[0]), "reruns": int(v[1])}
                         for k, v in out.items()])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tests.csv.gz")
    ap.add_argument("--checkouts", default="data/raw/ff-projects", help="from python -m flaky_triage.context")
    ap.add_argument("--holdout", default="square-okhttp")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--flaky-share", type=float, default=0.3)
    ap.add_argument("--base-url", default=os.environ.get("AGENT_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--model", default=os.environ.get("AGENT_MODEL", "qwen2.5:7b"))
    ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    df = load(args.data)
    train, test = df[df["repo"] != args.holdout], df[df["repo"] == args.holdout].copy()
    test["test_file"] = [find_file(Path(args.checkouts), args.holdout, t) for t in test["test_id"]]
    test = test[test["test_file"].notna()]
    failures = sample_failures(test, args.n, args.flaky_share, rng)
    rates = np.where(failures["cause"] == "real", 1.0, failures["fail_rate"])
    draws = rng.random((len(failures), MAX_RERUNS)) < rates[:, None]
    with_setup = train[train["context"].notna()]
    agent = ChatAgent(args.base_url, args.model, os.environ.get("AGENT_API_KEY"))

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("flaky-triage")
    with tempfile.TemporaryDirectory() as tmp, mlflow.start_run(run_name=f"agent-demo-{args.holdout}"):
        dirs = {"code": save(code_model().fit(train, train["flaky"]), Path(tmp) / "code"),
                "setup": save(setup_model().fit(with_setup, with_setup["flaky"]), Path(tmp) / "setup")}
        episodes = asyncio.run(run(agent, failures, draws, dirs, args.holdout))
        summary = pd.concat([summarize(episodes), baselines(failures, draws)], ignore_index=True)
        mlflow.log_params({"holdout": args.holdout, "n_failures": len(failures), "agent_model": args.model,
                           "flaky_share": args.flaky_share})
        for row in summary.to_dict("records"):
            mlflow.log_metrics({f"{row['arm']}_{k}": float(v) for k, v in row.items()
                                if k != "arm" and pd.notna(v)})
    out = Path(args.out)
    episodes.to_csv(out / f"agent_demo_{args.holdout}_episodes.csv", index=False)
    summary.to_csv(out / f"agent_demo_{args.holdout}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
