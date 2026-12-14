# flaky-triage

[![CI](https://github.com/Animesh352/flaky-test-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/Animesh352/flaky-test-triage/actions/workflows/ci.yml)

When a test fails in CI, a coding agent (or a person) has to decide whether the failure is real or the test is flaky. Trying to fix a flaky test wastes a fix attempt, and rerunning every failure wastes CI time. This project trains a model that scores how likely a test is to be flaky, serves it through MCP so an agent can ask before it starts a fix, and measures what that saves.

The short version: on projects it was trained on, the model gets almost all the benefit of rerunning every failure with a third of the reruns. On a project it has never seen, the first model caught too few flaky tests to help much. A second model built for new codebases, with a per-project threshold, recovers about half of what rerunning everything would save, using about a quarter of the reruns. On a second dataset from different projects, the models rank tests only modestly better than chance. Adding each test class's setup code helps on both datasets, though on the second one the gain is not yet clear of noise. The numbers and their uncertainty are below.

```mermaid
flowchart LR
    A[FlakeFlagger data] --> B[Feature and token pipeline]
    B --> C[Cross-validation runs]
    C --> D[(MLflow tracking and registry)]
    H[Project checkouts] -->|setup methods, fields, base classes| B
    D -->|champion aliases| E[MCP server]
    F[Coding agent] -->|classify_failure with test_file| E
    E -->|reads setup code| I[Agent checkout]
    E -->|rerun or investigate| F
    C --> G[Fix-attempt simulation]
```

## Data

[FlakeFlagger](https://github.com/AlshammariA/FlakeFlagger) (Alshammari et al., ICSE 2021, BSD 3-Clause). The authors reran the test suites of 24 Java projects 10,000 times and labeled a test flaky if it both passed and failed. After joining their feature table, rerun results and test bodies, the dataset here has 22,179 tests from 23 projects, 810 of them flaky. Models are scored on the 21,690 tests whose source code is included (3.7% flaky).

```bash
pip install -e ".[dev]"
bash scripts/download_data.sh          # pinned commit of FlakeFlagger
python -m flaky_triage.data            # builds data/tests.csv.gz
python -m flaky_triage.train           # CV, MLflow runs, registers the served model
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Models

- `code`: logistic regression on tokens from the test body plus counts of patterns linked to flakiness (sleeps, threads, network, time, randomness, files). It only needs the source, so it works on any Java test.
- `metrics`: gradient boosted trees on FlakeFlagger's runtime and history features (coverage, execution time, code churn). These need FlakeFlagger's instrumentation to compute.
- `combined`: tokens, code patterns and metrics together.
- `shared`: built to carry over to new codebases. The logistic regression only keeps tokens used in at least 5 training projects, so names private to one codebase drop out, and it is averaged with gradient boosted trees on the code pattern counts. It only needs the source.
- `suite`: `shared` plus FlakeFlagger's metrics, with each test's code stats and metrics also expressed as a percentile within its own project. It scores a whole test suite at once, so it needs the project's other tests and the instrumentation.

## Results so far

Each model is scored two ways. Stratified 5-fold CV mixes tests from all projects, as the FlakeFlagger paper did. Leave-one-project-out trains on 22 projects and scores the held-out one, which is what you get on a codebase the model has never seen. Intervals are 95% bootstrap (resampling projects for leave-one-project-out).

| Model | CV | PR-AUC | ROC-AUC | F1 at 0.5 |
|---|---|---|---|---|
| code | stratified | 0.76 (0.73-0.78) | 0.98 | 0.58 |
| code | leave project out | 0.11 (0.06-0.28) | 0.79 | 0.15 |
| metrics | stratified | 0.74 (0.71-0.77) | 0.96 | 0.53 |
| metrics | leave project out | 0.08 (0.03-0.20) | 0.69 | 0.12 |
| combined | stratified | 0.76 (0.73-0.79) | 0.98 | 0.57 |
| combined | leave project out | 0.10 (0.05-0.33) | 0.77 | 0.16 |
| shared | stratified | 0.58 (0.54-0.61) | 0.96 | 0.49 |
| shared | leave project out | 0.14 (0.07-0.34) | 0.79 | 0.18 |
| suite | stratified | 0.72 (0.69-0.75) | 0.97 | 0.55 |
| suite | leave project out | 0.21 (0.10-0.48) | 0.81 | 0.26 |

### New projects

The leave-project-out PR-AUC above pools every project's tests, so it also asks whether a score of 0.3 means the same thing in every codebase. Averaging PR-AUC within each project instead, against 0.11 for random scores (higher than the 0.09 flaky share, because small projects with few flaky tests give random rankings a head start), `code` scores 0.23, `shared` 0.23 and `suite` 0.29. So the models do rank a new project's tests better than chance, and much of what the pooled number punishes is that scores are not comparable across projects. `shared` gives up a lot on projects it has seen (0.58 against 0.76), so `code` stays the default and `shared` is registered separately for new codebases. The intervals for the leave-project-out rows still overlap, since 22 projects is not many.

The chance level for PR-AUC is 0.037. Within a project the models are useful. On a new project they rank flaky tests better than chance but most of what they flag is not flaky, because much of the signal is project-specific vocabulary. In practice that means training on your own repository's rerun history, not shipping one global model. Full numbers are in `results/cv_metrics.csv`.

The served model is `code`, trained on all tests and registered in MLflow as `flaky-triage-code` with the alias `champion`.

## Using it from an agent

The MCP server exposes two tools. `classify_failure` takes the body of a failing test, and optionally its recent results on the same commit, and returns a flaky probability, a recommendation (`rerun` or `investigate`), a reason, the flakiness-related patterns it found, and which model scored it. If the test both passed and failed on the same commit it is flaky by definition and the model is skipped. `model_info` reports the models and threshold in use.

An agent can also pass `test_file`, the path to the test's `.java` file in its checkout. The server then reads the class's setup methods, fields and initializers, follows base classes it can find in the same repository (up to three levels), and scores the test with the `code+setup` model (see [Setup code](#setup-code)). Patterns found in the setup code come back marked `setup:`, such as `setup:network`. An agent that already has the setup code can pass it as `setup_source` instead. If no setup code is found, the file cannot be read, or the setup model is not registered, the body-only `code` model is used and the response says `"model": "code"`.

```bash
python -m flaky_triage.mcp_server     # stdio; loads flaky-triage-code and flaky-triage-setup @champion
```

Client config:

```json
{
  "mcpServers": {
    "flaky-triage": {
      "command": "python",
      "args": ["-m", "flaky_triage.mcp_server"],
      "env": {
        "MLFLOW_TRACKING_URI": "sqlite:////absolute/path/to/mlflow.db",
        "FLAKY_TRIAGE_THRESHOLD": "0.5"
      }
    }
  }
}
```

`FLAKY_TRIAGE_MODEL_URI` and `FLAKY_TRIAGE_SETUP_MODEL_URI` can point at any MLflow model, including a saved model folder. For a codebase the training data does not cover, `models:/flaky-triage-shared@champion` is the better choice.

## Does it save fix attempts?

`python -m flaky_triage.simulate` models a stream of CI failures. A share of them come from flaky tests, weighted by how often each test failed in the 10,000 reruns, and the rest are real regressions on random tests, which fail every rerun. Each policy is scored on wasted fix attempts (trying to fix a flaky failure) and reruns, as expected counts per 1,000 failures. Scores are out-of-fold, and the intervals resample projects.

- `fix_all`: try a fix on every failure.
- `rerun_all`: rerun once, fix only if it fails again.
- `model`: rerun first only when the flaky score is at least 0.5.
- `model_top`: rerun first when the score is in the top 10% of the test's own project. This uses no labels from the project, only how its tests score, so it works on a new codebase where a fixed threshold is miscalibrated.
- `oracle`: rerun exactly the flaky failures.

With 30% of failures coming from flaky tests and one rerun:

| Policy | Scores from | Wasted fixes | Reruns |
|---|---|---|---|
| fix_all | | 300 | 0 |
| rerun_all | | 139 (56-163) | 1000 |
| oracle | | 139 (54-163) | 300 |
| model | seen projects | 150 (72-190) | 333 (183-395) |
| model | unseen project | 284 (232-299) | 76 (21-209) |
| model_top, `code` | unseen project | 246 (242-276) | 179 (96-197) |
| model_top, `shared` | unseen project | 212 (193-279) | 258 (93-308) |

One rerun does not clear every flaky failure, because the tests that fail most often in CI are the ones that fail most often on a rerun too. On projects it has seen, the model gets almost all of the benefit of rerunning everything with a third of the reruns, close to the oracle. On a new project at the default threshold it flags too little to matter. With `shared` and the per-project top 10%, it avoids about half of the wasted fixes that rerunning everything avoids (88 of 161) with about a quarter of the reruns. The 10% was set before running the simulation. Most of the gain over the first model comes from the per-project threshold, and the intervals for the two models overlap. `suite` ranks better by PR-AUC but does slightly worse here (227 wasted), probably because the simulation weights flaky tests by how often they fail, and PR-AUC counts every flaky test the same. Results with three reruns are in `results/fix_attempts_k3.csv`.

### End to end through MCP

`python -m flaky_triage.agent_replay` trains the code model without spring-boot, serves it with the real MCP server over stdio, and replays 500 sampled spring-boot failures, calling `classify_failure` for each one. It wasted 135 fix attempts with 3 reruns, against 64 wasted with 500 reruns for `rerun_all`. That matches the unseen-project result above. Tool latency was 7 ms at the median. The run is logged to MLflow as `agent-replay-spring-projects-spring-boot`.

## A second dataset

To check that the results are not specific to FlakeFlagger, `code` and `shared` were trained on all of FlakeFlagger and scored on [IDoFT](https://mir.cs.illinois.edu/flakytests), the International Dataset of Flaky Tests, which includes the tests found by iDFlakies. Only NOD tests are used (they pass and fail on the same code in the same order, which is what FlakeFlagger's reruns label). Projects FlakeFlagger covers are left out, and test bodies are fetched from each project at the commit where the flaky test was found.

```bash
bash scripts/download_idoft.sh
python -m flaky_triage.idoft            # builds data/idoft_tests.csv.gz
python -m flaky_triage.cross_dataset    # results/cross_dataset_idoft.csv
```

That gives 11,167 tests from 44 projects, 580 of them flaky. IDoFT only lists flaky tests, so every other test in the same modules counts as not flaky, and some of those may be flaky without anyone having caught it. One project (alibabacloud-tairjedis-sdk) has 336 of the flaky tests, so results are also shown without it.

| Model | Projects | PR-AUC (chance) | ROC-AUC | PR-AUC within each project (random) | Flaky tests in project's top 10% |
|---|---|---|---|---|---|
| code | all 44 | 0.06 (0.05) | 0.54 (0.40-0.76) | 0.31 (0.22) | 14% |
| code | without the largest | 0.03 (0.02) | 0.59 (0.35-0.80) | 0.30 (0.20) | 17% |
| shared | all 44 | 0.06 (0.05) | 0.54 (0.41-0.73) | 0.31 (0.22) | 12% |
| shared | without the largest | 0.03 (0.02) | 0.55 (0.38-0.75) | 0.30 (0.21) | 14% |

The models carry over weakly. Pooled across projects they are close to chance, and the ROC-AUC intervals include 0.5. Within each project they rank flaky tests above chance (0.30 against about 0.21, where 95% of random rankings stay under about 0.27), but a reviewer would rightly call that a small effect. `shared` does no better than `code` here, unlike on FlakeFlagger's own projects. Two likely reasons: the cause is often outside the test method (the largest project's tests talk to a Redis-compatible server set up in a shared base class, which a model that reads only the method cannot see), and IDoFT's non-flaky labels are less certain than FlakeFlagger's 10,000 reruns. The next section tests the first reason. The practical reading is that a flakiness model needs some labeled history from the codebase it serves, and on a fresh codebase rerun history is the stronger signal.

## Setup code

A test's flakiness often comes from code around it: a `setUp` method that starts a server, a field holding a shared client, or a base class that opens a database connection. FlakeFlagger only ships test method bodies, so `python -m flaky_triage.context` fetches each project at the commit its tests came from (the commits are in `scripts/flakeflagger_commits.csv`) and collects, for each test class, its annotations, fields, initializers, and setup and teardown methods, plus the same from up to three base classes in the repository. The `code+setup` model is `code` with tokens and pattern counts from that setup code added.

```bash
python -m flaky_triage.context          # adds a context column to data/tests.csv.gz
python -m flaky_triage.setup_eval       # results/setup_code.csv
python -m flaky_triage.context --data data/idoft_tests.csv.gz \
    --idoft-list data/raw/idoft/pr-data.csv --work data/raw/idoft-projects
python -m flaky_triage.cross_dataset    # adds code+setup rows to the IDoFT results
```

Setup code was found for 91% of the tests but only 75% of the flaky ones, so whether it was found is itself linked to the label. To keep that from leaking in, both models below are trained and scored only on the 19,777 tests (608 flaky) where it was found. Intervals resample whole projects. The gain column is a paired interval for `code+setup` minus `code`.

| Check | Measure | code | code+setup | Gain (95% interval) |
|---|---|---|---|---|
| Mixed projects (stratified) | PR-AUC | 0.69 | 0.76 | +0.01 to +0.13 |
| Mixed projects (stratified) | PR-AUC within each project | 0.49 | 0.55 | +0.02 to +0.10 |
| New project (leave one out) | PR-AUC | 0.09 | 0.10 | -0.02 to +0.11 |
| New project (leave one out) | PR-AUC within each project (random 0.10) | 0.22 | 0.28 | +0.01 to +0.12 |
| IDoFT, all 44 projects | PR-AUC (chance 0.05) | 0.06 | 0.16 | 0.00 to +0.37 |
| IDoFT, all 44 projects | ROC-AUC | 0.54 | 0.80 | |
| IDoFT, without the largest | PR-AUC (chance 0.02) | 0.03 | 0.06 | -0.001 to +0.27 |
| IDoFT, without the largest | ROC-AUC | 0.58 | 0.69 | |
| IDoFT, without the largest | PR-AUC within each project (random 0.20) | 0.30 | 0.34 | -0.02 to +0.11 |

Setup code helps, and it is the first change in this project that improves results on both datasets. The gains that clear zero are on FlakeFlagger: about 0.06 PR-AUC within each project, both for projects the model has seen and for one it has not. On IDoFT every number moves the right way, and ROC-AUC goes from close to chance to clearly above it, but with 44 projects the intervals on the gain still touch zero, so that part is a promising result rather than a settled one. The `code` rows here are trained on the same tests as `code+setup`, which is why they differ slightly from the tables above. `python -m flaky_triage.train` registers this model as `flaky-triage-setup`, trained on the tests where setup code was found, and the MCP server uses it when an agent passes the test's file.

## Docker

The image downloads the pinned data, fetches the test classes it needs from each project for the setup code, trains and registers the models at build time, and runs the MCP server over stdio. To let it read `test_file` paths, mount the checkout at the same path, for example `docker run -i --rm -v "$PWD:$PWD:ro" flaky-triage`.

```bash
docker build -t flaky-triage .
docker run -i --rm flaky-triage
```

For an MCP client, use `docker` as the command with `["run", "-i", "--rm", "flaky-triage"]` as the arguments. CI builds the image on every push and checks that the setup-code model scores a sample test.

## License

MIT for the code. The FlakeFlagger data keeps its BSD 3-Clause license and is downloaded, not redistributed.
