# flaky-triage

[![CI](https://github.com/Animesh352/flaky-test-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/Animesh352/flaky-test-triage/actions/workflows/ci.yml)

Predicts whether a failing Java test is flaky, so a coding agent can rerun it before spending time on a fix. Models are tracked and registered in MLflow and served to agents through an MCP server.

Trained on FlakeFlagger (22,179 Java tests). It works well on projects it was trained on (PR-AUC 0.76, chance 0.037) and much worse on projects it has not seen (0.08 to 0.21).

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

## Quick start

```bash
pip install -e ".[dev]"
bash scripts/download_data.sh          # FlakeFlagger at a pinned commit
python -m flaky_triage.data            # builds data/tests.csv.gz
python -m flaky_triage.context         # adds setup code for each test class
python -m flaky_triage.train           # cross-validation, MLflow runs, model registry
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Data

[FlakeFlagger](https://github.com/AlshammariA/FlakeFlagger) (Alshammari et al., ICSE 2021). The authors reran the test suites of 24 Java projects 10,000 times and labeled a test flaky if it both passed and failed.

After joining their feature table, rerun results and test bodies: 22,179 tests from 23 projects, 810 flaky. Models are scored on the 21,690 tests that have source code (3.7% flaky).

## Models

| Model | Input | Notes |
|---|---|---|
| `code` | Test body | Logistic regression on code tokens plus counts of flaky patterns (sleeps, threads, network, time, randomness, files). Default served model. |
| `metrics` | FlakeFlagger metrics | Gradient boosted trees on coverage, execution time and churn. Needs FlakeFlagger's instrumentation. |
| `combined` | Body and metrics | Tokens, patterns and metrics in one logistic regression. |
| `shared` | Test body | Keeps only tokens used in 5 or more training projects, averaged with trees on the pattern counts. Meant for new codebases. |
| `suite` | Body, metrics, other tests | `shared` plus metrics and per-project percentiles. Scores a whole suite at once. |
| `code+setup` | Body and setup code | `code` plus tokens and pattern counts from the class's setup code. Used by the MCP server when it can read the test file. |

## Results

Two evaluation schemes:

- Stratified 5-fold CV mixes tests from all projects, as in the FlakeFlagger paper.
- Leave-one-project-out trains on 22 projects and tests on the held-out one. This matches using the model on a new codebase.

Intervals are 95% bootstrap. Leave-one-project-out intervals resample projects.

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

PR-AUC chance level is 0.037. Full numbers: `results/cv_metrics.csv`.

### New projects

The leave-project-out PR-AUC pools all projects, so it also penalizes scores that mean different things in different codebases. Averaged within each project instead:

| Model | PR-AUC within each project |
|---|---|
| random scores | 0.11 |
| code | 0.23 |
| shared | 0.23 |
| suite | 0.29 |

On a new project the ranking is better than random, but most flagged tests are still not flaky. Much of the signal is project-specific vocabulary, so it is best to train on your own rerun history. `shared` does worse on seen projects (0.58 vs 0.76), so `code` is the default.

## MCP server

```bash
python -m flaky_triage.mcp_server     # stdio
```

Tools:

- `classify_failure(test_source, recent_results=None, test_file=None, setup_source=None)` returns a flaky probability, a recommendation (`rerun` or `investigate`), a reason, the flaky patterns found, and the model used.
- `model_info()` returns the model URIs and threshold.

Behavior:

- If `recent_results` shows the test both passed and failed on the same commit, the test is flaky and the model is skipped.
- With `test_file`, the server reads the class's setup methods, fields and initializers, follows base classes in the same repository (up to three levels), and scores with `code+setup`. Patterns from setup code are prefixed with `setup:`, for example `setup:network`.
- `setup_source` passes setup code directly instead of a file path.
- If no setup code is found, the file can't be read, or the setup model isn't registered, the server uses `code` and returns `"model": "code"`.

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

| Variable | Default |
|---|---|
| `FLAKY_TRIAGE_MODEL_URI` | `models:/flaky-triage-code@champion` |
| `FLAKY_TRIAGE_SETUP_MODEL_URI` | `models:/flaky-triage-setup@champion` |
| `FLAKY_TRIAGE_THRESHOLD` | `0.5` |

Both URIs accept any MLflow model, including a saved model folder. For a codebase outside the training data, `models:/flaky-triage-shared@champion` works better.

## Fix-attempt simulation

```bash
python -m flaky_triage.simulate
```

Simulates a stream of CI failures. Flaky failures are drawn in proportion to how often each test failed in the 10,000 reruns. Real regressions are drawn from random tests and fail on every rerun. Each policy is scored on wasted fix attempts (fixing a flaky failure) and reruns per 1,000 failures, using out-of-fold scores. Intervals resample projects.

Policies:

- `fix_all`: fix every failure.
- `rerun_all`: rerun once, fix only if it fails again.
- `model`: rerun first when the score is 0.5 or higher.
- `model_top`: rerun first when the score is in the top 10% of the test's own project. Uses no labels from that project.
- `oracle`: rerun exactly the flaky failures.

30% flaky failures, one rerun:

| Policy | Scores from | Wasted fixes | Reruns |
|---|---|---|---|
| fix_all | | 300 | 0 |
| rerun_all | | 139 (56-163) | 1000 |
| oracle | | 139 (54-163) | 300 |
| model | seen projects | 150 (72-190) | 333 (183-395) |
| model | unseen project | 284 (232-299) | 76 (21-209) |
| model_top, `code` | unseen project | 246 (242-276) | 179 (96-197) |
| model_top, `shared` | unseen project | 212 (193-279) | 258 (93-308) |

On seen projects, `model` wastes about as few fixes as `rerun_all` with a third of the reruns. On an unseen project the 0.5 threshold flags too few tests, and `shared` with the top 10% cutoff works better: it avoids 88 of the 161 wasted fixes that `rerun_all` avoids, with about a quarter of the reruns.

Results with three reruns are in `results/fix_attempts_k3.csv`.

### End-to-end replay

```bash
python -m flaky_triage.agent_replay
```

Trains `code` without spring-boot, serves it through the MCP server over stdio, and replays 500 sampled spring-boot failures through `classify_failure`.

| Policy | Wasted fixes | Reruns |
|---|---|---|
| model via MCP | 135 | 3 |
| rerun_all | 64 | 500 |

With the default threshold the model flags almost nothing on this unseen project, as in the simulation. Median tool latency is 7 ms.

## Second dataset: IDoFT

```bash
bash scripts/download_idoft.sh
python -m flaky_triage.idoft            # builds data/idoft_tests.csv.gz
python -m flaky_triage.cross_dataset    # results/cross_dataset_idoft.csv
```

`code` and `shared` are trained on all of FlakeFlagger and tested on [IDoFT](https://mir.cs.illinois.edu/flakytests) (International Dataset of Flaky Tests, which includes the iDFlakies tests).

- Only NOD tests are used. These pass and fail on the same code in the same order, which matches FlakeFlagger's labels.
- Projects that FlakeFlagger covers are excluded.
- Test bodies come from each project at the commit where the flaky test was reported.
- 11,167 tests from 44 projects, 580 flaky.
- IDoFT lists only flaky tests, so the other tests in the same modules are labeled not flaky. Some of them may be flaky and undetected.
- One project (alibabacloud-tairjedis-sdk) has 336 of the flaky tests, so results are also shown without it.

| Model | Projects | PR-AUC (chance) | ROC-AUC | PR-AUC within each project (random) | Flaky tests in project's top 10% |
|---|---|---|---|---|---|
| code | all 44 | 0.06 (0.05) | 0.54 (0.40-0.76) | 0.31 (0.22) | 14% |
| code | without the largest | 0.03 (0.02) | 0.59 (0.35-0.80) | 0.30 (0.20) | 17% |
| shared | all 44 | 0.06 (0.05) | 0.54 (0.41-0.73) | 0.31 (0.22) | 12% |
| shared | without the largest | 0.03 (0.02) | 0.55 (0.38-0.75) | 0.30 (0.21) | 14% |

Pooled scores are close to chance, and `shared` is no better than `code`. Within each project the models do slightly better than random (0.30 vs about 0.21). In the largest project the cause is outside the test method: the tests connect to a Redis-compatible server set up in a shared base class.

## Setup code

Flakiness often comes from code around the test: a `setUp` method that starts a server, a shared client field, or a base class that opens a database connection. FlakeFlagger only includes test method bodies.

`python -m flaky_triage.context` checks out each project at the commit its tests came from (`scripts/flakeflagger_commits.csv`) and collects, for each test class:

- class annotations, fields and initializers
- setup and teardown methods
- the same from up to three base classes in the repository

```bash
python -m flaky_triage.context          # adds a context column to data/tests.csv.gz
python -m flaky_triage.setup_eval       # results/setup_code.csv
python -m flaky_triage.context --data data/idoft_tests.csv.gz \
    --idoft-list data/raw/idoft/pr-data.csv --work data/raw/idoft-projects
python -m flaky_triage.cross_dataset    # adds code+setup rows to the IDoFT results
```

Setup code was found for 91% of tests but only 75% of flaky tests. To avoid leaking the label, both models here use only the 19,777 tests (608 flaky) where it was found, so the `code` numbers differ slightly from the tables above. Gain is the 95% interval for `code+setup` minus `code`, resampling projects.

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

Setup code helps on both datasets. The IDoFT gain intervals include zero, so that result is less certain.

`python -m flaky_triage.train` registers this model as `flaky-triage-setup`.

## Docker

```bash
docker build -t flaky-triage .
docker run -i --rm flaky-triage
```

The build downloads the pinned data, fetches the test classes needed for setup code, trains and registers the models, and starts the MCP server over stdio.

- MCP client: command `docker`, args `["run", "-i", "--rm", "flaky-triage"]`.
- To use `test_file`, mount the checkout at the same path: `docker run -i --rm -v "$PWD:$PWD:ro" flaky-triage`.
- CI builds the image on every push and checks that the setup-code model scores a sample test.

## License

Code: MIT. FlakeFlagger data: BSD 3-Clause (fetched by the download script, not included in this repo).
