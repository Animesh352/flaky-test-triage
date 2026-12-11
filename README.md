# flaky-triage

When a test fails in CI, a coding agent (or a person) has to decide whether the failure is real or the test is flaky. Trying to fix a flaky test wastes a fix attempt, and rerunning every failure wastes CI time. This project trains a model that scores how likely a test is to be flaky, serves it through MCP so an agent can ask before it starts a fix, and measures what that saves.

Work in progress. So far: the dataset, three models, and their evaluation tracked in MLflow.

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

The chance level for PR-AUC is 0.037. Within a project the models are useful. On a new project they rank flaky tests better than chance but most of what they flag is not flaky, because much of the signal is project-specific vocabulary. In practice that means training on your own repository's rerun history, not shipping one global model. Full numbers are in `results/cv_metrics.csv`.

The served model is `code`, trained on all tests and registered in MLflow as `flaky-triage-code` with the alias `champion`.

## License

MIT for the code. The FlakeFlagger data keeps its BSD 3-Clause license and is downloaded, not redistributed.
