FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-cache-dir .

ENV MLFLOW_TRACKING_URI=sqlite:////app/mlflow.db \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    PYTHONWARNINGS=ignore

# Train the served models at build time so the image is self-contained. The context
# step fetches each project's test classes to collect setup code for the setup model.
RUN bash scripts/download_data.sh /tmp/FlakeFlagger \
    && python -m flaky_triage.data --raw /tmp/FlakeFlagger --out /tmp/tests.csv.gz \
    && python -m flaky_triage.context --data /tmp/tests.csv.gz --work /tmp/ff-projects \
    && python -m flaky_triage.train --data /tmp/tests.csv.gz --skip-cv \
    && rm -rf /tmp/FlakeFlagger /tmp/ff-projects /tmp/tests.csv.gz

# MCP over stdio: docker run -i --rm flaky-triage
CMD ["python", "-m", "flaky_triage.mcp_server"]
