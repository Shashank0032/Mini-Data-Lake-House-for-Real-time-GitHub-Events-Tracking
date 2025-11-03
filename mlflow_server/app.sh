#!/usr/bin/env bash
set -euo pipefail
MLFLOW_BACKEND_STORE_URI=${MLFLOW_BACKEND_STORE_URI:-sqlite:///mlflow.db}
MLFLOW_ARTIFACT_ROOT=${MLFLOW_ARTIFACT_ROOT:-./mlruns}
PORT=${PORT:-5000}
echo "Starting MLflow server on :$PORT"
echo "Backend store: $MLFLOW_BACKEND_STORE_URI"
echo "Artifact root: $MLFLOW_ARTIFACT_ROOT"
mlflow server \
  --backend-store-uri "$MLFLOW_BACKEND_STORE_URI" \
  --default-artifact-root "$MLFLOW_ARTIFACT_ROOT" \
  --host 0.0.0.0 \
  --port "$PORT"
