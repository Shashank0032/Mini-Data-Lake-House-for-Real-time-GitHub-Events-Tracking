# ml/serve_api/app.py
import os, io, json, time
from typing import Optional
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from google.cloud import storage
import pandas as pd
from joblib import load

"""
Model API:
- Loads model + metadata from GCS on startup:
    gs://<BUCKET>/models/latest/model.joblib
    gs://<BUCKET>/models/latest/metadata.json
- POST /score  -> provide features directly
- GET  /score_repo?repo_name=...  -> reads latest features parquet and scores

Env:
  GCS_BUCKET              (required)
  FEATURES_PREFIX         (default "gold/features")
  MODEL_PREFIX            (default "models/latest")
  REFRESH_SECONDS         (default 0; if >0, periodically refreshes model)
"""

GCS_BUCKET = os.environ.get("GCS_BUCKET")
assert GCS_BUCKET, "GCS_BUCKET env var is required"
FEATURES_PREFIX = os.environ.get("FEATURES_PREFIX", "gold/features")
MODEL_PREFIX = os.environ.get("MODEL_PREFIX", "models/latest")
REFRESH_SECONDS = int(os.environ.get("REFRESH_SECONDS", "0"))

storage_client = storage.Client()
bucket = storage_client.bucket(GCS_BUCKET)

app = FastAPI(title="Github Anomaly Model API")

class FeaturePayload(BaseModel):
    repo_name: Optional[str] = Field(None, description="Repo name; optional for /score")
    total_events: float
    push_events: float
    pr_events: float
    unique_users: float
    avg_payload_size: float

_model = None
_meta = None
_last_load = 0.0

def _gcs_read_text(path: str) -> str:
    return bucket.blob(path).download_as_text()

def _gcs_read_bytes(path: str) -> bytes:
    return bucket.blob(path).download_as_bytes()

def _load_model():
    global _model, _meta, _last_load
    model_bytes = _gcs_read_bytes(f"{MODEL_PREFIX}/model.joblib")
    _model = load(io.BytesIO(model_bytes))
    _meta = json.loads(_gcs_read_text(f"{MODEL_PREFIX}/metadata.json"))
    _last_load = time.time()

def _maybe_refresh():
    if REFRESH_SECONDS > 0 and (time.time() - _last_load) > REFRESH_SECONDS:
        _load_model()

def _latest_features_parquet_path() -> Optional[str]:
    # list under FEATURES_PREFIX/ingest_date=YYYY-MM-DD/ and choose lexicographically latest file
    blobs = list(storage_client.list_blobs(GCS_BUCKET, prefix=f"{FEATURES_PREFIX}/"))
    parquet_blobs = [b.name for b in blobs if b.name.endswith(".parquet")]
    if not parquet_blobs:
        return None
    parquet_blobs.sort()  # names have epoch embedded -> lexicographic works within same date
    return parquet_blobs[-1]

@app.on_event("startup")
def startup_event():
    _load_model()

@app.get("/healthz")
def healthz():
    return {"ok": True, "bucket": GCS_BUCKET, "loaded": _model is not None, "threshold": _meta.get("threshold", None)}

@app.post("/score")
def score(payload: FeaturePayload):
    _maybe_refresh()
    if _model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    feature_order = _meta["feature_order"]
    x = np.array([[getattr(payload, f) for f in feature_order]], dtype=float)
    score = float(_model.decision_function(x)[0])
    anomaly = bool(score < float(_meta["threshold"]))
    return {"anomaly": anomaly, "score": score, "threshold": _meta["threshold"], "repo_name": payload.repo_name}

@app.get("/score_repo")
def score_repo(repo_name: str = Query(..., description="e.g., 'tensorflow/tensorflow'")):
    _maybe_refresh()
    path = _latest_features_parquet_path()
    if not path:
        raise HTTPException(status_code=404, detail="No features parquet found")
    # download parquet to memory
    data = bucket.blob(path).download_as_bytes()
    df = pd.read_parquet(io.BytesIO(data))
    row = df[df["repo_name"] == repo_name].sort_values("window_start").tail(1)
    if row.empty:
        raise HTTPException(status_code=404, detail=f"No features for repo {repo_name}")
    feat = row.iloc[0]
    payload = FeaturePayload(
        repo_name=repo_name,
        total_events=float(feat["total_events"]),
        push_events=float(feat["push_events"]),
        pr_events=float(feat["pr_events"]),
        unique_users=float(feat["unique_users"]),
        avg_payload_size=float(feat["avg_payload_size"])
    )
    return score(payload)
