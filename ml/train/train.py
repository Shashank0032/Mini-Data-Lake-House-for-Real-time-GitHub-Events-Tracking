# ml/train/train.py
import os, io, json, math, datetime
from typing import List
import pandas as pd
import numpy as np
from google.cloud import storage
from sklearn.ensemble import IsolationForest
from joblib import dump
import mlflow

"""
Reads raw NDJSON from GCS -> builds per-repo/per-minute aggregates (gold-like features),
trains an IsolationForest anomaly detector, logs to MLflow (optional), and uploads:
  - features parquet:  gs://<BUCKET>/gold/features/ingest_date=YYYY-MM-DD/features_<epoch>.parquet
  - model artifact:    gs://<BUCKET>/models/latest/model.joblib
  - metadata JSON:     gs://<BUCKET>/models/latest/metadata.json  (threshold, feature order)

Env:
  GCS_BUCKET                (required)
  HOURS_TO_READ             (default 3)
  MLFLOW_TRACKING_URI       (optional; if set, logs runs + registers model_name)
  MLFLOW_EXPERIMENT_NAME    (default "github-anomaly-demo")
  MLFLOW_REGISTER_MODEL     (optional, e.g., "github-anomaly")
"""

GCS_BUCKET = os.environ.get("GCS_BUCKET")
assert GCS_BUCKET, "GCS_BUCKET env var is required"
HOURS_TO_READ = int(os.environ.get("HOURS_TO_READ", "3"))
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI")
MLFLOW_EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "github-anomaly-demo")
MLFLOW_REGISTER_MODEL = os.environ.get("MLFLOW_REGISTER_MODEL")  # optional

storage_client = storage.Client()
bucket = storage_client.bucket(GCS_BUCKET)

RAW_PREFIX = "raw/"
FEATURES_PREFIX = "gold/features"
MODEL_PREFIX = "models/latest"

FEATURE_COLS = ["total_events","push_events","pr_events","unique_users","avg_payload_size"]

def list_recent_raw_blobs(hours: int) -> List:
    """List raw blobs from last N hours quickly by filtering folder names."""
    now = datetime.datetime.utcnow()
    dates = set()
    for h in range(hours + 2):  # +2 to be safe across hour boundaries
        dt = now - datetime.timedelta(hours=h)
        dates.add((dt.strftime("%Y-%m-%d"), dt.strftime("%H")))
    # Scan minimal prefixes
    blobs = []
    for d, hh in dates:
        prefix = f"{RAW_PREFIX}ingest_date={d}/hour={hh}/"
        blobs.extend(list(storage_client.list_blobs(GCS_BUCKET, prefix=prefix)))
    return blobs

def read_ndjson_blobs_to_df(blobs: List) -> pd.DataFrame:
    rows = []
    for b in blobs:
        data = b.download_as_bytes()
        if not data:
            continue
        for line in data.splitlines():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # normalize minimal fields
    df["created_at"] = pd.to_datetime(df.get("created_at"))
    df["_ingest_ts"] = pd.to_datetime(df.get("_ingest_ts"))
    df["repo_name"] = df.get("repo", {}).apply(lambda x: x.get("name") if isinstance(x, dict) else None)
    df["actor_login"] = df.get("actor", {}).apply(lambda x: x.get("login") if isinstance(x, dict) else None)
    df["type"] = df["type"].astype(str)
    # payload_size may be absent; default to 0
    try:
        df["payload_size"] = df.get("payload", {}).apply(lambda x: x.get("size", 0) if isinstance(x, dict) else 0)
    except Exception:
        df["payload_size"] = 0
    # drop rows with no repo or timestamp
    df = df.dropna(subset=["repo_name","created_at"])
    # dedupe on event id if available
    if "id" in df.columns:
        df = df.drop_duplicates(subset=["id"])
    return df

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    # 1-minute window
    df["window_start"] = df["created_at"].dt.floor("min")
    agg = df.groupby(["repo_name","window_start"]).agg(
        total_events=("type","count"),
        push_events=("type", lambda s: (s=="PushEvent").sum()),
        pr_events=("type", lambda s: (s.str.contains("PullRequest")).sum()),
        unique_users=("actor_login","nunique"),
        avg_payload_size=("payload_size","mean")
    ).reset_index()
    # fillna
    agg[FEATURE_COLS] = agg[FEATURE_COLS].fillna(0)
    # stable sort
    agg = agg.sort_values(["repo_name","window_start"])
    return agg

def upload_parquet(df: pd.DataFrame, prefix: str) -> str:
    now = datetime.datetime.utcnow()
    ingest_date = now.strftime("%Y-%m-%d")
    epoch = int(now.timestamp())
    path = f"{prefix}/ingest_date={ingest_date}/features_{epoch}.parquet"
    bio = io.BytesIO()
    df.to_parquet(bio, index=False)
    bio.seek(0)
    blob = bucket.blob(path)
    blob.upload_from_file(bio, content_type="application/octet-stream")
    return path

def upload_bytes(b: bytes, path: str, content_type="application/octet-stream"):
    blob = bucket.blob(path)
    blob.upload_from_string(b, content_type=content_type)

def main():
    print("[train] listing raw blobs…")
    blobs = list_recent_raw_blobs(HOURS_TO_READ)
    print(f"[train] found {len(blobs)} files")
    df = read_ndjson_blobs_to_df(blobs)
    if df.empty:
        print("[train] no data; exiting")
        return

    feats = build_features(df)
    if feats.empty:
        print("[train] no features; exiting")
        return

    # Save features (gold-like)
    features_path = upload_parquet(feats, FEATURES_PREFIX)
    print(f"[train] features uploaded: gs://{GCS_BUCKET}/{features_path}")

    # Train IsolationForest
    X = feats[FEATURE_COLS].astype(float).values
    iso = IsolationForest(contamination=0.02, random_state=42)
    iso.fit(X)
    scores = iso.decision_function(X)  # higher is more normal
    # threshold at 5th percentile (tunable)
    threshold = float(np.percentile(scores, 5.0))

    # Optional: MLflow logging
    if MLFLOW_TRACKING_URI:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        with mlflow.start_run():
            mlflow.log_param("contamination", 0.02)
            mlflow.log_param("hours_back", HOURS_TO_READ)
            mlflow.log_metric("score_p05", threshold)
            mlflow.sklearn.log_model(iso, "model")
            if MLFLOW_REGISTER_MODEL:
                res = mlflow.register_model(
                    model_uri=mlflow.active_run().info.artifact_uri + "/model",
                    name=MLFLOW_REGISTER_MODEL
                )
                print(f"[train] registered model: {res.name} v{res.version}")

    # Always write a simple GCS model artifact (serving reads this)
    local_path = "/tmp/model.joblib"
    dump(iso, local_path)
    upload_bytes(open(local_path,"rb").read(), f"{MODEL_PREFIX}/model.joblib")

    metadata = {
        "feature_order": FEATURE_COLS,
        "threshold": threshold,
        "generated_at": datetime.datetime.utcnow().isoformat()+"Z",
        "features_path": features_path
    }
    upload_bytes(json.dumps(metadata, separators=(",",":")), f"{MODEL_PREFIX}/metadata.json", "application/json")

    print(f"[train] uploaded model + metadata to gs://{GCS_BUCKET}/{MODEL_PREFIX}/")

if __name__ == "__main__":
    main()
