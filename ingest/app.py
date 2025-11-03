# ingest/app.py
import os, time, json, random, string, datetime
from typing import List
from flask import Flask, jsonify
import requests
from google.cloud import storage

"""
Ingests GitHub events and writes NDJSON batches to GCS:
  gs://<BUCKET>/raw/ingest_date=YYYY-MM-DD/hour=HH/events_<epoch>.ndjson

Modes:
- HTTP mode (Cloud Run / local): GET /ingest does one fetch+write then returns.
- Loop mode (local): set LOOP_SECONDS>0 to fetch continuously on startup.

Env:
  GCS_BUCKET              (required)
  GITHUB_EVENTS_URL       (default: https://api.github.com/events)
  GITHUB_TOKEN            (optional; recommended to avoid rate limits)
  LOOP_SECONDS            (optional; e.g., 15) if set > 0, run loop on start
  BATCH_SIZE              (optional; default 100) max events saved per file
"""

app = Flask(__name__)

GCS_BUCKET = os.environ.get("GCS_BUCKET")
assert GCS_BUCKET, "GCS_BUCKET env var is required"

GITHUB_EVENTS_URL = os.environ.get("GITHUB_EVENTS_URL", "https://api.github.com/events")
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "100"))
LOOP_SECONDS = int(os.environ.get("LOOP_SECONDS", "0"))

storage_client = storage.Client()
bucket = storage_client.bucket(GCS_BUCKET)

def _rand_suffix(n=5):
    return ''.join(random.choices(string.ascii_lowercase + string.digits, k=n))

def fetch_github_events() -> List[dict]:
    headers = {"Accept": "application/vnd.github+json"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    resp = requests.get(GITHUB_EVENTS_URL, headers=headers, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list):
        return []
    return data[:BATCH_SIZE]

def write_ndjson_to_gcs(records: List[dict]) -> str:
    if not records:
        return ""
    now = datetime.datetime.utcnow()
    ingest_date = now.strftime("%Y-%m-%d")
    hour = now.strftime("%H")
    epoch = int(now.timestamp())
    prefix = f"raw/ingest_date={ingest_date}/hour={hour}"
    name = f"{prefix}/events_{epoch}_{_rand_suffix()}.ndjson"

    # massage records minimally and add ingest_ts
    lines = []
    ingest_ts = now.isoformat() + "Z"
    for r in records:
        r["_ingest_ts"] = ingest_ts
        lines.append(json.dumps(r, separators=(",", ":")))
    payload = "\n".join(lines)

    blob = bucket.blob(name)
    blob.upload_from_string(payload, content_type="application/x-ndjson")
    return name

@app.get("/healthz")
def healthz():
    return jsonify({"ok": True, "bucket": GCS_BUCKET, "github_url": GITHUB_EVENTS_URL})

@app.get("/ingest")
def ingest_once():
    events = fetch_github_events()
    path = write_ndjson_to_gcs(events)
    return jsonify({"wrote": len(events), "path": path})

def loop_ingest():
    while True:
        try:
            events = fetch_github_events()
            path = write_ndjson_to_gcs(events)
            print(f"[ingest] wrote={len(events)} path={path}")
        except Exception as e:
            print(f"[ingest] error: {e}")
        time.sleep(max(LOOP_SECONDS, 1))

if __name__ == "__main__":
    if LOOP_SECONDS > 0:
        loop_ingest()
    else:
        port = int(os.environ.get("PORT", "8080"))
        app.run(host="0.0.0.0", port=port)
