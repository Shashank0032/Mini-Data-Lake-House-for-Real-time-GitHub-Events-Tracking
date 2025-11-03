# ui/app.py  — UPDATED

import streamlit as st
# Must be the first Streamlit command:
st.set_page_config(page_title="GitHub Lakehouse Demo", layout="wide")

import os
import io
import requests
import pandas as pd
from google.cloud import storage

"""
Streamlit dashboard:
- Reads the latest features parquet (gold-like) from GCS and displays it.
- Calls Model API /score to flag anomalies.

Required env vars:
  GCS_BUCKET          (string)                        — your GCS bucket
  FEATURES_PREFIX     (string, default "gold/features")
  MODEL_API_URL       (string, e.g. http://localhost:8081 or Cloud Run URL)
"""

# -----------------------------
# Env & Clients
# -----------------------------
GCS_BUCKET = os.environ.get("GCS_BUCKET")
FEATURES_PREFIX = os.environ.get("FEATURES_PREFIX", "gold/features")
MODEL_API_URL = os.environ.get("MODEL_API_URL", "")

if not GCS_BUCKET:
    st.error("GCS_BUCKET env var is required.")
    st.stop()
if not MODEL_API_URL:
    st.error("MODEL_API_URL env var is required (e.g., http://localhost:8081).")
    st.stop()

storage_client = storage.Client()
bucket = storage_client.bucket(GCS_BUCKET)

# -----------------------------
# Data loading
# -----------------------------
@st.cache_data(ttl=30, show_spinner=False)
def list_latest_parquet_path(bucket_name: str, prefix: str) -> str | None:
    blobs = list(storage_client.list_blobs(bucket_name, prefix=f"{prefix}/"))
    parquet_blobs = [b.name for b in blobs if b.name.endswith(".parquet")]
    if not parquet_blobs:
        return None
    parquet_blobs.sort()
    return parquet_blobs[-1]

@st.cache_data(ttl=30, show_spinner=True)
def load_parquet_from_gcs(path: str) -> pd.DataFrame:
    data = bucket.blob(path).download_as_bytes()
    return pd.read_parquet(io.BytesIO(data))

def load_latest_features():
    latest = list_latest_parquet_path(GCS_BUCKET, FEATURES_PREFIX)
    if not latest:
        return None, pd.DataFrame()
    df = load_parquet_from_gcs(latest)
    return latest, df

# -----------------------------
# UI
# -----------------------------
st.title("🐟 Mini Lakehouse – GitHub Activity Anomaly Dashboard")

with st.sidebar:
    st.header("Config")
    st.write(f"**Bucket**: `{GCS_BUCKET}`")
    st.write(f"**Features prefix**: `{FEATURES_PREFIX}`")
    st.write(f"**Model API**: `{MODEL_API_URL}`")
    col_a, col_b = st.columns(2)
    refresh = col_a.button("Refresh features")
    auto = col_b.toggle("Auto-refresh (30s cache)", value=True)

# Clear caches if user clicked refresh
if refresh:
    list_latest_parquet_path.clear()
    load_parquet_from_gcs.clear()

latest_path, df = load_latest_features()

if df.empty:
    st.warning("No features parquet found yet. Make sure the ingestor and trainer have run.")
    st.stop()

st.caption(f"Latest features file: `gs://{GCS_BUCKET}/{latest_path}`")
st.write("Rows:", len(df))

# KPIs
col1, col2, col3, col4 = st.columns(4)
col1.metric("Distinct repos", df["repo_name"].nunique())
col2.metric("Windows", df["window_start"].nunique())
col3.metric("Avg events/min", f"{df['total_events'].mean():.2f}")
col4.metric("P95 events/min", f"{df['total_events'].quantile(0.95):.0f}")

# Latest window table
st.subheader("Top active repos (latest window)")
latest_win = df["window_start"].max()
latest_df = df[df["window_start"] == latest_win].sort_values("total_events", ascending=False).head(100)
st.dataframe(latest_df, use_container_width=True)

# Optional small chart for visual pop
with st.expander("📈 Trend: total events per minute (last ~50 windows, top 5 repos)"):
    # pick top 5 by total across all windows
    top5 = (
        df.groupby("repo_name")["total_events"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
        .index.tolist()
    )
    trend = df[df["repo_name"].isin(top5)].copy()
    trend["window_start"] = pd.to_datetime(trend["window_start"])
    trend = trend.sort_values(["repo_name", "window_start"]).tail(50 * len(top5))
    st.line_chart(
        data=trend.pivot_table(index="window_start", columns="repo_name", values="total_events", aggfunc="sum")
    )

# Scoring
st.subheader("Score anomalies")
choices = latest_df["repo_name"].tolist()
preselect = choices[:10] if len(choices) > 0 else []
to_score = st.multiselect("Choose repos to score", choices, default=preselect)

def call_score_row(row) -> dict:
    payload = {
        "repo_name": row["repo_name"],
        "total_events": float(row["total_events"]),
        "push_events": float(row["push_events"]),
        "pr_events": float(row["pr_events"]),
        "unique_users": float(row["unique_users"]),
        "avg_payload_size": float(row["avg_payload_size"]),
    }
    r = requests.post(f"{MODEL_API_URL}/score", json=payload, timeout=15)
    r.raise_for_status()
    return r.json()

if st.button("Score selected"):
    results = []
    for repo in to_score:
        row = latest_df[latest_df["repo_name"] == repo].iloc[0]
        try:
            res = call_score_row(row)
            results.append({
                "repo_name": repo,
                "anomaly": res.get("anomaly"),
                "score": res.get("score"),
                "threshold": res.get("threshold"),
                "total_events": row["total_events"],
                "window_start": str(row["window_start"]),
            })
        except Exception as e:
            results.append({"repo_name": repo, "error": str(e)})
    out = pd.DataFrame(results)
    if "anomaly" in out.columns:
        out = out.sort_values(["anomaly", "score"], ascending=[False, True])
    st.dataframe(out, use_container_width=True)

# Footnote
st.caption("Tip: Click Refresh in the sidebar after re-running the trainer to see the latest window.")
