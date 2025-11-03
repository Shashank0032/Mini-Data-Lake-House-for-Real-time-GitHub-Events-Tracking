# ingest/Dockerfile
FROM python:3.10-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
# default: HTTP server; for loop mode, set LOOP_SECONDS>0
CMD ["python", "app.py"]
