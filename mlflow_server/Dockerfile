# mlflow_server/Dockerfile
FROM python:3.10-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /app
RUN pip install --no-cache-dir mlflow==2.16.0 google-cloud-storage==2.18.2
COPY app.sh .
RUN chmod +x app.sh
EXPOSE 5000
CMD ["./app.sh"]
