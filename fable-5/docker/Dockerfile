# MLForge inference server image.
# Build from the repository root:
#   docker build -f docker/Dockerfile -t mlforge:latest .
# Run (mount a trained model bundle and point MLFORGE_BUNDLE at it):
#   docker run -p 8000:8000 \
#     -v $(pwd)/models/titanic:/app/models/titanic:ro \
#     -e MLFORGE_BUNDLE=/app/models/titanic/<run_id> \
#     mlforge:latest
FROM python:3.12-slim

# libgomp1 is required by LightGBM/XGBoost at runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt pyproject.toml README.md ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .

# The bundle directory must be mounted at runtime; fail fast with a clear
# message if MLFORGE_BUNDLE is unset (the app returns 503 with guidance).
ENV MLFORGE_BUNDLE=""
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -sf http://localhost:8000/health || exit 1

CMD ["uvicorn", "mlforge.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
