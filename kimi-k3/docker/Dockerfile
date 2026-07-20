# Multi-stage build for the AutoML inference server.
# Build:  docker build -f docker/Dockerfile -t automl:latest .
# Run:    docker run -p 8000:8000 -v $(pwd)/models:/app/models:ro automl:latest

FROM python:3.12-slim AS builder
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1

# build tools for any source-built wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
RUN pip install --prefix=/install .

# ---------------------------------------------------------------------------
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    AUTOML_MODEL_PATH=/app/models/best_model.joblib

# libgomp needed at runtime by LightGBM/XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home appuser

COPY --from=builder /install /usr/local

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request,sys; \
        sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

# Models are mounted, not baked in: -v $(pwd)/models:/app/models:ro
CMD ["uvicorn", "automl.api.server:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000"]
