# =============================================================================
# MLForge — Multi-stage Dockerfile
# Stage 1: builder — install dependencies and build the package
# Stage 2: runtime — slim image with only runtime deps + built package
# =============================================================================

FROM python:3.11-slim AS builder

WORKDIR /build

# System deps for building (gcc for compiling C extensions in lightgbm/xgboost)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy only dependency files first for better layer caching
COPY pyproject.toml requirements.txt ./
COPY src/ ./src/

# Install the package (editable not needed in container; install as wheel)
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir .

# =============================================================================
# Runtime stage
# =============================================================================

FROM python:3.11-slim AS runtime

LABEL maintainer="MLForge Contributors"
LABEL description="MLForge — Production-ready ML automation framework"

WORKDIR /app

# Runtime system deps (libgomp for xgboost/lightgbm OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed site-packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application source (for configs, serving app module path)
COPY src/ ./src/
COPY configs/ ./configs/
COPY pyproject.toml ./

# Create directories for models, data, reports
RUN mkdir -p /app/models /app/data /app/reports /app/logs /app/mlruns

# Environment variables
ENV MLFORGE_MODEL_DIR=/app/models
ENV MLFORGE_REPORT_DIR=/app/reports
ENV PYTHONPATH=/app/src
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Expose FastAPI serving port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command: serve the API
CMD ["uvicorn", "mlforge.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
