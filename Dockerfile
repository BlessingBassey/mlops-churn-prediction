# Image for the churn-mlops training job and inference API.
FROM python:3.12-slim

# Pinned uv version for reproducible builds
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /bin/uv

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Run as a non-root user
RUN useradd --create-home --uid 1000 app

# Install third-party dependencies first (cached unless the lock file changes)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Application code, config, entry-point scripts and the small raw dataset
COPY src ./src
COPY config ./config
COPY scripts ./scripts
COPY data/01_raw ./data/01_raw

# Install the project itself (editable, so it points at /app/src)
RUN uv sync --frozen --no-dev

# Writable directories for models, MLflow (database + artifacts) and pipeline
# outputs. Docker Compose mounts named volumes here, which inherit this ownership.
RUN mkdir -p models mlruns data/02_interim data/03_processed data/04_predictions \
    && chown -R app:app models mlruns data

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# Default command: serve the inference API
CMD ["uvicorn", "churn_mlops.api:app", "--host", "0.0.0.0", "--port", "8000"]
