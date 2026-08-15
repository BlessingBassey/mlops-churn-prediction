# Use a lightweight Python runtime
FROM python:3.12-slim

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

# Application directory
WORKDIR /app

# Copy dependency files first for better Docker layer caching
COPY pyproject.toml uv.lock ./

# Install production dependencies
RUN uv sync --frozen --no-dev

# Copy application source and configuration
COPY src ./src
COPY config ./config

# Create directories needed by the application
RUN mkdir -p models data/01_raw data/04_predictions

# The FastAPI application listens on port 8000
EXPOSE 8000

# Start the inference API
CMD ["uv", "run", "uvicorn", "my_ml_project.api:app", "--host", "0.0.0.0", "--port", "8000"]