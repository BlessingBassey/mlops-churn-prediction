"""FastAPI application for churn prediction."""

import logging
import time
from pathlib import Path

import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from my_ml_project.mlflow_utils import set_tracking_uri_from_config
from my_ml_project.predict import load_model, predict

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def load_config(config_path: str | Path = "config/config.yaml") -> dict:
    """Load application configuration."""

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


config = load_config()

set_tracking_uri_from_config(config["mlflow"])

MODEL_URI = config["mlflow"]["model_uri"]

_monitoring_config = config.get("monitoring", {})
_PRODUCTION_LOG_PATH = _monitoring_config.get("production_log_path")


def _log_production_input(input_data: pd.DataFrame) -> None:
    """Append this request's input features to the production log.

    Best-effort: a logging failure should never break a prediction response,
    so failures here are caught and logged rather than raised. This log is
    what scripts/check_drift.py later compares against the training
    reference distribution.
    """

    if not _PRODUCTION_LOG_PATH:
        return

    try:
        log_path = Path(_PRODUCTION_LOG_PATH)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        write_header = not log_path.exists()

        input_data.to_csv(
            log_path,
            mode="a",
            header=write_header,
            index=False,
        )
    except Exception:
        logger.exception("Failed to log production input for drift monitoring")


# Loaded once (on the first prediction request) and cached here for every
# request after that, instead of being reloaded from MLflow/disk on every
# call. Deliberately *not* loaded at import time / app startup: a fresh
# checkout (or CI) has no model artifact yet, so eager loading would make the
# app fail to even start before a model exists.
_MODEL = None


def get_model():
    """Return the cached model, loading it on first use."""

    global _MODEL

    if _MODEL is None:
        logger.info("Loading model (first request): %s", MODEL_URI)
        _MODEL = load_model(MODEL_URI)
        logger.info("Model loaded and cached in memory")

    return _MODEL


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Production-style ML inference API using MLflow.",
    version="1.0.0",
)


class CustomerInput(BaseModel):
    """Input schema for one customer."""

    age: float
    tenure: float
    monthly_charges: float
    total_charges: float
    support_calls: float
    contract_length: float
    usage_score: float
    payment_delay: float


class PredictionResponse(BaseModel):
    """Prediction response schema."""

    prediction: int
    churn_probability: float


@app.get("/health")
def health_check() -> dict:
    """Health check endpoint."""

    return {
        "status": "healthy",
        "model_uri": MODEL_URI,
        "model_loaded": _MODEL is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_customer(
    customer: CustomerInput,
) -> PredictionResponse:
    """Generate a churn prediction."""

    start_time = time.perf_counter()

    try:
        input_data = pd.DataFrame(
            [customer.model_dump()]
        )

        result = predict(
            input_data=input_data,
            model=get_model(),
        )

        _log_production_input(input_data)

        prediction = int(
            result.iloc[0]["prediction"]
        )

        churn_probability = float(
            result.iloc[0]["churn_probability"]
        )

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.info(
            "Prediction completed | model=%s | prediction=%d | "
            "churn_probability=%.4f | latency_ms=%.2f",
            MODEL_URI,
            prediction,
            churn_probability,
            latency_ms,
        )

        return PredictionResponse(
            prediction=prediction,
            churn_probability=churn_probability,
        )

    except Exception as exc:
        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.exception(
            "Prediction failed | latency_ms=%.2f",
            latency_ms,
        )

        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from exc