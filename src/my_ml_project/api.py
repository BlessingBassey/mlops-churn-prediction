"""FastAPI application for churn prediction."""

import logging
import time
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from my_ml_project.predict import predict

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

mlflow.set_tracking_uri(
    config["mlflow"]["tracking_uri"]
)

MODEL_URI = config["mlflow"]["model_uri"]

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
            model_uri=MODEL_URI,
            input_data=input_data,
        )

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