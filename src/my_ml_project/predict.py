"""Prediction and model loading logic."""

import logging
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from my_ml_project.features import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


def load_model(model_uri: str | Path):
    """Load a model from MLflow or a local joblib file."""

    model_uri = str(model_uri)

    # --------------------------------------------------
    # MLflow model
    # --------------------------------------------------

    if model_uri.startswith(
        (
            "models:/",
            "runs:/",
            "mlflow-artifacts:/",
        )
    ):
        logger.info(
            "Loading model from MLflow: %s",
            model_uri,
        )

        model = mlflow.sklearn.load_model(model_uri)

        logger.info("MLflow model loaded successfully")

        return model

    # --------------------------------------------------
    # Local model
    # --------------------------------------------------

    model_path = Path(model_uri)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    logger.info(
        "Loading local model: %s",
        model_path,
    )

    model = joblib.load(model_path)

    logger.info("Local model loaded successfully")

    return model


def predict(
    model_uri: str | Path,
    input_data: pd.DataFrame,
) -> pd.DataFrame:
    """Generate predictions from raw feature data."""

    missing_columns = set(FEATURE_COLUMNS) - set(input_data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing_columns)}"
        )

    model = load_model(model_uri)

    features = input_data[FEATURE_COLUMNS]

    predictions = model.predict(features)

    probabilities = model.predict_proba(features)[:, 1]

    result = input_data.copy()

    result["prediction"] = predictions
    result["churn_probability"] = probabilities

    return result