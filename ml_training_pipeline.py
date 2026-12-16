"""
End-to-end customer churn MLOps training pipeline.

Pipeline:

    data.py
        ↓
    train.py
        ↓
    MLflow tracking + model registry
        ↓
    churn_pipeline.joblib
        ↓
    evaluate.py
        ↓
    predictions.csv

This module is the orchestration entry point used by Airflow.
The actual data loading, training, and evaluation logic remains
inside the project modules.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import mlflow

from churn_mlops.data import load_data, validate_data

# ============================================================================
# PROJECT PATHS
# ============================================================================

# PROJECT_ROOT = Path(__file__).resolve().parentPath("/opt/airflow/project")

PROJECT_ROOT = Path(__file__).resolve().parent

PIPELINE_SCRIPT = PROJECT_ROOT / "ml_training_pipeline.py"

DATA_PATH = PROJECT_ROOT / "data" / "01_raw" / "churn.csv"

TRAIN_MODULE = PROJECT_ROOT / "src" / "churn_mlops" / "train.py"
EVALUATE_SCRIPT = PROJECT_ROOT / "scripts" / "evaluate.py"

CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"

MLFLOW_DB = PROJECT_ROOT / "mlruns" / "mlflow.db"


# ============================================================================
# MLFLOW CONFIGURATION
# ============================================================================

MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB}"

MLFLOW_EXPERIMENT = "customer-churn"

REGISTERED_MODEL_NAME = "churn_pipeline"

# ============================================================================
# LOGGING
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================================
# ENVIRONMENT
# ============================================================================

def configure_environment() -> None:
    """Configure the environment used by the pipeline."""

    # Make sure src/ is available when scripts are executed through
    # subprocesses or Airflow.
    src_path = PROJECT_ROOT / "src"

    current_python_path = os.environ.get("PYTHONPATH", "")

    if str(src_path) not in current_python_path.split(os.pathsep):
        os.environ["PYTHONPATH"] = (
            f"{src_path}{os.pathsep}{current_python_path}"
            if current_python_path
            else str(src_path)
        )

    # Configure MLflow.
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    logger.info(
        "Project root: %s",
        PROJECT_ROOT,
    )

    logger.info(
        "MLflow tracking URI: %s",
        MLFLOW_TRACKING_URI,
    )


# ============================================================================
# DATA VALIDATION
# ============================================================================

def validate_training_data() -> None:
    """
    Load and validate the raw churn dataset using the project's
    existing data.py implementation.
    """

    logger.info("=" * 70)
    logger.info("STEP 1 — DATA VALIDATION")
    logger.info("=" * 70)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {DATA_PATH}"
        )

    logger.info(
        "Loading dataset: %s",
        DATA_PATH,
    )

    df = load_data(DATA_PATH)

    # Explicit validation as part of the orchestration layer.
    validate_data(df)

    logger.info(
        "Dataset successfully validated."
    )

    logger.info(
        "Rows: %d",
        len(df),
    )

    logger.info(
        "Columns: %d",
        len(df.columns),
    )

    logger.info(
        "Churn distribution:\n%s",
        df["churn"].value_counts().to_string(),
    )


# ============================================================================
# TRAINING
# ============================================================================

def run_training() -> None:
    """
    Run the existing train.py implementation.

    train.py is responsible for:

    - loading the configuration
    - loading the dataset
    - splitting train/validation/test
    - building the preprocessing pipeline
    - training RandomForestClassifier
    - calculating validation/test metrics
    - logging parameters to MLflow
    - logging metrics to MLflow
    - logging the model to MLflow
    - registering churn_pipeline
    - saving churn_pipeline.joblib
    """

    logger.info("=" * 70)
    logger.info("STEP 2 — MODEL TRAINING")
    logger.info("=" * 70)

    if not TRAIN_MODULE.exists():
        raise FileNotFoundError(
            f"Training module not found: {TRAIN_MODULE}"
        )

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_PATH}"
        )

    logger.info(
        "Running training module: %s",
        TRAIN_MODULE,
    )

    # Import the actual training function rather than duplicating
    # the training implementation.
    from churn_mlops.train import train_model

    results = train_model(
        config_path=CONFIG_PATH,
    )

    logger.info(
        "Training completed successfully."
    )

    logger.info(
        "Validation accuracy: %.4f",
        results["validation_accuracy"],
    )

    logger.info(
        "Validation AUC: %.4f",
        results["validation_auc"],
    )

    logger.info(
        "Test accuracy: %.4f",
        results["test_accuracy"],
    )

    logger.info(
        "Test AUC: %.4f",
        results["test_auc"],
    )

    logger.info(
        "MLflow run ID: %s",
        results["run_id"],
    )

    logger.info(
        "MLflow model URI: %s",
        results["model_uri"],
    )


# ============================================================================
# MODEL VALIDATION
# ============================================================================

def verify_model_artifact() -> None:
    """Verify that training produced the deployable model artifact."""

    logger.info("=" * 70)
    logger.info("STEP 3 — VERIFY MODEL ARTIFACT")
    logger.info("=" * 70)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Training completed but the expected model artifact "
            f"was not found:\n{MODEL_PATH}"
        )

    logger.info(
        "Model artifact found: %s",
        MODEL_PATH,
    )

    logger.info(
        "Model size: %.2f KB",
        MODEL_PATH.stat().st_size / 1024,
    )


# ============================================================================
# EVALUATION
# ============================================================================

def run_evaluation() -> None:
    """
    Run scripts/evaluate.py.

    The evaluation script generates:

        data/04_predictions/predictions.csv
    """

    logger.info("=" * 70)
    logger.info("STEP 4 — MODEL EVALUATION")
    logger.info("=" * 70)

    if not EVALUATE_SCRIPT.exists():
        raise FileNotFoundError(
            f"Evaluation script not found: {EVALUATE_SCRIPT}"
        )

    logger.info(
        "Running evaluation: %s",
        EVALUATE_SCRIPT,
    )

    result = subprocess.run(
        [
            sys.executable,
            str(EVALUATE_SCRIPT),
        ],
        cwd=PROJECT_ROOT,
        env=os.environ.copy(),
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Model evaluation failed with "
            f"exit code {result.returncode}"
        )

    prediction_path = (
        PROJECT_ROOT
        / "data"
        / "04_predictions"
        / "predictions.csv"
    )

    if not prediction_path.exists():
        raise FileNotFoundError(
            "Evaluation completed but predictions file "
            f"was not created: {prediction_path}"
        )

    logger.info(
        "Evaluation completed successfully."
    )

    logger.info(
        "Predictions: %s",
        prediction_path,
    )


# ============================================================================
# MLFLOW VERIFICATION
# ============================================================================

def verify_mlflow_registry() -> None:
    """
    Verify that the trained model was registered in MLflow.

    train.py performs the actual registration using:

        registered_model_name=model_name

    This function only verifies that the registration succeeded.
    """

    logger.info("=" * 70)
    logger.info("STEP 5 — VERIFY MLFLOW MODEL REGISTRY")
    logger.info("=" * 70)

    from mlflow.tracking import MlflowClient

    client = MlflowClient(
        tracking_uri=MLFLOW_TRACKING_URI,
    )

    try:
        registered_model = client.get_registered_model(
            REGISTERED_MODEL_NAME
        )

    except Exception as exc:
        raise RuntimeError(
            "MLflow model registration verification failed. "
            f"Registered model '{REGISTERED_MODEL_NAME}' "
            "was not found."
        ) from exc

    logger.info(
        "MLflow registered model found: %s",
        registered_model.name,
    )

    versions = client.search_model_versions(
        f"name='{REGISTERED_MODEL_NAME}'"
    )

    if not versions:
        raise RuntimeError(
            f"Registered model '{REGISTERED_MODEL_NAME}' "
            "exists but has no model versions."
        )

    logger.info(
        "MLflow model versions found: %d",
        len(versions),
    )

    latest_version = max(
        versions,
        key=lambda version: int(version.version),
    )

    logger.info(
        "Latest model version: %s",
        latest_version.version,
    )

    logger.info(
        "Latest model status: %s",
        latest_version.status,
    )


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main() -> None:
    """Run the complete churn MLOps pipeline."""

    logger.info("")
    logger.info("=" * 70)
    logger.info("CUSTOMER CHURN MLOPS PIPELINE")
    logger.info("=" * 70)
    logger.info("")

    configure_environment()

    # ------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------

    validate_training_data()

    # ------------------------------------------------------------
    # 2. Train + MLflow
    # ------------------------------------------------------------

    run_training()

    # ------------------------------------------------------------
    # 3. Verify local deployable artifact
    # ------------------------------------------------------------

    verify_model_artifact()

    # ------------------------------------------------------------
    # 4. Evaluate
    # ------------------------------------------------------------

    run_evaluation()

    # ------------------------------------------------------------
    # 5. Verify MLflow Registry
    # ------------------------------------------------------------

    verify_mlflow_registry()

    logger.info("")
    logger.info("=" * 70)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 70)
    logger.info("")
    logger.info("Data:       %s", DATA_PATH)
    logger.info("Model:      %s", MODEL_PATH)
    logger.info("MLflow DB:  %s", MLFLOW_DB)
    logger.info(
        "MLflow model: %s",
        REGISTERED_MODEL_NAME,
    )
    logger.info("")
    logger.info(
        "The model is now ready for FastAPI inference."
    )
    logger.info("")


if __name__ == "__main__":
    main()