import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import yaml
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from my_ml_project.data import load_data
from my_ml_project.features import FEATURE_COLUMNS, build_preprocessor
from my_ml_project.logging_config import configure_logging

logger = logging.getLogger(__name__)


def load_config(config_path: str | Path) -> dict:
    """Load YAML configuration."""
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def train_model(
    config_path: str | Path = "config/config.yaml",
) -> dict:
    """Train, evaluate, save, and register the churn model."""

    configure_logging()

    config = load_config(config_path)

    # --------------------------------------------------
    # MLflow configuration
    # --------------------------------------------------

    mlflow_config = config["mlflow"]

    mlflow.set_tracking_uri(
        mlflow_config["tracking_uri"]
    )

    mlflow.set_experiment(
        mlflow_config["experiment_name"]
    )

    logger.info(
        "MLflow tracking URI: %s",
        mlflow.get_tracking_uri(),
    )

    logger.info(
        "MLflow experiment: %s",
        mlflow_config["experiment_name"],
    )

    # --------------------------------------------------
    # Configuration
    # --------------------------------------------------

    raw_path = config["data"]["raw_path"]

    model_path = Path(
        config["model"]["path"]
    )

    model_name = config["model"]["name"]

    random_state = config["training"]["random_state"]
    test_size = config["training"]["test_size"]
    validation_size = config["training"]["validation_size"]

    model_config = config["training"]["model"]

    # --------------------------------------------------
    # Load data
    # --------------------------------------------------

    logger.info(
        "Loading data from %s",
        raw_path,
    )

    df = load_data(raw_path)

    X = df[FEATURE_COLUMNS]
    y = df["churn"]

    # --------------------------------------------------
    # Train / validation / test split
    # --------------------------------------------------

    X_train_val, X_test, y_train_val, y_test = (
        train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
    )

    validation_fraction = (
        validation_size
        / (1 - test_size)
    )

    X_train, X_val, y_train, y_val = (
        train_test_split(
            X_train_val,
            y_train_val,
            test_size=validation_fraction,
            random_state=random_state,
            stratify=y_train_val,
        )
    )

    logger.info(
        "Dataset split: train=%d, validation=%d, test=%d",
        len(X_train),
        len(X_val),
        len(X_test),
    )

    # --------------------------------------------------
    # Build model pipeline
    # --------------------------------------------------

    classifier = RandomForestClassifier(
        n_estimators=model_config["n_estimators"],
        max_depth=model_config["max_depth"],
        random_state=model_config["random_state"],
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "classifier",
                classifier,
            ),
        ]
    )

    # --------------------------------------------------
    # Start MLflow run
    # --------------------------------------------------

    with mlflow.start_run() as run:

        logger.info(
            "MLflow run ID: %s",
            run.info.run_id,
        )

        logger.info("Training model...")

        pipeline.fit(
            X_train,
            y_train,
        )

        # --------------------------------------------------
        # Validation
        # --------------------------------------------------

        val_predictions = pipeline.predict(X_val)

        val_probabilities = (
            pipeline.predict_proba(X_val)[:, 1]
        )

        validation_accuracy = accuracy_score(
            y_val,
            val_predictions,
        )

        validation_auc = roc_auc_score(
            y_val,
            val_probabilities,
        )

        # --------------------------------------------------
        # Test
        # --------------------------------------------------

        test_predictions = pipeline.predict(X_test)

        test_probabilities = (
            pipeline.predict_proba(X_test)[:, 1]
        )

        test_accuracy = accuracy_score(
            y_test,
            test_predictions,
        )

        test_auc = roc_auc_score(
            y_test,
            test_probabilities,
        )

        # --------------------------------------------------
        # Log parameters
        # --------------------------------------------------

        mlflow.log_params(
            {
                "test_size": test_size,
                "validation_size": validation_size,
                "random_state": random_state,
                "n_estimators": model_config[
                    "n_estimators"
                ],
                "max_depth": model_config[
                    "max_depth"
                ],
                "model_random_state": model_config[
                    "random_state"
                ],
            }
        )

        # --------------------------------------------------
        # Log metrics
        # --------------------------------------------------

        mlflow.log_metrics(
            {
                "validation_accuracy": validation_accuracy,
                "validation_auc": validation_auc,
                "test_accuracy": test_accuracy,
                "test_auc": test_auc,
            }
        )

        # --------------------------------------------------
        # Log useful metadata
        # --------------------------------------------------

        mlflow.set_tags(
            {
                "model_name": model_name,
                "model_type": "RandomForestClassifier",
            }
        )

        # --------------------------------------------------
        # Model signature
        # --------------------------------------------------

        signature = infer_signature(
            X_train,
            pipeline.predict(X_train),
        )

        # --------------------------------------------------
        # Log model + register model
        # --------------------------------------------------

        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="churn_pipeline",
            signature=signature,
            registered_model_name=model_name,
            serialization_format="cloudpickle",

        )

        logger.info(
            "Model registered in MLflow: %s",
            model_name,
        )

        logger.info(
            "MLflow model URI: %s",
            model_info.model_uri,
        )

        # --------------------------------------------------
        # Save local copy
        # --------------------------------------------------

        model_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        joblib.dump(
            pipeline,
            model_path,
        )

        logger.info(
            "Local model saved to %s",
            model_path,
        )

        # --------------------------------------------------
        # Metadata
        # --------------------------------------------------

        metadata = {
            "model_name": model_name,
            "model_type": "RandomForestClassifier",
            "trained_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "mlflow_run_id": run.info.run_id,
            "mlflow_model_uri": model_info.model_uri,
            "validation_accuracy": float(
                validation_accuracy
            ),
            "validation_auc": float(
                validation_auc
            ),
            "test_accuracy": float(
                test_accuracy
            ),
            "test_auc": float(
                test_auc
            ),
        }

        metadata_path = (
            model_path.parent
            / "model_metadata.yaml"
        )

        with metadata_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            yaml.safe_dump(
                metadata,
                file,
                sort_keys=False,
            )

        logger.info(
            "Model metadata saved to %s",
            metadata_path,
        )

    return {
        "validation_accuracy": validation_accuracy,
        "validation_auc": validation_auc,
        "test_accuracy": test_accuracy,
        "test_auc": test_auc,
        "model_path": str(model_path),
        "run_id": run.info.run_id,
        "model_uri": model_info.model_uri,
    }