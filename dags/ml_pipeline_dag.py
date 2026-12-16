"""
Airflow DAG for the customer churn MLOps pipeline.

Airflow orchestrates the complete workflow:

    Data validation
          ↓
    Model training
          ↓
    MLflow registration
          ↓
    Model evaluation
          ↓
    Model ready for FastAPI
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

# ============================================================================
# PROJECT PATH
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PIPELINE_SCRIPT = PROJECT_ROOT / "ml_training_pipeline.py"


# ============================================================================
# PIPELINE FUNCTION
# ============================================================================

def run_ml_pipeline() -> None:
    """Execute the project's end-to-end ML pipeline."""

    if not PIPELINE_SCRIPT.exists():
        raise FileNotFoundError(
            f"Pipeline script not found: {PIPELINE_SCRIPT}"
        )

    # Make src/churn_mlops importable.
    src_path = PROJECT_ROOT / "src"

    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    # Execute the existing orchestration pipeline.
    import runpy

    runpy.run_path(
        str(PIPELINE_SCRIPT),
        run_name="__main__",
    )


# ============================================================================
# DAG
# ============================================================================

with DAG(
    dag_id="customer_churn_ml_pipeline",
    description=(
        "End-to-end customer churn MLOps pipeline "
        "using Airflow, MLflow and FastAPI"
    ),
    start_date=datetime(2026, 8, 1, tzinfo=UTC),
    schedule=None,
    catchup=False,
    tags=[
        "mlops",
        "machine-learning",
        "customer-churn",
        "mlflow",
    ],
) as dag:

    train_and_evaluate = PythonOperator(
        task_id="train_and_evaluate_model",
        python_callable=run_ml_pipeline,
    )


__all__ = [
    "dag",
]