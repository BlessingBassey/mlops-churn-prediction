"""
Airflow DAG for scheduled data drift monitoring.

Runs independently of the training pipeline, on its own schedule, and checks
whether real production traffic (logged by the FastAPI service) has drifted
away from the distribution the current model was trained on.

    Load reference distribution (from training)
                ↓
    Load logged production requests
                ↓
    Run per-feature KS-test drift check
                ↓
    Alert / fail the task if drift is detected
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

DRIFT_SCRIPT = PROJECT_ROOT / "scripts" / "check_drift.py"


# ============================================================================
# TASK FUNCTION
# ============================================================================

def run_drift_check() -> None:
    """Execute the drift-check script and fail the task if drift is found.

    scripts/check_drift.py returns 1 specifically when drift IS detected
    (as opposed to 2, which means the check itself couldn't run). Raising
    here on exit code 1 makes a drifted feature show up as a failed Airflow
    task, so it can be wired into Airflow's normal alerting (email/Slack on
    failure) rather than silently passing.
    """

    if not DRIFT_SCRIPT.exists():
        raise FileNotFoundError(f"Drift check script not found: {DRIFT_SCRIPT}")

    src_path = PROJECT_ROOT / "src"

    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    import runpy

    try:
        runpy.run_path(str(DRIFT_SCRIPT), run_name="__main__")
    except SystemExit as exc:
        exit_code = exc.code or 0

        if exit_code == 1:
            raise RuntimeError(
                "Data drift detected in production traffic — see task logs "
                "for the per-feature report."
            ) from exc

        if exit_code not in (0,):
            raise RuntimeError(
                f"Drift check could not run (exit code {exit_code}) — see "
                "task logs."
            ) from exc


# ============================================================================
# DAG
# ============================================================================

with DAG(
    dag_id="customer_churn_drift_monitoring",
    description="Scheduled check for feature drift in production traffic",
    start_date=datetime(2026, 8, 1, tzinfo=UTC),
    schedule="@daily",
    catchup=False,
    tags=[
        "mlops",
        "monitoring",
        "data-drift",
        "customer-churn",
    ],
) as dag:

    check_drift = PythonOperator(
        task_id="check_feature_drift",
        python_callable=run_drift_check,
    )


__all__ = [
    "dag",
]
