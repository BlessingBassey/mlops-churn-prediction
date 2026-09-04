"""Thin entry point: check for feature drift in production traffic.

    uv run scripts/check_drift.py

Compares the feature distribution the model was trained on (saved by
train.py to monitoring.reference_path) against the features logged from
real /predict requests (monitoring.production_log_path in the API).

Exit codes (useful for Airflow / CI to act on):
    0 = ran successfully, no drift detected (or not enough data yet to check)
    1 = ran successfully, drift WAS detected in one or more features
    2 = could not run the check (missing reference or config)
"""

from pathlib import Path

import pandas as pd
import yaml

from my_ml_project.features import FEATURE_COLUMNS
from my_ml_project.monitoring import (
    compute_feature_drift,
    drift_report_to_dataframe,
    summarize_drift,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main() -> int:
    config = load_config()
    monitoring_config = config.get("monitoring", {})

    reference_path = monitoring_config.get("reference_path")
    production_log_path = monitoring_config.get("production_log_path")
    p_value_threshold = monitoring_config.get("p_value_threshold", 0.05)
    min_production_rows = monitoring_config.get("min_production_rows", 30)

    if not reference_path or not production_log_path:
        print("monitoring.reference_path / production_log_path not configured.")
        return 2

    reference_path = Path(reference_path)
    production_log_path = Path(production_log_path)

    if not reference_path.exists():
        print(
            f"No reference distribution found at {reference_path}. "
            "Run `uv run scripts/train.py` at least once first."
        )
        return 2

    if not production_log_path.exists():
        print(
            f"No production log found yet at {production_log_path}. "
            "Nothing to check — the API writes to this file as real "
            "prediction requests come in."
        )
        return 0

    reference = pd.read_csv(reference_path)
    current = pd.read_csv(production_log_path)

    if len(current) < min_production_rows:
        print(
            f"Only {len(current)} production rows logged so far "
            f"(need {min_production_rows}) — skipping drift check for now."
        )
        return 0

    results = compute_feature_drift(
        reference=reference,
        current=current,
        feature_columns=FEATURE_COLUMNS,
        p_value_threshold=p_value_threshold,
    )

    summary = summarize_drift(results)

    print(drift_report_to_dataframe(results).to_string(index=False))
    print()

    if summary["drift_detected"]:
        print(
            f"DRIFT DETECTED in {summary['n_features_drifted']}/"
            f"{summary['n_features_checked']} features: "
            f"{summary['drifted_features']}"
        )
        return 1

    print(
        f"No drift detected across {summary['n_features_checked']} features."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
