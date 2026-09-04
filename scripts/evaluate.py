"""Thin entry point: score the raw dataset with the saved model.

    uv run scripts/evaluate.py

Like scripts/train.py, this just wires things together. The prediction
logic lives in src/my_ml_project/ so it stays testable.
"""

from pathlib import Path

import pandas as pd

from my_ml_project.predict import predict


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"

RAW_DATA_PATH = PROJECT_ROOT / "data" / "01_raw" / "churn.csv"

PREDICTION_PATH = (
    PROJECT_ROOT
    / "data"
    / "04_predictions"
    / "predictions.csv"
)

if __name__ == "__main__":
    df = pd.read_csv(RAW_DATA_PATH)

    results = predict(
        input_data=df,
        model_uri=MODEL_PATH,
    )

    PREDICTION_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        PREDICTION_PATH,
        index=False,
    )

    print(
        f"Predictions saved to {PREDICTION_PATH}"
    )