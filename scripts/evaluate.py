# """Thin entry point: evaluate the saved model.

#     uv run scripts/evaluate.py

# Like scripts/train.py, this just wires things together. The metric logic would
# live in src/my_ml_project/ so it stays testable.
# """

# from __future__ import annotations

# from pathlib import Path

# import joblib

# from my_ml_project.data import load_data
# from my_ml_project.features import build_features
# from my_ml_project.predict import predict

# MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.pkl"


# def main() -> None:
#     if not MODEL_PATH.exists():
#         raise SystemExit("No model found. Run `uv run scripts/train.py` first.")

#     model = joblib.load(MODEL_PATH)
#     df = load_data()
#     X, y = build_features(df)
#     preds = predict(model, X)

#     # TODO: compare preds to y and print the metrics you care about.
#     print(f"Scored {len(preds)} rows against {len(y)} labels.")


# if __name__ == "__main__":
#     main()


from pathlib import Path

import pandas as pd

from my_ml_project.predict import predict


MODEL_PATH = "models/churn_pipeline.joblib"
RAW_DATA_PATH = "data/01_raw/churn.csv"
PREDICTION_PATH = Path(
    "data/04_predictions/predictions.csv"
)


if __name__ == "__main__":
    df = pd.read_csv(RAW_DATA_PATH)

    results = predict(
        MODEL_PATH,
        df,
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