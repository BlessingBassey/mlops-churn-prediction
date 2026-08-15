# """Feature engineering.

# Keep feature logic here as plain, testable functions, so your notebook and your
# training script share one source of truth. Add features one small function at a
# time, and test each one in tests/.
# """

# from __future__ import annotations

# import pandas as pd


# def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
#     """Turn a raw DataFrame into a feature matrix X and a target y."""
#     # TODO: build your features and split off the target column.
#     raise NotImplementedError("Implement build_features() for your project.")

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "age",
    "tenure",
    "monthly_charges",
    "total_charges",
    "support_calls",
    "contract_length",
    "usage_score",
    "payment_delay",
]


def build_preprocessor() -> ColumnTransformer:
    """Build the reusable feature preprocessing pipeline."""

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                FEATURE_COLUMNS,
            )
        ]
    )

    return preprocessor