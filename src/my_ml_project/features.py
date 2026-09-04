"""Feature engineering for the churn model."""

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