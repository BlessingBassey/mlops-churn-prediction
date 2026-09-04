"""Data loading and cleaning for the churn dataset."""

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "age",
    "tenure",
    "monthly_charges",
    "total_charges",
    "support_calls",
    "contract_length",
    "usage_score",
    "payment_delay",
    "churn",
]


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the raw churn dataset."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    validate_data(df)

    return df


def validate_data(df: pd.DataFrame) -> None:
    """Validate the basic data contract."""

    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df["churn"].isna().any():
        raise ValueError("Target column 'churn' contains missing values.")

    if not set(df["churn"].unique()).issubset({0, 1}):
        raise ValueError("Target column 'churn' must contain only 0 and 1.")