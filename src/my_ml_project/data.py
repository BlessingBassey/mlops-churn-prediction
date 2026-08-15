# """Data loading and cleaning.

# `load_data` should read from your raw source (a file in data/01_raw/, a
# database, an API) and return a clean DataFrame. Implement it for your project.
# """

# from __future__ import annotations

# import pandas as pd


# def load_data() -> pd.DataFrame:
#     """Load and return your raw, cleaned dataset."""
#     # TODO: read from data/01_raw/ (or your source) and return a DataFrame.
#     raise NotImplementedError("Implement load_data() for your project.")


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