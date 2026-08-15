# """Example test. Because your logic lives in importable functions (not notebook
# cells), it's testable without opening a notebook. Replace this with real tests
# of your features and training as you build them out.
# """

# import my_ml_project


# def test_package_imports():
#     assert my_ml_project.__version__


import pandas as pd
import pytest

from my_ml_project.data import load_data
from my_ml_project.features import FEATURE_COLUMNS, build_preprocessor
from my_ml_project.predict import predict


def test_data_can_be_loaded():
    df = load_data("data/01_raw/churn.csv")

    assert not df.empty
    assert "churn" in df.columns


def test_feature_columns_exist():
    df = pd.read_csv("data/01_raw/churn.csv")

    for column in FEATURE_COLUMNS:
        assert column in df.columns


def test_preprocessor_can_be_built():
    preprocessor = build_preprocessor()

    assert preprocessor is not None


def test_missing_dataset_raises_error():
    with pytest.raises(FileNotFoundError):
        load_data("data/01_raw/does_not_exist.csv")


def test_prediction_output():
    df = pd.read_csv("data/01_raw/churn.csv").head(10)

    result = predict(
        "models/churn_pipeline.joblib",
        df,
    )

    assert len(result) == 10
    assert "prediction" in result.columns
    assert "churn_probability" in result.columns