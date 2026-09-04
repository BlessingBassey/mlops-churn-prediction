import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from my_ml_project.data import load_data
from my_ml_project.features import FEATURE_COLUMNS, build_preprocessor
from my_ml_project.predict import predict


TEST_DATA = "tests/fixtures/churn_sample.csv"


def test_data_can_be_loaded():
    df = load_data(TEST_DATA)

    assert not df.empty
    assert "churn" in df.columns


def test_feature_columns_exist():
    df = pd.read_csv(TEST_DATA)

    for column in FEATURE_COLUMNS:
        assert column in df.columns


def test_preprocessor_can_be_built():
    preprocessor = build_preprocessor()

    assert preprocessor is not None


def test_missing_dataset_raises_error():
    with pytest.raises(FileNotFoundError):
        load_data("tests/fixtures/does_not_exist.csv")


def test_prediction_output():
    df = pd.read_csv(TEST_DATA).head(10)

    mock_model = MagicMock()
    mock_model.predict.return_value = [0] * 10
    mock_model.predict_proba.return_value = np.array([
        [0.8, 0.2],
        [0.7, 0.3],
        [0.6, 0.4],
        [0.8, 0.2],
        [0.3, 0.7],
        [0.75, 0.25],
        [0.4, 0.6],
        [0.85, 0.15],
        [0.45, 0.55],
        [0.35, 0.65],
    ])

    with patch(
        "my_ml_project.predict.load_model",
        return_value=mock_model,
    ):
        result = predict(
            input_data=df,
            model_uri="models/churn_pipeline.joblib",
        )

    assert len(result) == 10
    assert "prediction" in result.columns
    assert "churn_probability" in result.columns
    assert result["prediction"].isin([0, 1]).all()
    assert result["churn_probability"].between(0.0, 1.0).all()