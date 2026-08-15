from fastapi.testclient import TestClient

from my_ml_project.api import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert "model_uri" in data


def test_prediction_endpoint():
    payload = {
        "age": 35,
        "tenure": 24,
        "monthly_charges": 75.5,
        "total_charges": 1812,
        "support_calls": 3,
        "contract_length": 12,
        "usage_score": 0.72,
        "payment_delay": 2,
    }

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert "prediction" in data
    assert "churn_probability" in data

    assert data["prediction"] in [0, 1]
    assert 0.0 <= data["churn_probability"] <= 1.0


def test_prediction_rejects_missing_fields():
    payload = {
        "age": 35,
        "tenure": 24,
    }

    response = client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 422