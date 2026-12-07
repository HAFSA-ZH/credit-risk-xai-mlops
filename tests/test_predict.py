
import math
import pytest
from fastapi.testclient import TestClient
from app import app


SAMPLE_CLIENT = {
    "checking_account": "A11",
    "duration_months": 6,
    "credit_history": "A34",
    "purpose": "A43",
    "credit_amount": 1169,
    "savings": "A65",
    "employment": "A75",
    "installment_rate": 4,
    "personal_status": "A93",
    "other_debtors": "A101",
    "residence_since": 4,
    "property": "A121",
    "age": 67,
    "other_plans": "A143",
    "housing": "A152",
    "existing_credits": 2,
    "job": "A173",
    "people_liable": 1,
    "telephone": "A192",
    "foreign_worker": "A201"
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def prediction_response(client):
    response = client.post("/predict", json=SAMPLE_CLIENT)

    assert response.status_code == 200, (
        f"Erreur API : {response.status_code} - {response.text}"
    )

    return response.json()


def test_predict_returns_valid_prediction(prediction_response):
    result = prediction_response

    # Verifier la classe predite
    assert result["prediction"] in [0, 1]

    # Verifier la probabilite de defaut
    probability = result["estimated_default_probability"]
    assert 0 <= probability <= 1

    # Verifier le seuil de decision
    threshold = result["decision_threshold"]
    assert 0 <= threshold <= 1

    # Verifier la coherence prediction / seuil
    assert result["prediction"] == int(probability >= threshold)

    # Verifier le niveau de risque
    assert result["risk"] in ["Low risk", "High risk"]

    # Verifier le modele utilise
    assert result["model"] == "CreditRiskXGBoost"
    assert result["model_version"] == "2"


def test_predict_returns_three_shap_factors(prediction_response):
    result = prediction_response

    factors = result["top_3_factors"]

    # Trois facteurs explicatifs doivent etre retournes
    assert isinstance(factors, list)
    assert len(factors) == 3

    for factor in factors:
        assert "feature" in factor
        assert "shap_value" in factor
        assert "impact" in factor

        assert isinstance(factor["feature"], str)
        assert isinstance(factor["shap_value"], (int, float))
        assert math.isfinite(factor["shap_value"])

        assert factor["impact"] in [
            "increases_default_score",
            "decreases_default_score"
        ]


def test_predict_rejects_missing_field(client):
    invalid_client = SAMPLE_CLIENT.copy()

    # Supprimer volontairement une variable obligatoire
    del invalid_client["age"]

    response = client.post("/predict", json=invalid_client)

    assert response.status_code == 422
