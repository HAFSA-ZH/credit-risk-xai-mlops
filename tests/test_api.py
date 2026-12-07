
import pytest
from fastapi.testclient import TestClient
from app import app


@pytest.fixture(scope="module")
def client():
    # Demarre FastAPI et charge le modele via le lifespan
    with TestClient(app) as test_client:
        yield test_client


def test_home(client):
    response = client.get("/")
    assert response.status_code == 200


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200


def test_model_info(client):
    response = client.get("/model-info")
    assert response.status_code == 200


def test_sample(client):
    response = client.get("/sample")
    assert response.status_code == 200
