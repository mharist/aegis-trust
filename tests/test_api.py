# tests/test_api.py
from fastapi.testclient import TestClient

from src.main import app

# Initialize the test client pointing to your FastAPI application instance
client = TestClient(app)

_VALID_PAYLOAD = {
    "claim_text": "Massachusetts reported that thousands of vaccinated individuals still contracted COVID-19.",
    "clip_visual_score": 0.85,
    "roberta_fake_text_prob": 0.12,
    "text_length": 120,
    "title_word_count": 12,
}


def test_verify_endpoint_success():
    """
    Test that a well-formed payload returns a 200 OK status
    and contains all required flat response fields.
    """
    response = client.post("/api/verify", json=_VALID_PAYLOAD)

    assert response.status_code == 200
    data = response.json()

    # Required top-level fields
    assert "is_deepfake" in data
    assert isinstance(data["is_deepfake"], bool)

    assert "confidence" in data
    assert 0.0 <= data["confidence"] <= 1.0

    assert "verdict_label" in data
    assert isinstance(data["verdict_label"], str)

    assert "rag_truth_score" in data
    assert 0.0 <= data["rag_truth_score"] <= 1.0

    assert "rag_evidence" in data
    assert isinstance(data["rag_evidence"], str)

    assert "retrieved_sources" in data
    assert isinstance(data["retrieved_sources"], list)


def test_verify_endpoint_invalid_payload():
    """
    Test that the API rejects missing required parameters (e.g., missing clip_visual_score)
    with a 422 Unprocessable Entity error.
    """
    incomplete_payload = {
        "claim_text": "Missing numerical features test.",
        "roberta_fake_text_prob": 0.50,
    }

    response = client.post("/api/verify", json=incomplete_payload)
    assert response.status_code == 422  # FastAPI validation error


def test_verify_endpoint_wrong_data_types():
    """
    Test that sending a string where a float is expected triggers a validation failure.
    """
    bad_type_payload = {
        "claim_text": "Type mismatch test.",
        "clip_visual_score": "this should be a float, not a string",
        "roberta_fake_text_prob": 0.0,
        "text_length": 50,
        "title_word_count": 5,
    }

    response = client.post("/api/verify", json=bad_type_payload)
    assert response.status_code == 422


def test_health_endpoint():
    """Test that the /health liveness probe returns 200 OK."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "X-Request-ID" in response.headers


def test_api_key_auth_enforced_when_configured(monkeypatch):
    """Test that X-API-Key is required when API_SECRET_KEY is set."""
    from src.core.config import settings

    monkeypatch.setattr(settings, "API_SECRET_KEY", "super-secret-key")

    unauthorized = client.post("/api/verify", json=_VALID_PAYLOAD)
    assert unauthorized.status_code == 401

    wrong_key = client.post(
        "/api/verify",
        json=_VALID_PAYLOAD,
        headers={"X-API-Key": "wrong-key"},
    )
    assert wrong_key.status_code == 401

    authorized = client.post(
        "/api/verify",
        json=_VALID_PAYLOAD,
        headers={"X-API-Key": "super-secret-key"},
    )
    assert authorized.status_code == 200


def test_verify_batch_endpoint_success():
    """Test that /api/verify/batch processes multiple claims and returns ordered results."""
    response = client.post(
        "/api/verify/batch",
        json={"items": [_VALID_PAYLOAD, _VALID_PAYLOAD]},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 2
    assert len(data["results"]) == 2


def test_verify_batch_endpoint_empty_list():
    """Test that /api/verify/batch rejects an empty items list with 422."""
    response = client.post("/api/verify/batch", json={"items": []})
    assert response.status_code == 422


def test_metrics_endpoint():
    """Test that /metrics returns Prometheus-formatted counters."""
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "aegistrust_requests_total" in response.text
    assert "aegistrust_verifications_total" in response.text
