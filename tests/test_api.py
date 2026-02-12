"""
SentiScope - Test Suite: API Endpoints
Integration tests for the FastAPI application.
"""

import pytest
from httpx import AsyncClient, ASGITransport
from src.api.main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_root_endpoint():
    """Test root endpoint returns API info."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "SentiScope"
    assert "endpoints" in data


@pytest.mark.anyio
async def test_health_endpoint():
    """Test health check endpoint."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "models_loaded" in data


@pytest.mark.anyio
async def test_analyze_endpoint_validation():
    """Test that empty text is rejected."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/analyze", json={"text": ""})
    assert response.status_code == 422  # Validation error


@pytest.mark.anyio
async def test_analyze_endpoint_missing_text():
    """Test that missing text field is rejected."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/analyze", json={})
    assert response.status_code == 422


@pytest.mark.anyio
async def test_batch_endpoint_validation():
    """Test batch endpoint validation."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Empty texts list
        response = await client.post("/api/v1/batch", json={"texts": []})
    assert response.status_code == 422


@pytest.mark.anyio
async def test_compare_needs_two_entities():
    """Test compare endpoint requires at least 2 entities."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/compare", json={
            "texts": {"only_one": "Some text"}
        })
    assert response.status_code == 400


# ──────────── Integration Tests (require model downloads) ────────────
# These tests download models on first run and may take a few minutes.
# Mark with slow marker to skip in CI if needed.

@pytest.mark.slow
@pytest.mark.anyio
async def test_full_analysis_integration():
    """Full integration test with real models."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=120) as client:
        response = await client.post("/api/v1/analyze", json={
            "text": "This restaurant has amazing food but terrible service!",
            "include_emotions": True,
            "include_sarcasm": True,
            "include_aspects": True,
            "include_explanation": True,
            "domain": "restaurant"
        })

    assert response.status_code == 200
    data = response.json()

    # Verify all components are present
    assert "analysis_id" in data
    assert "sentiment" in data
    assert data["sentiment"]["overall_score"] is not None
    assert data["sentiment"]["star_rating"] >= 1
    assert data["sentiment"]["star_rating"] <= 5

    # Emotions
    assert data["emotions"]["primary_emotion"] is not None
    assert len(data["emotions"]["sentiment_dna"]) > 0

    # Sarcasm
    assert isinstance(data["sarcasm"]["is_sarcastic"], bool)

    # Aspects
    assert data["aspects"]["aspect_count"] >= 1

    # Explainability
    assert len(data["explainability"]["heatmap_data"]) > 0
    assert data["explainability"]["explanation_summary"] is not None


@pytest.mark.slow
@pytest.mark.anyio
async def test_sarcasm_detection_integration():
    """Test that sarcasm is detected in obviously sarcastic text."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=120) as client:
        response = await client.post("/api/v1/analyze", json={
            "text": "Oh great, my flight is delayed 5 hours. What a wonderful airline!",
            "include_sarcasm": True,
            "include_emotions": False,
            "include_aspects": False,
            "include_explanation": False
        })

    assert response.status_code == 200
    data = response.json()
    # The system should detect sarcasm cues (pattern + incongruence)
    assert data["sarcasm"]["sarcasm_score"] > 0.2
