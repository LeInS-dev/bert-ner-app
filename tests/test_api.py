"""
Tests for NER API endpoints.
"""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch

from src.api.main import app
from src.api.schemas.ner import NERRequest, NERResponse


class TestAPIEndpoints:
    """Tests for API endpoints."""

    @pytest.fixture
    def client(self):
        """Create test client."""
        return TestClient(app)

    @pytest.fixture
    def mock_ner_response(self):
        """Mock NER model response."""
        return {
            "text": "Barack Obama visited Paris.",
            "entities": [
                {
                    "text": "Barack Obama",
                    "label": "PER",
                    "start": 0,
                    "end": 12,
                    "confidence": 0.998,
                },
                {
                    "text": "Paris",
                    "label": "LOC",
                    "start": 22,
                    "end": 27,
                    "confidence": 0.997,
                },
            ],
            "model": "bert-base",
            "processing_time_ms": 150.5,
        }

    def test_root_endpoint(self, client):
        """Test root endpoint."""
        response = client.get("/")

        assert response.status_code == 200
        data = response.json()
        assert "name" in data or "message" in data

    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        with patch('src.api.routes.ner.get_ner_model') as mock_get_model:
            mock_model = Mock()
            mock_model.get_model_info.return_value = {
                "model_name": "bert-base",
                "device": "cpu",
                "max_length": 512,
                "entity_labels": {},
            }
            mock_get_model.return_value = mock_model

            response = client.get("/api/health")

            assert response.status_code == 200
            data = response.json()
            assert data["status"] in ["healthy", "unhealthy"]
            assert "model_loaded" in data

    def test_models_endpoint(self, client):
        """Test models listing endpoint."""
        with patch('src.api.routes.ner.get_ner_model') as mock_get_model:
            mock_model = Mock()
            mock_model.get_model_info.return_value = {
                "model_name": "bert-base",
                "device": "cpu",
                "max_length": 512,
                "entity_labels": {
                    "PER": "Person",
                    "LOC": "Location",
                },
            }
            mock_model.get_available_models.return_value = {
                "bert-base": "path/to/bert",
            }
            mock_get_model.return_value = mock_model

            response = client.get("/api/models")

            assert response.status_code == 200
            data = response.json()
            assert "available_models" in data
            assert "current_model" in data
            assert "entity_labels" in data

    def test_extract_entities_success(self, client, mock_ner_response):
        """Test successful entity extraction."""
        with patch('src.api.routes.ner.get_ner_model') as mock_get_model:
            mock_model = Mock()
            mock_model.predict.return_value = mock_ner_response
            mock_get_model.return_value = mock_model

            response = client.post(
                "/api/ner/extract",
                json={
                    "text": "Barack Obama visited Paris.",
                    "model": "bert-base",
                }
            )

            assert response.status_code == 200
            data = response.json()
            assert data["text"] == mock_ner_response["text"]
            assert len(data["entities"]) == 2
            assert data["model"] == "bert-base"
            assert "processing_time_ms" in data

    def test_extract_entities_empty_text(self, client):
        """Test entity extraction with empty text."""
        response = client.post(
            "/api/ner/extract",
            json={"text": "", "model": "bert-base"}
        )

        # Should return validation error
        assert response.status_code == 422

    def test_extract_entities_missing_text(self, client):
        """Test entity extraction without text field."""
        response = client.post(
            "/api/ner/extract",
            json={"model": "bert-base"}
        )

        assert response.status_code == 422

    def test_extract_entities_batch(self, client, mock_ner_response):
        """Test batch entity extraction."""
        with patch('src.api.routes.ner.get_ner_model') as mock_get_model:
            mock_model = Mock()
            mock_model.predict_batch.return_value = [
                mock_ner_response,
                {
                    **mock_ner_response,
                    "text": "Another text.",
                },
            ]
            mock_get_model.return_value = mock_model

            response = client.post(
                "/api/ner/extract-batch",
                json={
                    "texts": [
                        "Barack Obama visited Paris.",
                        "Another text.",
                    ],
                    "model": "bert-base",
                }
            )

            assert response.status_code == 200
            data = response.json()
            assert "results" in data
            assert data["total_processed"] == 2
            assert "total_entities" in data
            assert "total_processing_time_ms" in data

    def test_extract_entities_batch_empty_list(self, client):
        """Test batch extraction with empty list."""
        response = client.post(
            "/api/ner/extract-batch",
            json={"texts": [], "model": "bert-base"}
        )

        assert response.status_code == 422


class TestNERRequestSchema:
    """Tests for NERRequest schema."""

    def test_valid_request(self):
        """Test valid NER request."""
        request = NERRequest(
            text="Barack Obama visited Paris.",
            model="bert-base",
        )
        assert request.text == "Barack Obama visited Paris."
        assert request.model == "bert-base"

    def test_request_with_defaults(self):
        """Test request with default values."""
        request = NERRequest(text="Some text.")
        assert request.model == "bert-base"

    def test_request_text_too_long(self):
        """Test request with text exceeding max length."""
        with pytest.raises(Exception):
            NERRequest(text="a" * 10001)

    def test_request_text_stripped(self):
        """Test that text is stripped of whitespace."""
        request = NERRequest(text="  Text with spaces  ")
        assert request.text == "Text with spaces"


class TestNERResponseSchema:
    """Tests for NERResponse schema."""

    def test_valid_response(self):
        """Test valid NER response."""
        response = NERResponse(
            text="Test text.",
            entities=[
                {
                    "text": "Test",
                    "label": "ORG",
                    "start": 0,
                    "end": 4,
                    "confidence": 0.95,
                }
            ],
            model="bert-base",
            processing_time_ms=100.5,
        )
        assert response.text == "Test text."
        assert len(response.entities) == 1
        assert response.entities[0].text == "Test"
        assert response.processing_time_ms == 100.5
