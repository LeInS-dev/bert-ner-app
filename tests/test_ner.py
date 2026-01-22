"""
Tests for BERT NER model.
"""
import pytest
from src.nlp.bert_ner import BERTNERModel, get_ner_model
from src.nlp.config import ModelConfig, NERConfig


class TestModelConfig:
    """Tests for ModelConfig."""

    def test_default_config(self):
        """Test default configuration."""
        config = ModelConfig()
        assert config.model_name == "dbmdz/bert-large-cased-finetuned-conll03-english"
        assert config.max_length == 512
        assert config.batch_size == 1

    def test_entity_labels(self):
        """Test entity labels are initialized."""
        config = ModelConfig()
        assert config.entity_labels is not None
        assert "PER" in config.entity_labels
        assert "LOC" in config.entity_labels
        assert "ORG" in config.entity_labels
        assert "MISC" in config.entity_labels

    def test_available_models(self):
        """Test available models dictionary."""
        config = ModelConfig()
        models = config.available_models
        assert "bert-base" in models
        assert "roberta" in models
        assert "multilingual" in models


class TestNERConfig:
    """Tests for NERConfig."""

    def test_default_ner_config(self):
        """Test default NER configuration."""
        config = NERConfig()
        assert config.aggregation_strategy == "simple"
        assert config.min_confidence == 0.5
        assert config.include_confidence is True


class TestBERTNERModel:
    """Tests for BERTNERModel."""

    @pytest.fixture
    def model_config(self):
        """Create test model config with smaller model for faster testing."""
        return ModelConfig(
            model_name="dslim/bert-base-NER",  # Smaller model for testing
            max_length=128,
        )

    @pytest.fixture
    def ner_model(self, model_config):
        """Create BERT NER model instance."""
        return BERTNERModel(model_config=model_config)

    def test_model_initialization(self, ner_model):
        """Test model initializes correctly."""
        assert ner_model.model is not None
        assert ner_model.tokenizer is not None
        assert ner_model.pipeline is not None

    def test_predict_simple_text(self, ner_model):
        """Test prediction with simple text."""
        text = "Barack Obama was born in Hawaii."
        result = ner_model.predict(text)

        assert result is not None
        assert result["text"] == text
        assert isinstance(result["entities"], list)
        assert result["model"] is not None
        assert result["processing_time_ms"] >= 0

    def test_predict_empty_text(self, ner_model):
        """Test prediction with empty text."""
        result = ner_model.predict("")

        assert result["entities"] == []
        assert result["text"] == ""

    def test_predict_returns_entities(self, ner_model):
        """Test that prediction returns entities."""
        text = "Apple Inc. is located in Cupertino, California."
        result = ner_model.predict(text)

        assert len(result["entities"]) > 0

        # Check first entity has required fields
        entity = result["entities"][0]
        assert "text" in entity
        assert "label" in entity
        assert entity["text"]  # Not empty

    def test_entity_structure(self, ner_model):
        """Test entity structure is correct."""
        text = "Joe Biden visited Paris."
        result = ner_model.predict(text)

        if len(result["entities"]) > 0:
            entity = result["entities"][0]
            assert "text" in entity
            assert "label" in entity
            assert "confidence" in entity
            assert isinstance(entity["confidence"], (int, float))

    def test_predict_batch(self, ner_model):
        """Test batch prediction."""
        texts = [
            "Apple is in California.",
            "Microsoft is in Washington.",
        ]
        results = ner_model.predict_batch(texts)

        assert len(results) == 2
        assert all("entities" in r for r in results)
        assert all("text" in r for r in results)

    def test_get_model_info(self, ner_model):
        """Test getting model information."""
        info = ner_model.get_model_info()

        assert "model_name" in info
        assert "device" in info
        assert "max_length" in info
        assert "entity_labels" in info

    def test_get_available_models(self, ner_model):
        """Test getting available models."""
        models = ner_model.get_available_models()

        assert isinstance(models, dict)
        assert "bert-base" in models
        assert len(models) > 0


class TestGetNerModel:
    """Tests for get_ner_model singleton function."""

    def test_singleton_returns_same_instance(self):
        """Test that get_ner_model returns singleton instance."""
        model1 = get_ner_model()
        model2 = get_ner_model()

        assert model1 is model2

    def test_singleton_model_is_loaded(self):
        """Test that singleton model is loaded."""
        model = get_ner_model()
        assert model.model is not None
        assert model.pipeline is not None
