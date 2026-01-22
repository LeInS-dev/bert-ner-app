"""
BERT NER model wrapper.
"""
import time
import torch
from typing import Dict, List, Optional, Any
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from loguru import logger

from .config import ModelConfig, NERConfig


class BERTNERModel:
    """
    Wrapper for BERT NER model using Hugging Face transformers.
    """

    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        ner_config: Optional[NERConfig] = None,
    ):
        """
        Initialize BERT NER model.

        Args:
            model_config: Model configuration
            ner_config: NER processing configuration
        """
        self.model_config = model_config or ModelConfig()
        self.ner_config = ner_config or NERConfig()
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        self._load_model()

    def _load_model(self) -> None:
        """Load the BERT model and tokenizer."""
        try:
            logger.info(f"Loading model: {self.model_config.model_name}")

            # Determine device
            device = (
                self.model_config.device
                if torch.cuda.is_available()
                else "cpu"
            )

            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_config.model_name,
                cache_dir=self.model_config.cache_dir,
            )

            self.model = AutoModelForTokenClassification.from_pretrained(
                self.model_config.model_name,
                cache_dir=self.model_config.cache_dir,
            )

            # Create pipeline
            self.pipeline = pipeline(
                "ner",
                model=self.model,
                tokenizer=self.tokenizer,
                aggregation_strategy=self.ner_config.aggregation_strategy,
                device=0 if device == "cuda" else -1,
                stride=self.ner_config.stride,
                align_with_words=self.ner_config.align_with_words,
            )

            logger.info(f"Model loaded successfully on {device}")

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

    def predict(
        self,
        text: str,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Extract named entities from text.

        Args:
            text: Input text
            model_name: Optional model name to use

        Returns:
            Dictionary with entities and metadata
        """
        start_time = time.time()

        # Load different model if specified
        if model_name and model_name != self.model_config.model_name:
            logger.info(f"Switching to model: {model_name}")
            self.model_config.model_name = model_name
            self._load_model()

        try:
            # Validate input
            if not text or not text.strip():
                return {
                    "text": text,
                    "entities": [],
                    "model": self.model_config.model_name,
                    "processing_time_ms": 0,
                }

            # Run NER pipeline
            raw_entities = self.pipeline(text)

            # Process and format entities
            entities = self._process_entities(raw_entities)

            # Filter by confidence
            if self.ner_config.min_confidence > 0:
                entities = [
                    e for e in entities
                    if e.get("confidence", 0) >= self.ner_config.min_confidence
                ]

            processing_time = (time.time() - start_time) * 1000

            result = {
                "text": text,
                "entities": entities,
                "model": self.model_config.model_name,
                "processing_time_ms": round(processing_time, 2),
            }

            logger.debug(f"Processed {len(entities)} entities in {processing_time:.2f}ms")
            return result

        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return {
                "text": text,
                "entities": [],
                "model": self.model_config.model_name,
                "processing_time_ms": (time.time() - start_time) * 1000,
                "error": str(e),
            }

    def _process_entities(self, raw_entities: List[Dict]) -> List[Dict]:
        """
        Process raw entity output from pipeline.

        Args:
            raw_entities: Raw entities from pipeline

        Returns:
            Processed entities
        """
        processed = []

        for entity in raw_entities:
            processed_entity = {
                "text": entity.get("word", ""),
                "label": entity.get("entity_group", entity.get("entity", "UNKNOWN")),
            }

            # Add confidence if enabled
            if self.ner_config.include_confidence:
                processed_entity["confidence"] = round(
                    entity.get("score", 0.0), 3
                )

            # Add start/end positions if enabled
            if self.ner_config.include_start_end:
                processed_entity["start"] = entity.get("start", 0)
                processed_entity["end"] = entity.get("end", 0)

            # Strip whitespace if enabled
            if self.ner_config.strip_whitespace:
                processed_entity["text"] = processed_entity["text"].strip()

            processed.append(processed_entity)

        return processed

    def predict_batch(
        self,
        texts: List[str],
        model_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Extract named entities from multiple texts.

        Args:
            texts: List of input texts
            model_name: Optional model name to use

        Returns:
            List of dictionaries with entities and metadata
        """
        results = []

        for text in texts:
            result = self.predict(text, model_name)
            results.append(result)

        return results

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.

        Returns:
            Model information
        """
        return {
            "model_name": self.model_config.model_name,
            "device": self.model_config.device,
            "max_length": self.model_config.max_length,
            "entity_labels": self.model_config.entity_labels,
        }

    def get_available_models(self) -> Dict[str, str]:
        """
        Get list of available models.

        Returns:
            Dictionary of model names and paths
        """
        return self.model_config.available_models


# Singleton instance
_model_instance: Optional[BERTNERModel] = None


def get_ner_model(
    model_config: Optional[ModelConfig] = None,
    ner_config: Optional[NERConfig] = None,
) -> BERTNERModel:
    """
    Get or create BERT NER model instance.

    Args:
        model_config: Optional model configuration
        ner_config: Optional NER configuration

    Returns:
        BERTNERModel instance
    """
    global _model_instance

    if _model_instance is None:
        _model_instance = BERTNERModel(model_config, ner_config)

    return _model_instance
