"""
NLP model configuration.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class ModelConfig:
    """Configuration for BERT NER model."""

    model_name: str = "dbmdz/bert-large-cased-finetuned-conll03-english"
    max_length: int = 512
    batch_size: int = 1
    device: str = "cpu"  # or "cuda" if GPU available
    cache_dir: str = "/app/.cache/huggingface"

    # Entity labels for CoNLL-2003
    entity_labels: Dict[str, str] = None

    def __post_init__(self):
        """Initialize entity labels after instance creation."""
        if self.entity_labels is None:
            self.entity_labels = {
                "PER": "Person",
                "LOC": "Location",
                "ORG": "Organization",
                "MISC": "Miscellaneous",
            }

    @property
    def available_models(self) -> Dict[str, str]:
        """Get available pre-trained models."""
        return {
            "bert-base": "dbmdz/bert-large-cased-finetuned-conll03-english",
            "bert-large": "dbmdz/bert-large-cased-finetuned-conll03-english",
            "roberta": "flair/roberta-ner-large",
            "multilingual": "dbmdz/bert-base-multilingual-cased-finetuned-conll03-40-lang",
        }

    def get_model_path(self, model_name: str) -> str:
        """
        Get full model path from model name.

        Args:
            model_name: Short model name or full path

        Returns:
            Full model path
        """
        if model_name in self.available_models:
            return self.available_models[model_name]
        return model_name


@dataclass
class NERConfig:
    """Configuration for NER processing."""

    aggregation_strategy: str = "simple"  # simple, first, max, average
    stride: int = 0
    align_with_words: bool = True

    # Post-processing
    merge_entities: bool = True
    min_confidence: float = 0.5
    strip_whitespace: bool = True

    # Response format
    include_confidence: bool = True
    include_start_end: bool = True
