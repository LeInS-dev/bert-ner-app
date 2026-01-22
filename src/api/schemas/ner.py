"""
Pydantic schemas for NER API.
"""
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, validator


class Entity(BaseModel):
    """Named entity extracted from text."""

    text: str = Field(..., description="Entity text")
    label: str = Field(..., description="Entity label (PER, LOC, ORG, MISC)")
    start: Optional[int] = Field(None, description="Start position in text")
    end: Optional[int] = Field(None, description="End position in text")
    confidence: Optional[float] = Field(None, description="Confidence score (0-1)")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Joe Biden",
                "label": "PER",
                "start": 34,
                "end": 43,
                "confidence": 0.997
            }
        }


class NERRequest(BaseModel):
    """Request schema for NER extraction."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Text to extract entities from"
    )
    model: Optional[str] = Field(
        "bert-base",
        description="Model to use for NER (bert-base, bert-large, roberta, multilingual)"
    )

    @validator("text")
    def validate_text(cls, v):
        """Validate input text."""
        if not v or not v.strip():
            raise ValueError("Text cannot be empty")
        return v.strip()

    @validator("model")
    def validate_model(cls, v):
        """Validate model name."""
        available_models = ["bert-base", "bert-large", "roberta", "multilingual"]
        if v and v not in available_models:
            # Assume it's a custom model path
            return v
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "text": "El presidente de Estados Unidos, Joe Biden, se reunió en Washington.",
                "model": "bert-base"
            }
        }


class NERResponse(BaseModel):
    """Response schema for NER extraction."""

    text: str = Field(..., description="Original input text")
    entities: List[Entity] = Field(..., description="Extracted entities")
    model: str = Field(..., description="Model used for extraction")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    error: Optional[str] = Field(None, description="Error message if any")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "El presidente de Estados Unidos, Joe Biden, se reunió en Washington.",
                "entities": [
                    {
                        "text": "Estados Unidos",
                        "label": "LOC",
                        "start": 17,
                        "end": 32,
                        "confidence": 0.998
                    },
                    {
                        "text": "Joe Biden",
                        "label": "PER",
                        "start": 34,
                        "end": 43,
                        "confidence": 0.997
                    }
                ],
                "model": "bert-base",
                "processing_time_ms": 245.5
            }
        }


class BatchNERRequest(BaseModel):
    """Request schema for batch NER extraction."""

    texts: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of texts to process"
    )
    model: Optional[str] = Field(
        "bert-base",
        description="Model to use for NER"
    )

    @validator("texts")
    def validate_texts(cls, v):
        """Validate input texts."""
        if not v:
            raise ValueError("Texts list cannot be empty")
        return [text.strip() for text in v if text.strip()]

    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "Barack Obama fue presidente de Estados Unidos.",
                    "Apple Inc. fue fundada por Steve Jobs."
                ],
                "model": "bert-base"
            }
        }


class BatchNERResponse(BaseModel):
    """Response schema for batch NER extraction."""

    results: List[NERResponse] = Field(..., description="List of NER results")
    total_processed: int = Field(..., description="Total number of texts processed")
    total_entities: int = Field(..., description="Total number of entities extracted")
    total_processing_time_ms: float = Field(..., description="Total processing time")

    class Config:
        json_schema_extra = {
            "example": {
                "results": [],
                "total_processed": 2,
                "total_entities": 5,
                "total_processing_time_ms": 500.0
            }
        }


class HealthResponse(BaseModel):
    """Response schema for health check."""

    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether the model is loaded")
    model_name: Optional[str] = Field(None, description="Loaded model name")
    version: str = Field(..., description="API version")

    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "model_name": "bert-base",
                "version": "1.0.0"
            }
        }


class ModelInfoResponse(BaseModel):
    """Response schema for model information."""

    available_models: Dict[str, str] = Field(..., description="Available models")
    current_model: Dict[str, Any] = Field(..., description="Current model info")
    entity_labels: Dict[str, str] = Field(..., description="Entity label descriptions")

    class Config:
        json_schema_extra = {
            "example": {
                "available_models": {
                    "bert-base": "dbmdz/bert-large-cased-finetuned-conll03-english"
                },
                "current_model": {
                    "model_name": "bert-base",
                    "device": "cpu",
                    "max_length": 512
                },
                "entity_labels": {
                    "PER": "Person",
                    "LOC": "Location",
                    "ORG": "Organization",
                    "MISC": "Miscellaneous"
                }
            }
        }


class ErrorResponse(BaseModel):
    """Response schema for errors."""

    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error description")
    status_code: int = Field(..., description="HTTP status code")

    class Config:
        json_schema_extra = {
            "example": {
                "error": "Validation Error",
                "detail": "Text cannot be empty",
                "status_code": 422
            }
        }
