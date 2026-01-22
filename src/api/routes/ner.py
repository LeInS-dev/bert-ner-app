"""
NER API routes.
"""
import time
from typing import Dict, Any
from fastapi import APIRouter, HTTPException, status
from loguru import logger

from ...nlp.bert_ner import get_ner_model
from ...schemas.ner import (
    NERRequest,
    NERResponse,
    BatchNERRequest,
    BatchNERResponse,
    HealthResponse,
    ModelInfoResponse,
    ErrorResponse,
)

router = APIRouter(prefix="/api", tags=["NER"])

# Model paths mapping
MODEL_PATHS = {
    "bert-base": "dbmdz/bert-large-cased-finetuned-conll03-english",
    "bert-large": "dbmdz/bert-large-cased-finetuned-conll03-english",
    "roberta": "flair/roberta-ner-large",
    "multilingual": "dbmdz/bert-base-multilingual-cased-finetuned-conll03-40-lang",
}


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check if the API and model are running correctly"
)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.

    Returns:
        HealthResponse: API health status
    """
    try:
        ner_model = get_ner_model()
        model_info = ner_model.get_model_info()

        return HealthResponse(
            status="healthy",
            model_loaded=True,
            model_name=model_info["model_name"],
            version="1.0.0",
        )

    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status="unhealthy",
            model_loaded=False,
            model_name=None,
            version="1.0.0",
        )


@router.get(
    "/models",
    response_model=ModelInfoResponse,
    summary="List available models",
    description="Get information about available NER models"
)
async def list_models() -> ModelInfoResponse:
    """
    List available models endpoint.

    Returns:
        ModelInfoResponse: Available models information
    """
    try:
        ner_model = get_ner_model()
        current_model = ner_model.get_model_info()
        available_models = ner_model.get_available_models()

        return ModelInfoResponse(
            available_models=available_models,
            current_model=current_model,
            entity_labels=current_model.get("entity_labels", {}),
        )

    except Exception as e:
        logger.error(f"Error listing models: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving model information: {str(e)}",
        )


@router.post(
    "/ner/extract",
    response_model=NERResponse,
    summary="Extract named entities",
    description="Extract named entities from the provided text using BERT NER"
)
async def extract_entities(request: NERRequest) -> NERResponse:
    """
    Extract named entities from text.

    Args:
        request: NER request with text and optional model selection

    Returns:
        NERResponse: Extracted entities with metadata

    Raises:
        HTTPException: If extraction fails
    """
    try:
        # Get model instance
        ner_model = get_ner_model()

        # Map model name to actual path
        model_path = MODEL_PATHS.get(request.model, request.model)

        # Run prediction
        result = ner_model.predict(
            text=request.text,
            model_name=model_path,
        )

        # Check for errors
        if "error" in result:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=result["error"],
            )

        # Convert to response model
        return NERResponse(**result)

    except HTTPException:
        raise

    except Exception as e:
        logger.error(f"Error extracting entities: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to extract entities: {str(e)}",
        )


@router.post(
    "/ner/extract-batch",
    response_model=BatchNERResponse,
    summary="Extract entities from multiple texts",
    description="Extract named entities from multiple texts in a single request"
)
async def extract_entities_batch(request: BatchNERRequest) -> BatchNERResponse:
    """
    Extract named entities from multiple texts.

    Args:
        request: Batch NER request with texts and optional model selection

    Returns:
        BatchNERResponse: Extracted entities for all texts with metadata

    Raises:
        HTTPException: If batch extraction fails
    """
    start_time = time.time()

    try:
        # Get model instance
        ner_model = get_ner_model()

        # Map model name to actual path
        model_path = MODEL_PATHS.get(request.model, request.model)

        # Run batch prediction
        results = ner_model.predict_batch(
            texts=request.texts,
            model_name=model_path,
        )

        # Calculate totals
        total_entities = sum(len(r["entities"]) for r in results)
        total_processing_time = (time.time() - start_time) * 1000

        # Convert to response model
        response_results = [NERResponse(**r) for r in results]

        return BatchNERResponse(
            results=response_results,
            total_processed=len(results),
            total_entities=total_entities,
            total_processing_time_ms=round(total_processing_time, 2),
        )

    except HTTPException:
        raise

    except Exception as e:
        logger.error(f"Error in batch extraction: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to extract entities from batch: {str(e)}",
        )


@router.get(
    "/",
    summary="API root",
    description="Welcome message with API information"
)
async def root() -> Dict[str, Any]:
    """
    Root endpoint with API information.

    Returns:
        Dictionary with API information
    """
    return {
        "name": "BERT NER API",
        "version": "1.0.0",
        "description": "Named Entity Recognition API using BERT",
        "endpoints": {
            "health": "/api/health",
            "models": "/api/models",
            "extract": "/api/ner/extract",
            "extract_batch": "/api/ner/extract-batch",
            "docs": "/docs",
        },
    }
