"""
FastAPI application for BERT NER service.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path
from loguru import logger

from .routes import ner
from ..core.config import settings
from ..utils.logging import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for FastAPI app.

    Handles startup and shutdown events.
    """
    # Startup
    logger.info("Starting BERT NER API")

    # Pre-load model on startup
    try:
        from ..nlp.bert_ner import get_ner_model
        ner_model = get_ner_model()
        model_info = ner_model.get_model_info()
        logger.info(f"Model loaded: {model_info['model_name']}")
    except Exception as e:
        logger.error(f"Failed to load model on startup: {e}")
        raise

    yield

    # Shutdown
    logger.info("Shutting down BERT NER API")


# Create FastAPI application
app = FastAPI(
    title="BERT NER API",
    description="Named Entity Recognition API using BERT",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# Set up logging
setup_logging(log_level=settings.log_level, log_format=settings.log_format)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=settings.cors_allow_credentials,
    allow_methods=settings.cors_allow_methods,
    allow_headers=settings.cors_allow_headers,
)

# Include routers
app.include_router(ner.router)


# Mount static files for frontend
frontend_path = Path(__file__).parent.parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")


@app.get("/", include_in_schema=False)
async def root():
    """Serve frontend at root."""
    index_path = frontend_path / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "BERT NER API", "docs": "/docs"}


@app.get("/health", include_in_schema=False)
async def health():
    """Quick health check endpoint."""
    return {"status": "ok"}


# Exception handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return {"error": "Internal server error", "detail": str(exc)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
        log_level=settings.log_level.lower(),
        workers=1 if settings.api_reload else settings.workers,
    )
