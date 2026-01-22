"""
Core configuration for BERT NER application.
"""
from typing import List, Optional
from pydantic_settings import BaseSettings
from pydantic import Field, validator


class Settings(BaseSettings):
    """Application settings."""

    # API Configuration
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    api_reload: bool = Field(default=False, description="Enable auto-reload")
    debug: bool = Field(default=False, description="Debug mode")

    # Model Configuration
    default_model: str = Field(
        default="dbmdz/bert-large-cased-finetuned-conll03-english",
        description="Default BERT model for NER"
    )
    model_cache_dir: str = Field(
        default="/app/.cache/huggingface",
        description="Model cache directory"
    )
    max_length: int = Field(default=512, description="Max sequence length")
    batch_size: int = Field(default=1, description="Batch size for inference")

    # CORS
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:8000"],
        description="CORS allowed origins"
    )
    cors_allow_credentials: bool = True
    cors_allow_methods: List[str] = ["*"]
    cors_allow_headers: List[str] = ["*"]

    # Database
    database_url: Optional[str] = Field(
        default=None,
        description="Database connection URL"
    )
    database_pool_size: int = 10
    database_max_overflow: int = 20

    # Cache
    redis_url: Optional[str] = Field(
        default=None,
        description="Redis connection URL"
    )
    cache_ttl: int = Field(default=3600, description="Cache TTL in seconds")
    enable_cache: bool = True

    # Security
    secret_key: str = Field(
        default="change-this-in-production",
        description="Secret key for authentication"
    )
    api_key_header: str = "X-API-Key"
    enable_auth: bool = False

    # Logging
    log_level: str = "INFO"
    log_format: str = "json"

    # Performance
    workers: int = 4
    max_request_size: int = 1048576  # 1MB

    @validator("cors_origins", pre=True)
    def parse_cors_origins(cls, v):
        """Parse CORS origins from string or list."""
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",")]
        return v

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()
