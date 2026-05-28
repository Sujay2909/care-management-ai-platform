"""
Application configuration — driven by environment variables.
Load settings with: from app.config import settings
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ────────────────────────────────────────────────────────────────
    APP_NAME: str = "Care Management AI Platform"
    APP_VERSION: str = "1.0.0"
    APP_ENV: str = "development"          # development | staging | production
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # ── API ────────────────────────────────────────────────────────────────
    API_V1_PREFIX: str = "/api/v1"
    ALLOWED_ORIGINS: List[str] = ["http://localhost:3000", "http://localhost:8080"]
    SECRET_KEY: str = "change-me-in-production"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # ── Database ──────────────────────────────────────────────────────────
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/caredb"
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20

    # ── Redis (caching / pub-sub) ─────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"

    # ── OpenAI / LLM ──────────────────────────────────────────────────────
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-large"
    LLM_MAX_TOKENS: int = 2048
    LLM_TEMPERATURE: float = 0.1

    # ── Pinecone (vector store) ───────────────────────────────────────────
    PINECONE_API_KEY: str = ""
    PINECONE_ENVIRONMENT: str = "us-east-1-aws"
    PINECONE_INDEX_NAME: str = "care-mgmt-rag"
    PINECONE_EMBEDDING_DIMENSION: int = 3072  # text-embedding-3-large

    # ── AWS / SageMaker ───────────────────────────────────────────────────
    AWS_REGION: str = "us-east-1"
    AWS_ACCESS_KEY_ID: Optional[str] = None
    AWS_SECRET_ACCESS_KEY: Optional[str] = None
    SAGEMAKER_ROLE_ARN: str = ""
    S3_MODEL_BUCKET: str = "care-mgmt-models"

    # ── Kafka (streaming) ─────────────────────────────────────────────────
    KAFKA_BOOTSTRAP_SERVERS: str = "localhost:9092"
    KAFKA_CLAIMS_TOPIC: str = "claims-events"
    KAFKA_MEMBER_TOPIC: str = "member-events"
    KAFKA_ALERTS_TOPIC: str = "care-alerts"
    KAFKA_CONSUMER_GROUP: str = "care-mgmt-consumer"

    # ── MLflow ────────────────────────────────────────────────────────────
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"
    MLFLOW_EXPERIMENT_NAME: str = "care-management"

    # ── Monitoring ────────────────────────────────────────────────────────
    PROMETHEUS_PORT: int = 9090
    ENABLE_METRICS: bool = True

    # ── Feature flags ────────────────────────────────────────────────────
    ENABLE_RAG: bool = True
    ENABLE_STREAMING: bool = True
    ENABLE_ONNX_INFERENCE: bool = True

    @property
    def is_production(self) -> bool:
        return self.APP_ENV == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
