"""Настройки приложения через .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    APP_NAME: str = Field(default="MLOps Knowledge Bot")
    APP_VERSION: str = Field(default="0.1.0")
    APP_HOST: str = Field(default="0.0.0.0")
    APP_PORT: int = Field(default=8000, ge=1, le=65535)
    LOG_LEVEL: str = Field(default="INFO")

    LLM_PROVIDER: str = Field(default="openrouter")
    LLM_MODEL: str = Field(default="meta-llama/llama-3.2-3b-instruct:free")
    LLM_TEMPERATURE: float = Field(default=0.1, ge=0.0, le=2.0)

    EMBEDDING_PROVIDER: str = Field(default="local_hf")
    EMBEDDING_MODEL: str = Field(default="intfloat/multilingual-e5-small")

    OPENAI_API_KEY: str | None = Field(default=None)
    OLLAMA_BASE_URL: str = Field(default="http://localhost:11434")
    OPENROUTER_API_KEY: str | None = Field(default=None)
    OPENROUTER_BASE_URL: str = Field(default="https://openrouter.ai/api/v1")
    OPENROUTER_HTTP_REFERER: str = Field(default="http://localhost")
    OPENROUTER_APP_TITLE: str = Field(default="mlops-knowledge-bot")

    QDRANT_URL: str = Field(default="http://localhost:6333")
    QDRANT_API_KEY: str | None = Field(default=None)
    QDRANT_COLLECTION: str = Field(default="mlops_knowledge_base")
    VECTOR_SIZE: int = Field(default=384, ge=32)

    LOCAL_EMBEDDING_DEVICE: str = Field(default="cpu")
    LOCAL_EMBEDDING_NORMALIZE: bool = Field(default=True)

    TOP_K: int = Field(default=5, ge=1, le=30)
    AUTO_INGEST: bool = Field(default=False)

    RAW_DOCUMENTS_PATH: str = Field(default="data/raw_documents")
    PROMPTS_PATH: str = Field(default="src/application/prompts")
    HISTORY_BACKEND: str = Field(default="sqlite")
    HISTORY_SQLITE_PATH: str = Field(default="data/history/chat_history.db")
    HISTORY_MAX_MESSAGES: int = Field(default=20, ge=2, le=200)

    @property
    def raw_documents_dir(self) -> Path:
        return Path(self.RAW_DOCUMENTS_PATH)

    @property
    def prompts_dir(self) -> Path:
        return Path(self.PROMPTS_PATH)


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    return AppSettings()


settings = get_settings()

