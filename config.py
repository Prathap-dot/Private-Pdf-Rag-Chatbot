from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RAG_",
        extra="ignore",
        case_sensitive=False,
    )

    data_dir: Path = Path("./data")
    pdf_dir: Path = Path("./data/pdfs")
    qdrant_path: Path = Path("./data/qdrant")
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    collection: str = "pdf_chunks"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enable_reranker: bool = True

    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:3b"
    llm_timeout_seconds: float = 60.0

    top_k: int = Field(default=12, ge=1, le=100)
    rerank_top_n: int = Field(default=5, ge=1, le=30)
    chunk_tokens: int = Field(default=700, ge=100, le=2000)
    chunk_overlap: int = Field(default=140, ge=0, le=1000)

    ocr_enabled: bool = True
    ocr_language: str = "eng"
    min_native_chars: int = Field(default=80, ge=0)
    max_upload_mb: int = Field(default=500, ge=1)

    @field_validator("qdrant_url", "qdrant_api_key", mode="before")
    @classmethod
    def empty_to_none(cls, value: object) -> object:
        return None if value == "" else value

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_must_be_smaller(cls, value: int, info: object) -> int:
        chunk_tokens = getattr(info, "data", {}).get("chunk_tokens", 700)
        if value >= chunk_tokens:
            raise ValueError("chunk_overlap must be smaller than chunk_tokens")
        return value

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        if not self.qdrant_url:
            self.qdrant_path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings

