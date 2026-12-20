"""Central configuration for the Enterprise Knowledge Assistant."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LLMProvider = Literal["ollama", "gemini", "openai"]
RetrievalMode = Literal["vector", "hybrid"]
HybridMethod = Literal["rrf", "weighted"]


class Settings(BaseSettings):
    """All application settings, loaded from the environment and `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: LLMProvider = "ollama"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_timeout_seconds: int = Field(default=180, gt=0)
    llm_max_tokens: int = Field(default=350, gt=0)

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_num_ctx: int = Field(default=4096, ge=2048)
    ollama_keep_alive: str = "30m"

    gemini_model: str = "gemini-2.5-flash"
    google_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    )

    openai_model: str = "gpt-4o-mini"
    openai_api_key: SecretStr | None = None

    documents_dir: Path = PROJECT_ROOT / "data" / "documents"
    vectorstore_dir: Path = PROJECT_ROOT / "vectorstore"
    log_dir: Path = PROJECT_ROOT / "logs"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=120, ge=0)
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    retrieval_mode: RetrievalMode = "hybrid"
    candidate_k: int = Field(default=20, gt=0)
    hybrid_method: HybridMethod = "rrf"
    rrf_k: int = Field(default=60, gt=0)
    vector_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0)

    rerank_enabled: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    final_k: int = Field(default=5, gt=0)

    # Calibrated on data/eval/questions.json: genuine questions score above -5.3, off-topic ones below -8.4.
    rerank_score_threshold: float = -6.0
    vector_similarity_threshold: float = Field(default=0.60, ge=0.0, le=1.0)

    memory_window_turns: int = Field(default=4, ge=0)

    chat_history_dir: Path = PROJECT_ROOT / "chat_history"
    chat_history_days: int = Field(default=30, ge=0)

    @field_validator("documents_dir", "vectorstore_dir", "log_dir", "chat_history_dir", mode="after")
    @classmethod
    def _resolve_relative_to_project(cls, path: Path) -> Path:
        """Make relative paths relative to the project root, not the cwd."""
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.final_k > self.candidate_k:
            raise ValueError("FINAL_K cannot be larger than CANDIDATE_K.")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the settings, loaded once and cached for the process."""
    return Settings()
