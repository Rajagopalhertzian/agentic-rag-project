"""Configuration management for Agentic RAG."""
from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class VectorStoreType(str, Enum):
    """Supported vector store types."""
    QDRANT = "qdrant"
    CHROMA = "chroma"


class LLMSettings(BaseSettings):
    """LLM Provider Settings."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    # Provider API Keys
    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = Field(default=None, alias="ANTHROPIC_API_KEY")
    groq_api_key: Optional[str] = Field(default=None, alias="GROQ_API_KEY")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")

    # Model Assignments
    router_model: str = Field(default="claude-3-5-sonnet-20241022", alias="ROUTER_MODEL")
    planner_model: str = Field(default="claude-3-5-sonnet-20241022", alias="PLANNER_MODEL")
    critic_model: str = Field(default="claude-3-5-sonnet-20241022", alias="CRITIC_MODEL")
    generator_model: str = Field(default="claude-3-5-sonnet-20241022", alias="GENERATOR_MODEL")
    tool_model: str = Field(default="gpt-4o-2024-08-06", alias="TOOL_MODEL")
    local_llm_model: str = Field(default="llama3.1:8b", alias="LOCAL_LLM_MODEL")

    # Embeddings
    embedding_provider: Literal["openai", "sentence-transformers", "bedrock", "ollama"] = Field(
        default="sentence-transformers", alias="EMBEDDING_PROVIDER"
    )
    embedding_model: str = Field(default="BAAI/bge-m3", alias="EMBEDDING_MODEL")
    openai_embedding_model: str = Field(default="text-embedding-3-large", alias="OPENAI_EMBEDDING_MODEL")


class VectorStoreSettings(BaseSettings):
    """Vector Store Settings."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    type: VectorStoreType = Field(default=VectorStoreType.QDRANT, alias="VECTOR_STORE_TYPE")
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_api_key: Optional[str] = Field(default=None, alias="QDRANT_API_KEY")
    chroma_host: Optional[str] = Field(default=None, alias="CHROMA_HOST")
    chroma_port: int = Field(default=8000, alias="CHROMA_PORT", gt=0, le=65535)
    chroma_persist_directory: str = Field(default="./data/indexes/chroma", alias="CHROMA_PERSIST_DIR")


class RetrievalSettings(BaseSettings):
    """Retrieval Settings."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    default_mode: Literal["vector", "hybrid", "keyword", "web", "auto"] = Field(
        default="hybrid", alias="RETRIEVAL_DEFAULT_MODE"
    )
    hybrid_alpha: float = Field(default=0.5, alias="HYBRID_ALPHA", ge=0.0, le=1.0)
    bm25_k1: float = Field(default=1.2, alias="BM25_K1", gt=0)
    bm25_b: float = Field(default=0.75, alias="BM25_B", ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, alias="RRF_K", gt=0)
    top_k: int = Field(default=10, alias="RETRIEVAL_TOP_K", gt=0)
    score_threshold: float = Field(default=0.0, alias="RETRIEVAL_SCORE_THRESHOLD", ge=0.0, le=1.0)


class WebSearchSettings(BaseSettings):
    """Web Search Settings."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    enabled: bool = Field(default=False, alias="WEB_SEARCH_ENABLED")
    api_key: Optional[str] = Field(default=None, alias="WEB_SEARCH_API_KEY")
    search_engine: Literal["serper", "google", "bing", "duckduckgo"] = Field(
        default="serper", alias="WEB_SEARCH_ENGINE"
    )
    google_cx: Optional[str] = Field(default=None, alias="GOOGLE_CSE_CX")
    max_results: int = Field(default=10, alias="WEB_SEARCH_MAX_RESULTS", gt=0)


class ReflectionSettings(BaseSettings):
    """Self-Reflection Settings."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    max_iterations: int = Field(default=3, alias="MAX_REFLECTION_ITERATIONS", gt=0, le=10)
    confidence_threshold: float = Field(
        default=0.85, alias="REFLECTION_CONFIDENCE_THRESHOLD", ge=0.0, le=1.0
    )


class RouterSettings(BaseSettings):
    """Router Agent Settings."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    confidence_threshold: float = Field(
        default=0.7, alias="ROUTER_CONFIDENCE_THRESHOLD", ge=0.0, le=1.0
    )
    default_strategy: Literal["vector", "hybrid", "bm25"] = Field(
        default="hybrid", alias="DEFAULT_ROUTING_STRATEGY"
    )


class PlannerSettings(BaseSettings):
    """Planner Agent Settings."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    max_sub_queries: int = Field(default=5, alias="MAX_SUB_QUERIES", gt=0, le=20)
    temperature: float = Field(default=0.3, alias="PLANNER_TEMPERATURE", ge=0.0, le=1.0)


class GraderSettings(BaseSettings):
    """Grader Agent Settings."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    relevance_threshold: float = Field(
        default=0.6, alias="GRADER_RELEVANCE_THRESHOLD", ge=0.0, le=1.0
    )
    model: str = Field(default="claude-3-5-sonnet-20241022", alias="GRADER_MODEL")


class MemorySettings(BaseSettings):
    """Conversation Memory Settings."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    max_turns: int = Field(default=20, alias="CONVERSATION_MAX_TURNS", gt=0)
    summarization_model: str = Field(default="claude-3-haiku-20240307", alias="SUMMARIZATION_MODEL")
    summary_trigger_turns: int = Field(default=10, alias="SUMMARY_TRIGGER_TURNS", gt=0)


class ToolSettings(BaseSettings):
    """Tool Settings."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    tavily_api_key: Optional[str] = Field(default=None, alias="TAVILY_API_KEY")
    serp_api_key: Optional[str] = Field(default=None, alias="SERP_API_KEY")
    timeout_seconds: int = Field(default=30, alias="TOOL_TIMEOUT_SECONDS", gt=0)


class APISettings(BaseSettings):
    """API Server Settings."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    host: str = Field(default="0.0.0.0", alias="API_HOST")
    port: int = Field(default=8000, alias="API_PORT", gt=0, le=65535)
    workers: int = Field(default=4, alias="API_WORKERS", gt=0)


class DatabaseSettings(BaseSettings):
    """Database Settings."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/agentic_rag",
        alias="DATABASE_URL",
    )


class ObservabilitySettings(BaseSettings):
    """Observability Settings."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    prometheus_port: int = Field(default=9090, alias="PROMETHEUS_PORT", gt=0, le=65535)
    grafana_port: int = Field(default=3000, alias="GRAFANA_PORT", gt=0, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO", alias="LOG_LEVEL"
    )


class EvaluationSettings(BaseSettings):
    """Evaluation Settings."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    ragas_batch_size: int = Field(default=10, alias="RAGAS_EVALUATION_BATCH_SIZE", gt=0)


class Settings(BaseSettings):
    """Main Settings aggregating all sub-settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        nested_model_default_partial_update=True,
    )

    # Sub-settings
    llm: LLMSettings = Field(default_factory=LLMSettings)
    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    web_search: WebSearchSettings = Field(default_factory=WebSearchSettings)
    reflection: ReflectionSettings = Field(default_factory=ReflectionSettings)
    router: RouterSettings = Field(default_factory=RouterSettings)
    planner: PlannerSettings = Field(default_factory=PlannerSettings)
    grader: GraderSettings = Field(default_factory=GraderSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    tools: ToolSettings = Field(default_factory=ToolSettings)
    api: APISettings = Field(default_factory=APISettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)

    @field_validator("llm", "vector_store", "retrieval", "reflection", "router", "planner",
                     "grader", "memory", "tools", "api", "database", "observability", "evaluation",
                     mode="before")
    @classmethod
    def _validate_sub_settings(cls, v):
        if isinstance(v, dict):
            return v
        return v


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# For backwards compatibility
settings = get_settings()