"""Model Registry - Unified access to all model providers."""
from __future__ import annotations

from agentic_rag.models.llm import (
    LLMProvider,
    LLMRegistry,
    llm_registry,
    initialize_llm_registry,
)
from agentic_rag.models.embeddings import (
    EmbeddingProvider,
    EmbeddingRegistry,
    embedding_registry,
    initialize_embedding_registry,
)

__all__ = [
    "LLMProvider",
    "LLMRegistry",
    "llm_registry",
    "initialize_llm_registry",
    "EmbeddingProvider",
    "EmbeddingRegistry",
    "embedding_registry",
    "initialize_embedding_registry",
]