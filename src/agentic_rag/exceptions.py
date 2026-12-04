"""Custom exceptions for Agentic RAG."""
from __future__ import annotations

from typing import Any


class AgenticRAGError(Exception):
    """Base exception for Agentic RAG."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message


class ConfigurationError(AgenticRAGError):
    """Raised when configuration is invalid."""


class ProviderError(AgenticRAGError):
    """Raised when LLM provider fails."""


class RetrievalError(AgenticRAGError):
    """Raised when retrieval fails."""


class VectorStoreError(AgenticRAGError):
    """Raised when vector store operation fails."""


class EmbeddingError(AgenticRAGError):
    """Raised when embedding generation fails."""


class AgentError(AgenticRAGError):
    """Raised when agent execution fails."""


class GraphExecutionError(AgenticRAGError):
    """Raised when LangGraph execution fails."""


class MemoryError(AgenticRAGError):
    """Raised when memory operation fails."""


class ToolError(AgenticRAGError):
    """Raised when tool execution fails."""


class IngestionError(AgenticRAGError):
    """Raised when document ingestion fails."""


class EvaluationError(AgenticRAGError):
    """Raised when evaluation fails."""


class ValidationError(AgenticRAGError):
    """Raised when validation fails."""


class RateLimitError(ProviderError):
    """Raised when API rate limit is exceeded."""


class TimeoutError(AgenticRAGError):
    """Raised when operation times out."""


class NotFoundError(AgenticRAGError):
    """Raised when resource not found."""


class AuthenticationError(AgenticRAGError):
    """Raised when authentication fails."""


class AuthorizationError(AgenticRAGError):
    """Raised when authorization fails."""