"""Base Retriever Interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from agentic_rag.vectorstores.base import VectorDocument, SearchResult


@dataclass
class RetrievalQuery:
    """Query for retrieval."""
    text: str
    query_vector: Optional[list[float]] = None
    filters: Optional[dict[str, Any]] = None
    limit: int = 10
    score_threshold: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """Result from retrieval."""
    documents: list[VectorDocument]
    total_count: int
    query_time_ms: float
    retriever_name: str
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseRetriever(ABC):
    """Abstract base class for retrievers."""

    def __init__(self, name: str, config: Optional[dict[str, Any]] = None):
        self.name = name
        self.config = config or {}

    @abstractmethod
    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        """Retrieve documents for a query."""
        pass

    @abstractmethod
    async def retrieve_batch(self, queries: list[RetrievalQuery]) -> list[RetrievalResult]:
        """Retrieve documents for multiple queries."""
        pass

    def get_config(self) -> dict[str, Any]:
        """Get retriever configuration."""
        return self.config.copy()

    def update_config(self, config: dict[str, Any]) -> None:
        """Update retriever configuration."""
        self.config.update(config)


class RetrieverRegistry:
    """Registry for managing retrievers."""

    def __init__(self):
        self._retrievers: dict[str, BaseRetriever] = {}
        self._default_retriever: Optional[str] = None

    def register(self, name: str, retriever: BaseRetriever, default: bool = False) -> None:
        """Register a retriever."""
        self._retrievers[name] = retriever
        if default or self._default_retriever is None:
            self._default_retriever = name

    def get(self, name: Optional[str] = None) -> BaseRetriever:
        """Get a retriever by name."""
        name = name or self._default_retriever
        if name is None or name not in self._retrievers:
            raise ValueError(f"Retriever not found: {name}")
        return self._retrievers[name]

    def list_retrievers(self) -> list[str]:
        """List all registered retrievers."""
        return list(self._retrievers.keys())

    def unregister(self, name: str) -> bool:
        """Unregister a retriever."""
        if name in self._retrievers:
            del self._retrievers[name]
            if self._default_retriever == name:
                self._default_retriever = next(iter(self._retrievers), None)
            return True
        return False


# Global registry instance
retriever_registry = RetrieverRegistry()


__all__ = [
    "RetrievalQuery",
    "RetrievalResult",
    "BaseRetriever",
    "RetrieverRegistry",
    "retriever_registry",
]