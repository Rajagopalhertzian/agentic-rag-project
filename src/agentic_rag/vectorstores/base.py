"""Abstract Vector Store Interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

from agentic_rag.exceptions import VectorStoreError
from agentic_rag.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class VectorDocument:
    """Document stored in vector store."""
    id: str
    vector: list[float]
    payload: dict[str, Any]
    score: Optional[float] = None


@dataclass
class SearchResult:
    """Search result from vector store."""
    documents: list[VectorDocument]
    total_count: int
    query_time_ms: float


class VectorStore(ABC):
    """Abstract base class for vector stores."""

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the vector store connection."""
        pass

    @abstractmethod
    async def close(self) -> None:
        """Close the vector store connection."""
        pass

    @abstractmethod
    async def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        distance: str = "Cosine",
        **kwargs,
    ) -> None:
        """Create a new collection."""
        pass

    @abstractmethod
    async def delete_collection(self, collection_name: str) -> None:
        """Delete a collection."""
        pass

    @abstractmethod
    async def collection_exists(self, collection_name: str) -> bool:
        """Check if collection exists."""
        pass

    @abstractmethod
    async def upsert(
        self,
        collection_name: str,
        documents: list[VectorDocument],
    ) -> None:
        """Upsert documents into collection."""
        pass

    @abstractmethod
    async def delete(
        self,
        collection_name: str,
        ids: list[str],
    ) -> None:
        """Delete documents by IDs."""
        pass

    @abstractmethod
    async def search(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int = 10,
        score_threshold: Optional[float] = None,
        filter_condition: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> SearchResult:
        """Search for similar vectors."""
        pass

    @abstractmethod
    async def search_batch(
        self,
        collection_name: str,
        query_vectors: list[list[float]],
        limit: int = 10,
        score_threshold: Optional[float] = None,
        filter_condition: Optional[dict[str, Any]] = None,
    ) -> list[SearchResult]:
        """Batch search for multiple query vectors."""
        pass

    @abstractmethod
    async def get(
        self,
        collection_name: str,
        ids: list[str],
    ) -> list[VectorDocument]:
        """Get documents by IDs."""
        pass

    @abstractmethod
    async def count(self, collection_name: str) -> int:
        """Count documents in collection."""
        pass

    @abstractmethod
    async def scroll(
        self,
        collection_name: str,
        limit: int = 100,
        offset: Optional[int] = None,
        filter_condition: Optional[dict[str, Any]] = None,
    ) -> list[VectorDocument]:
        """Scroll through documents."""
        pass


class MultiVectorStore(ABC):
    """Abstract base class for multi-vector stores (e.g., ColBERT)."""

    @abstractmethod
    async def upsert_multi_vector(
        self,
        collection_name: str,
        documents: list[VectorDocument],
        vector_names: list[str],
    ) -> None:
        """Upsert documents with multiple named vectors."""
        pass

    @abstractmethod
    async def search_multi_vector(
        self,
        collection_name: str,
        query_vectors: dict[str, list[float]],
        limit: int = 10,
        vector_weights: Optional[dict[str, float]] = None,
        **kwargs,
    ) -> SearchResult:
        """Search using multiple named vectors with optional weights."""
        pass