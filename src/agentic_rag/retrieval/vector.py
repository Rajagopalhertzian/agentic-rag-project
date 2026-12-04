"""Vector Retriever Implementation."""
from __future__ import annotations

import time
from typing import Any, Optional

from agentic_rag.models.embeddings import embedding_registry, initialize_embedding_registry
from agentic_rag.utils.logging import get_logger
from agentic_rag.vectorstores import get_vector_store, VectorStore
from agentic_rag.retrieval.base import (
    BaseRetriever,
    RetrievalQuery,
    RetrievalResult,
    retriever_registry,
)

logger = get_logger(__name__)


class VectorRetriever(BaseRetriever):
    """Vector-based retriever using embeddings and vector store."""

    def __init__(
        self,
        name: str = "vector",
        vector_store: Optional[VectorStore] = None,
        embedding_provider: Optional[str] = None,
        collection_name: str = "documents",
        config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(name, config)
        self._vector_store = vector_store
        self._embedding_provider_name = embedding_provider
        self._collection_name = collection_name
        self._embedding_provider = None

    async def initialize(self) -> None:
        """Initialize the retriever dependencies."""
        # Initialize embedding registry if not already done
        try:
            embedding_registry.get(self._embedding_provider_name)
        except Exception:
            initialize_embedding_registry()

        self._embedding_provider = embedding_registry.get(self._embedding_provider_name)

        # Get vector store
        if self._vector_store is None:
            self._vector_store = await get_vector_store()

        logger.info("Vector retriever initialized", name=self.name, collection=self._collection_name)

    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        """Retrieve documents using vector similarity."""
        start = time.perf_counter()

        # Generate query vector if not provided
        query_vector = query.query_vector
        if query_vector is None:
            query_vector = await self._embedding_provider.aembed_query(query.text)

        # Perform vector search
        search_result = await self._vector_store.search(
            collection_name=self._collection_name,
            query_vector=query_vector,
            limit=query.limit,
            score_threshold=query.score_threshold,
            filter_condition=query.filters,
        )

        duration = time.perf_counter() - start

        return RetrievalResult(
            documents=search_result.documents,
            total_count=search_result.total_count,
            query_time_ms=round(duration * 1000, 2),
            retriever_name=self.name,
            metadata={
                "collection": self._collection_name,
                "embedding_model": self._embedding_provider.model_name,
            },
        )

    async def retrieve_batch(self, queries: list[RetrievalQuery]) -> list[RetrievalResult]:
        """Retrieve documents for multiple queries."""
        results = []
        for query in queries:
            result = await self.retrieve(query)
            results.append(result)
        return results


async def create_vector_retriever(
    name: str = "vector",
    collection_name: str = "documents",
    embedding_provider: Optional[str] = None,
    vector_store_name: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
) -> VectorRetriever:
    """Factory function to create a vector retriever."""
    vector_store = None
    if vector_store_name:
        vector_store = await get_vector_store(vector_store_name)

    retriever = VectorRetriever(
        name=name,
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        collection_name=collection_name,
        config=config,
    )
    await retriever.initialize()
    return retriever


def register_vector_retriever(
    name: str = "vector",
    collection_name: str = "documents",
    embedding_provider: Optional[str] = None,
    vector_store_name: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
    default: bool = False,
) -> VectorRetriever:
    """Create and register a vector retriever."""
    import asyncio

    async def _create():
        retriever = await create_vector_retriever(
            name=name,
            collection_name=collection_name,
            embedding_provider=embedding_provider,
            vector_store_name=vector_store_name,
            config=config,
        )
        retriever_registry.register(name, retriever, default=default)
        return retriever

    return asyncio.run(_create())


__all__ = [
    "VectorRetriever",
    "create_vector_retriever",
    "register_vector_retriever",
]