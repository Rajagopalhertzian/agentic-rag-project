"""Vector Store Factory and Registry."""
from __future__ import annotations

from typing import Any, Optional

from agentic_rag.config import get_settings, VectorStoreType
from agentic_rag.exceptions import VectorStoreError
from agentic_rag.utils.logging import get_logger
from agentic_rag.vectorstores.base import (
    VectorStore,
    VectorDocument,
    SearchResult,
    MultiVectorStore,
)

logger = get_logger(__name__)

# Lazy imports to avoid dependency issues
_QdrantVectorStore = None
_ChromaVectorStore = None


def _get_qdrant_class():
    global _QdrantVectorStore
    if _QdrantVectorStore is None:
        from agentic_rag.vectorstores.qdrant import QdrantVectorStore
        _QdrantVectorStore = QdrantVectorStore
    return _QdrantVectorStore


def _get_chroma_class():
    global _ChromaVectorStore
    if _ChromaVectorStore is None:
        from agentic_rag.vectorstores.chroma import ChromaVectorStore
        _ChromaVectorStore = ChromaVectorStore
    return _ChromaVectorStore


class VectorStoreRegistry:
    """Registry for managing vector store instances."""

    def __init__(self):
        self._stores: dict[str, VectorStore] = {}
        self._default_store: Optional[str] = None

    def register(
        self,
        name: str,
        store: VectorStore,
        default: bool = False,
    ) -> None:
        """Register a vector store instance."""
        self._stores[name] = store
        if default or self._default_store is None:
            self._default_store = name

    def get(self, name: Optional[str] = None) -> VectorStore:
        """Get a vector store by name."""
        name = name or self._default_store
        if name is None or name not in self._stores:
            raise VectorStoreError(f"Vector store not found: {name}")
        return self._stores[name]

    def list_stores(self) -> list[str]:
        """List all registered stores."""
        return list(self._stores.keys())

    async def initialize_all(self) -> None:
        """Initialize all registered stores."""
        for name, store in self._stores.items():
            try:
                await store.initialize()
                logger.info("Vector store initialized", store=name)
            except Exception as e:
                logger.error("Failed to initialize vector store", store=name, error=str(e))
                raise

    async def close_all(self) -> None:
        """Close all registered stores."""
        for name, store in self._stores.items():
            try:
                await store.close()
                logger.info("Vector store closed", store=name)
            except Exception as e:
                logger.error("Failed to close vector store", store=name, error=str(e))


# Global registry instance
vector_store_registry = VectorStoreRegistry()


async def create_vector_store(
    store_type: Optional[VectorStoreType] = None,
    **kwargs,
) -> VectorStore:
    """Factory function to create a vector store instance."""
    settings = get_settings()
    store_type = store_type or settings.vector_store.type

    if store_type == VectorStoreType.QDRANT:
        QdrantVectorStore = _get_qdrant_class()
        store = QdrantVectorStore(**kwargs)
    elif store_type == VectorStoreType.CHROMA:
        ChromaVectorStore = _get_chroma_class()
        store = ChromaVectorStore(**kwargs)
    else:
        raise VectorStoreError(f"Unsupported vector store type: {store_type}")

    await store.initialize()
    return store


async def initialize_vector_store_registry() -> VectorStoreRegistry:
    """Initialize the vector store registry from settings."""
    settings = get_settings()
    registry = VectorStoreRegistry()

    # Create primary store
    primary_store = await create_vector_store()
    registry.register("primary", primary_store, default=True)

    # Optionally create secondary store for fallback
    if settings.vector_store.type == VectorStoreType.QDRANT:
        try:
            chroma_store = await create_vector_store(VectorStoreType.CHROMA)
            registry.register("fallback", chroma_store)
        except Exception as e:
            logger.warning("Failed to create fallback Chroma store", error=str(e))
    elif settings.vector_store.type == VectorStoreType.CHROMA:
        try:
            qdrant_store = await create_vector_store(VectorStoreType.QDRANT)
            registry.register("fallback", qdrant_store)
        except Exception as e:
            logger.warning("Failed to create fallback Qdrant store", error=str(e))

    return registry


async def get_vector_store(name: Optional[str] = None) -> VectorStore:
    """Get a vector store from the global registry."""
    return vector_store_registry.get(name)


__all__ = [
    "VectorStore",
    "VectorDocument",
    "SearchResult",
    "MultiVectorStore",
    "VectorStoreRegistry",
    "vector_store_registry",
    "create_vector_store",
    "initialize_vector_store_registry",
    "get_vector_store",
]