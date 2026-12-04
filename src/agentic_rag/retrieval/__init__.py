"""Retrieval Module - Unified access to all retrievers."""
from __future__ import annotations

from typing import Any, Optional

from agentic_rag.config import get_settings
from agentic_rag.utils.logging import get_logger
from agentic_rag.retrieval.base import (
    BaseRetriever,
    RetrievalQuery,
    RetrievalResult,
    RetrieverRegistry,
    retriever_registry,
)

logger = get_logger(__name__)

# Lazy imports
_VectorRetriever = None
_BM25Retriever = None
_HybridRetriever = None
_WebSearchRetriever = None


def _get_vector_retriever():
    global _VectorRetriever
    if _VectorRetriever is None:
        from agentic_rag.retrieval.vector import VectorRetriever
        _VectorRetriever = VectorRetriever
    return _VectorRetriever


def _get_bm25_retriever():
    global _BM25Retriever
    if _BM25Retriever is None:
        from agentic_rag.retrieval.keyword import BM25Retriever
        _BM25Retriever = BM25Retriever
    return _BM25Retriever


def _get_hybrid_retriever():
    global _HybridRetriever
    if _HybridRetriever is None:
        from agentic_rag.retrieval.hybrid import HybridRetriever
        _HybridRetriever = HybridRetriever
    return _HybridRetriever


def _get_web_retriever():
    global _WebSearchRetriever
    if _WebSearchRetriever is None:
        from agentic_rag.retrieval.web import WebSearchRetriever
        _WebSearchRetriever = WebSearchRetriever
    return _WebSearchRetriever


class RetrievalMode:
    """Retrieval mode enumeration."""
    VECTOR = "vector"
    KEYWORD = "keyword"
    HYBRID = "hybrid"
    WEB = "web"
    AUTO = "auto"  # Automatically select based on query


async def create_retriever(
    mode: str = "hybrid",
    **kwargs,
) -> BaseRetriever:
    """Factory function to create a retriever based on mode."""
    settings = get_settings()
    mode = mode or settings.retrieval.default_mode

    if mode == RetrievalMode.VECTOR:
        VectorRetriever = _get_vector_retriever()
        retriever = VectorRetriever(**kwargs)
        await retriever.initialize()
        return retriever

    elif mode == RetrievalMode.KEYWORD:
        BM25Retriever = _get_bm25_retriever()
        retriever = BM25Retriever(**kwargs)
        await retriever.initialize()
        return retriever

    elif mode == RetrievalMode.HYBRID:
        HybridRetriever = _get_hybrid_retriever()
        retriever = HybridRetriever(**kwargs)
        await retriever.initialize()
        return retriever

    elif mode == RetrievalMode.WEB:
        WebSearchRetriever = _get_web_retriever()
        retriever = WebSearchRetriever(**kwargs)
        await retriever.initialize()
        return retriever

    else:
        # Default to hybrid
        HybridRetriever = _get_hybrid_retriever()
        retriever = HybridRetriever(**kwargs)
        await retriever.initialize()
        return retriever


async def initialize_retriever_registry() -> RetrieverRegistry:
    """Initialize the retriever registry with default retrievers."""
    settings = get_settings()
    registry = RetrieverRegistry()

    # Create primary retriever based on default mode
    primary_mode = settings.retrieval.default_mode or RetrievalMode.HYBRID

    try:
        primary_retriever = await create_retriever(mode=primary_mode)
        registry.register("primary", primary_retriever, default=True)
    except Exception as e:
        logger.error("Failed to create primary retriever", mode=primary_mode, error=str(e))
        # Fallback to vector
        VectorRetriever = _get_vector_retriever()
        fallback = VectorRetriever(name="fallback_vector")
        await fallback.initialize()
        registry.register("primary", fallback, default=True)

    # Optionally create other retrievers for multi-retriever strategies
    if primary_mode != RetrievalMode.VECTOR:
        try:
            vector_retriever = await create_retriever(mode=RetrievalMode.VECTOR)
            registry.register("vector", vector_retriever)
        except Exception as e:
            logger.warning("Failed to create vector retriever", error=str(e))

    if primary_mode != RetrievalMode.KEYWORD:
        try:
            keyword_retriever = await create_retriever(mode=RetrievalMode.KEYWORD)
            registry.register("keyword", keyword_retriever)
        except Exception as e:
            logger.warning("Failed to create keyword retriever", error=str(e))

    if primary_mode != RetrievalMode.HYBRID:
        try:
            hybrid_retriever = await create_retriever(mode=RetrievalMode.HYBRID)
            registry.register("hybrid", hybrid_retriever)
        except Exception as e:
            logger.warning("Failed to create hybrid retriever", error=str(e))

    # Web retriever (optional)
    if settings.web_search.enabled:
        try:
            web_retriever = await create_retriever(mode=RetrievalMode.WEB)
            registry.register("web", web_retriever)
        except Exception as e:
            logger.warning("Failed to create web retriever", error=str(e))

    return registry


async def get_retriever(name: Optional[str] = None) -> BaseRetriever:
    """Get a retriever from the global registry."""
    return retriever_registry.get(name)


__all__ = [
    "BaseRetriever",
    "RetrievalQuery",
    "RetrievalResult",
    "RetrieverRegistry",
    "retriever_registry",
    "RetrievalMode",
    "create_retriever",
    "initialize_retriever_registry",
    "get_retriever",
]