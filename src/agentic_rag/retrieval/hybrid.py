"""Hybrid Retriever with RRF (Reciprocal Rank Fusion)."""
from __future__ import annotations

import time
from typing import Any, Optional

from agentic_rag.utils.logging import get_logger
from agentic_rag.retrieval.base import (
    BaseRetriever,
    RetrievalQuery,
    RetrievalResult,
    retriever_registry,
)
from agentic_rag.retrieval.vector import VectorRetriever
from agentic_rag.retrieval.keyword import BM25Retriever
from agentic_rag.vectorstores.base import VectorDocument

logger = get_logger(__name__)


def reciprocal_rank_fusion(
    results: list[list[VectorDocument]],
    k: int = 60,
) -> list[VectorDocument]:
    """
    Apply Reciprocal Rank Fusion to combine multiple ranked lists.

    Args:
        results: List of ranked document lists from different retrievers
        k: Constant to soften the rank contribution (default 60)

    Returns:
        Fused and re-ranked documents
    """
    # Score documents by RRF
    doc_scores: dict[str, float] = {}
    doc_map: dict[str, VectorDocument] = {}

    for retriever_results in results:
        for rank, doc in enumerate(retriever_results, 1):
            doc_id = doc.id
            if doc_id not in doc_map:
                doc_map[doc_id] = doc
            # RRF score: 1 / (k + rank)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    # Sort by RRF score
    sorted_docs = sorted(
        doc_scores.items(),
        key=lambda x: x[1],
        reverse=True,
    )

    # Return documents with RRF scores
    fused_documents = []
    for doc_id, score in sorted_docs:
        doc = doc_map[doc_id]
        # Create new document with fused score
        fused_documents.append(
            VectorDocument(
                id=doc.id,
                vector=doc.vector,
                payload=doc.payload,
                score=score,
            )
        )

    return fused_documents


class HybridRetriever(BaseRetriever):
    """Hybrid retriever combining vector and keyword search with RRF."""

    def __init__(
        self,
        name: str = "hybrid",
        vector_retriever: Optional[VectorRetriever] = None,
        keyword_retriever: Optional[BM25Retriever] = None,
        vector_weight: float = 0.5,
        keyword_weight: float = 0.5,
        rrf_k: int = 60,
        config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(name, config)
        self._vector_retriever = vector_retriever
        self._keyword_retriever = keyword_retriever
        self._vector_weight = vector_weight
        self._keyword_weight = keyword_weight
        self._rrf_k = rrf_k
        self._use_rrf = True  # Use RRF by default instead of weighted score

    async def initialize(self) -> None:
        """Initialize sub-retrievers if not provided."""
        if self._vector_retriever is None:
            self._vector_retriever = VectorRetriever(name=f"{self.name}_vector")
            await self._vector_retriever.initialize()

        if self._keyword_retriever is None:
            self._keyword_retriever = BM25Retriever(name=f"{self.name}_keyword")
            await self._keyword_retriever.initialize()

        logger.info("Hybrid retriever initialized", name=self.name)

    def set_fusion_method(self, use_rrf: bool = True) -> None:
        """Set whether to use RRF or weighted score fusion."""
        self._use_rrf = use_rrf

    def set_weights(self, vector_weight: float, keyword_weight: float) -> None:
        """Set fusion weights."""
        self._vector_weight = vector_weight
        self._keyword_weight = keyword_weight

    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        """Retrieve documents using hybrid search."""
        start = time.perf_counter()

        # Retrieve from both retrievers in parallel
        import asyncio
        vector_task = self._vector_retriever.retrieve(query)
        keyword_task = self._keyword_retriever.retrieve(query)

        vector_result, keyword_result = await asyncio.gather(
            vector_task, keyword_task, return_exceptions=True
        )

        # Handle exceptions
        if isinstance(vector_result, Exception):
            logger.error("Vector retrieval failed", error=str(vector_result))
            vector_result = RetrievalResult(
                documents=[],
                total_count=0,
                query_time_ms=0.0,
                retriever_name="vector",
            )
        if isinstance(keyword_result, Exception):
            logger.error("Keyword retrieval failed", error=str(keyword_result))
            keyword_result = RetrievalResult(
                documents=[],
                total_count=0,
                query_time_ms=0.0,
                retriever_name="keyword",
            )

        # Fuse results
        if self._use_rrf:
            fused_documents = reciprocal_rank_fusion(
                [vector_result.documents, keyword_result.documents],
                k=self._rrf_k,
            )
        else:
            # Weighted score fusion
            fused_documents = self._weighted_fusion(
                vector_result.documents,
                keyword_result.documents,
            )

        duration = time.perf_counter() - start

        return RetrievalResult(
            documents=fused_documents,
            total_count=len(fused_documents),
            query_time_ms=round(duration * 1000, 2),
            retriever_name=self.name,
            metadata={
                "fusion_method": "rrf" if self._use_rrf else "weighted",
                "vector_weight": self._vector_weight,
                "keyword_weight": self._keyword_weight,
                "rrf_k": self._rrf_k,
                "vector_results": len(vector_result.documents),
                "keyword_results": len(keyword_result.documents),
            },
        )

    def _weighted_fusion(
        self,
        vector_docs: list[VectorDocument],
        keyword_docs: list[VectorDocument],
    ) -> list[VectorDocument]:
        """Fuse results using weighted scores."""
        doc_scores: dict[str, float] = {}
        doc_map: dict[str, VectorDocument] = {}

        # Normalize scores to [0, 1] range
        def normalize_scores(docs: list[VectorDocument]) -> dict[str, float]:
            if not docs:
                return {}
            scores = [d.score or 0.0 for d in docs]
            min_score = min(scores)
            max_score = max(scores)
            if max_score == min_score:
                return {d.id: 1.0 for d in docs}
            return {
                d.id: (d.score - min_score) / (max_score - min_score)
                for d in docs
            }

        vector_scores = normalize_scores(vector_docs)
        keyword_scores = normalize_scores(keyword_docs)

        # Combine scores
        all_ids = set(vector_scores.keys()) | set(keyword_scores.keys())
        for doc_id in all_ids:
            v_score = vector_scores.get(doc_id, 0.0)
            k_score = keyword_scores.get(doc_id, 0.0)
            doc_scores[doc_id] = self._vector_weight * v_score + self._keyword_weight * k_score

            # Keep document with highest original score
            if doc_id in doc_map:
                existing = doc_map[doc_id]
                new_doc = next((d for d in vector_docs + keyword_docs if d.id == doc_id), None)
                if new_doc and (new_doc.score or 0) > (existing.score or 0):
                    doc_map[doc_id] = new_doc
            else:
                new_doc = next((d for d in vector_docs + keyword_docs if d.id == doc_id), None)
                if new_doc:
                    doc_map[doc_id] = new_doc

        # Sort by fused score
        sorted_docs = sorted(
            doc_scores.items(),
            key=lambda x: x[1],
            reverse=True,
        )

        fused_documents = []
        for doc_id, score in sorted_docs:
            doc = doc_map[doc_id]
            fused_documents.append(
                VectorDocument(
                    id=doc.id,
                    vector=doc.vector,
                    payload=doc.payload,
                    score=score,
                )
            )

        return fused_documents

    async def retrieve_batch(self, queries: list[RetrievalQuery]) -> list[RetrievalResult]:
        """Retrieve documents for multiple queries."""
        results = []
        for query in queries:
            result = await self.retrieve(query)
            results.append(result)
        return results


async def create_hybrid_retriever(
    name: str = "hybrid",
    vector_retriever: Optional[VectorRetriever] = None,
    keyword_retriever: Optional[BM25Retriever] = None,
    vector_weight: float = 0.5,
    keyword_weight: float = 0.5,
    rrf_k: int = 60,
    config: Optional[dict[str, Any]] = None,
) -> HybridRetriever:
    """Factory function to create a hybrid retriever."""
    retriever = HybridRetriever(
        name=name,
        vector_retriever=vector_retriever,
        keyword_retriever=keyword_retriever,
        vector_weight=vector_weight,
        keyword_weight=keyword_weight,
        rrf_k=rrf_k,
        config=config,
    )
    await retriever.initialize()
    return retriever


def register_hybrid_retriever(
    name: str = "hybrid",
    vector_retriever: Optional[VectorRetriever] = None,
    keyword_retriever: Optional[BM25Retriever] = None,
    vector_weight: float = 0.5,
    keyword_weight: float = 0.5,
    rrf_k: int = 60,
    config: Optional[dict[str, Any]] = None,
    default: bool = False,
) -> HybridRetriever:
    """Create and register a hybrid retriever."""
    import asyncio

    async def _create():
        retriever = await create_hybrid_retriever(
            name=name,
            vector_retriever=vector_retriever,
            keyword_retriever=keyword_retriever,
            vector_weight=vector_weight,
            keyword_weight=keyword_weight,
            rrf_k=rrf_k,
            config=config,
        )
        retriever_registry.register(name, retriever, default=default)
        return retriever

    return asyncio.run(_create())


__all__ = [
    "HybridRetriever",
    "reciprocal_rank_fusion",
    "create_hybrid_retriever",
    "register_hybrid_retriever",
]