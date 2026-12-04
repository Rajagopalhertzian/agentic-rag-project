"""BM25 Keyword Retriever Implementation."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from agentic_rag.utils.logging import get_logger
from agentic_rag.vectorstores import get_vector_store, VectorStore
from agentic_rag.vectorstores.base import VectorDocument
from agentic_rag.retrieval.base import (
    BaseRetriever,
    RetrievalQuery,
    RetrievalResult,
    retriever_registry,
)

logger = get_logger(__name__)


class BM25Retriever(BaseRetriever):
    """BM25-based keyword retriever."""

    def __init__(
        self,
        name: str = "bm25",
        vector_store: Optional[VectorStore] = None,
        collection_name: str = "documents",
        index_path: Optional[str] = None,
        config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(name, config)
        self._vector_store = vector_store
        self._collection_name = collection_name
        self._index_path = index_path
        self._bm25: Optional[BM25Okapi] = None
        self._documents: list[dict[str, Any]] = []
        self._corpus_tokens: list[list[str]] = []
        self._id_to_idx: dict[str, int] = {}

    def _tokenize(self, text: str) -> list[str]:
        """Simple tokenization for BM25."""
        import re
        # Lowercase, split on non-alphanumeric
        return re.findall(r'\b\w+\b', text.lower())

    async def initialize(self) -> None:
        """Initialize the BM25 index from vector store."""
        if self._vector_store is None:
            self._vector_store = await get_vector_store()

        # Try to load existing index
        if self._index_path and Path(self._index_path).exists():
            await self._load_index()
        else:
            await self._build_index()

        logger.info("BM25 retriever initialized", name=self.name, docs=len(self._documents))

    async def _build_index(self) -> None:
        """Build BM25 index from vector store documents."""
        # Scroll through all documents
        batch_size = 1000
        offset = 0
        all_docs = []

        while True:
            docs = await self._vector_store.scroll(
                collection_name=self._collection_name,
                limit=batch_size,
                offset=offset,
            )
            if not docs:
                break
            all_docs.extend(docs)
            offset += batch_size

        if not all_docs:
            logger.warning("No documents found for BM25 index", collection=self._collection_name)
            self._documents = []
            self._corpus_tokens = []
            self._bm25 = BM25Okapi([[]])
            return

        # Build corpus
        self._documents = []
        self._corpus_tokens = []
        self._id_to_idx = {}

        for idx, doc in enumerate(all_docs):
            # Extract text content from payload
            text = self._extract_text(doc.payload)
            if not text:
                continue

            tokens = self._tokenize(text)
            self._documents.append({
                "id": doc.id,
                "payload": doc.payload,
                "text": text,
            })
            self._corpus_tokens.append(tokens)
            self._id_to_idx[doc.id] = len(self._documents) - 1

        # Build BM25 index
        self._bm25 = BM25Okapi(self._corpus_tokens)

        # Save index if path provided
        if self._index_path:
            await self._save_index()

    def _extract_text(self, payload: dict[str, Any]) -> str:
        """Extract searchable text from document payload."""
        # Common fields that contain text content
        text_fields = ["content", "text", "body", "page_content", "chunk_text", "document"]

        for field in text_fields:
            if field in payload and isinstance(payload[field], str):
                return payload[field]

        # Fallback: concatenate all string values
        texts = []
        for key, value in payload.items():
            if isinstance(value, str) and len(value) > 10:
                texts.append(value)

        return " ".join(texts) if texts else ""

    async def _save_index(self) -> None:
        """Save BM25 index to disk."""
        if not self._index_path:
            return

        import pickle
        Path(self._index_path).parent.mkdir(parents=True, exist_ok=True)

        index_data = {
            "documents": self._documents,
            "corpus_tokens": self._corpus_tokens,
            "id_to_idx": self._id_to_idx,
        }

        try:
            with open(self._index_path, "wb") as f:
                pickle.dump(index_data, f)
            logger.info("BM25 index saved", path=self._index_path)
        except Exception as e:
            logger.error("Failed to save BM25 index", error=str(e))

    async def _load_index(self) -> None:
        """Load BM25 index from disk."""
        import pickle

        try:
            with open(self._index_path, "rb") as f:
                index_data = pickle.load(f)

            self._documents = index_data["documents"]
            self._corpus_tokens = index_data["corpus_tokens"]
            self._id_to_idx = index_data["id_to_idx"]
            self._bm25 = BM25Okapi(self._corpus_tokens)

            logger.info("BM25 index loaded", path=self._index_path, docs=len(self._documents))
        except Exception as e:
            logger.error("Failed to load BM25 index, rebuilding", error=str(e))
            await self._build_index()

    async def rebuild_index(self) -> None:
        """Rebuild the BM25 index from scratch."""
        self._bm25 = None
        self._documents = []
        self._corpus_tokens = []
        self._id_to_idx = {}
        await self._build_index()

    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        """Retrieve documents using BM25 keyword search."""
        start = time.perf_counter()

        if self._bm25 is None or not self._documents:
            return RetrievalResult(
                documents=[],
                total_count=0,
                query_time_ms=0.0,
                retriever_name=self.name,
                metadata={"error": "Index not initialized"},
            )

        # Tokenize query
        query_tokens = self._tokenize(query.text)

        # Get BM25 scores
        scores = self._bm25.get_scores(query_tokens)

        # Get top-k indices
        top_k = min(query.limit, len(scores))
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        # Build results
        documents = []
        for idx in top_indices:
            score = float(scores[idx])
            if query.score_threshold is not None and score < query.score_threshold:
                continue

            doc_data = self._documents[idx]
            documents.append(
                VectorDocument(
                    id=doc_data["id"],
                    vector=[],
                    payload=doc_data["payload"],
                    score=score,
                )
            )

        duration = time.perf_counter() - start

        return RetrievalResult(
            documents=documents,
            total_count=len(documents),
            query_time_ms=round(duration * 1000, 2),
            retriever_name=self.name,
            metadata={
                "collection": self._collection_name,
                "index_size": len(self._documents),
            },
        )

    async def retrieve_batch(self, queries: list[RetrievalQuery]) -> list[RetrievalResult]:
        """Retrieve documents for multiple queries."""
        results = []
        for query in queries:
            result = await self.retrieve(query)
            results.append(result)
        return results


async def create_bm25_retriever(
    name: str = "bm25",
    collection_name: str = "documents",
    index_path: Optional[str] = None,
    vector_store_name: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
) -> BM25Retriever:
    """Factory function to create a BM25 retriever."""
    vector_store = None
    if vector_store_name:
        vector_store = await get_vector_store(vector_store_name)

    retriever = BM25Retriever(
        name=name,
        vector_store=vector_store,
        collection_name=collection_name,
        index_path=index_path,
        config=config,
    )
    await retriever.initialize()
    return retriever


def register_bm25_retriever(
    name: str = "bm25",
    collection_name: str = "documents",
    index_path: Optional[str] = None,
    vector_store_name: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
    default: bool = False,
) -> BM25Retriever:
    """Create and register a BM25 retriever."""
    import asyncio

    async def _create():
        retriever = await create_bm25_retriever(
            name=name,
            collection_name=collection_name,
            index_path=index_path,
            vector_store_name=vector_store_name,
            config=config,
        )
        retriever_registry.register(name, retriever, default=default)
        return retriever

    return asyncio.run(_create())


__all__ = [
    "BM25Retriever",
    "create_bm25_retriever",
    "register_bm25_retriever",
]