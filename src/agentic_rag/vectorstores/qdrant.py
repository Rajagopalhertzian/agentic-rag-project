"""Qdrant Vector Store Implementation."""
from __future__ import annotations

import time
from typing import Any, Optional

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
    SearchParams,
    HnswConfigDiff,
    OptimizersConfigDiff,
)

from agentic_rag.config import get_settings
from agentic_rag.exceptions import VectorStoreError
from agentic_rag.utils.logging import get_logger
from agentic_rag.vectorstores.base import (
    VectorStore,
    VectorDocument,
    SearchResult,
    MultiVectorStore,
)

logger = get_logger(__name__)


class QdrantVectorStore(VectorStore, MultiVectorStore):
    """Qdrant Vector Store Implementation with multi-vector support."""

    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        prefer_grpc: bool = False,
        timeout: float = 30.0,
    ):
        self._url = url or get_settings().vector_store.qdrant_url
        self._api_key = api_key or get_settings().vector_store.qdrant_api_key
        self._prefer_grpc = prefer_grpc
        self._timeout = timeout
        self._client: Optional[AsyncQdrantClient] = None

    async def initialize(self) -> None:
        """Initialize the Qdrant client."""
        if self._client is None:
            self._client = AsyncQdrantClient(
                url=self._url,
                api_key=self._api_key,
                prefer_grpc=self._prefer_grpc,
                timeout=self._timeout,
            )
            logger.info("Qdrant client initialized", url=self._url)

    async def close(self) -> None:
        """Close the Qdrant client."""
        if self._client:
            await self._client.close()
            self._client = None
            logger.info("Qdrant client closed")

    @property
    def client(self) -> AsyncQdrantClient:
        if self._client is None:
            raise VectorStoreError("Qdrant client not initialized. Call initialize() first.")
        return self._client

    async def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        distance: str = "Cosine",
        hnsw_config: Optional[dict[str, Any]] = None,
        optimizers_config: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        """Create a new collection with optimized settings."""
        distance_enum = Distance.COSINE
        if distance.lower() == "euclidean":
            distance_enum = Distance.EUCLID
        elif distance.lower() == "dot":
            distance_enum = Distance.DOT

        hnsw = HnswConfigDiff(
            m=hnsw_config.get("m", 16) if hnsw_config else 16,
            ef_construct=hnsw_config.get("ef_construct", 64) if hnsw_config else 64,
            full_scan_threshold=hnsw_config.get("full_scan_threshold", 10000) if hnsw_config else 10000,
        )

        optimizers = OptimizersConfigDiff(
            default_segment_number=optimizers_config.get("default_segment_number", 2) if optimizers_config else 2,
            indexing_threshold=optimizers_config.get("indexing_threshold", 20000) if optimizers_config else 20000,
        )

        try:
            await self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=distance_enum,
                    hnsw_config=hnsw,
                ),
                optimizers_config=optimizers,
                **kwargs,
            )
            logger.info("Collection created", collection=collection_name, vector_size=vector_size)
        except Exception as e:
            logger.error("Failed to create collection", collection=collection_name, error=str(e))
            raise VectorStoreError(f"Failed to create collection: {e}")

    async def create_multi_vector_collection(
        self,
        collection_name: str,
        vector_configs: dict[str, dict[str, Any]],
        **kwargs,
    ) -> None:
        """Create a collection with multiple named vectors."""
        vectors_config = {}
        for name, config in vector_configs.items():
            distance_enum = Distance.COSINE
            if config.get("distance", "Cosine").lower() == "euclidean":
                distance_enum = Distance.EUCLID
            elif config.get("distance", "Cosine").lower() == "dot":
                distance_enum = Distance.DOT

            vectors_config[name] = VectorParams(
                size=config["size"],
                distance=distance_enum,
                hnsw_config=HnswConfigDiff(
                    m=config.get("m", 16),
                    ef_construct=config.get("ef_construct", 64),
                ),
            )

        try:
            await self.client.create_collection(
                collection_name=collection_name,
                vectors_config=vectors_config,
                **kwargs,
            )
            logger.info("Multi-vector collection created", collection=collection_name, vectors=list(vector_configs.keys()))
        except Exception as e:
            logger.error("Failed to create multi-vector collection", collection=collection_name, error=str(e))
            raise VectorStoreError(f"Failed to create multi-vector collection: {e}")

    async def delete_collection(self, collection_name: str) -> None:
        """Delete a collection."""
        try:
            await self.client.delete_collection(collection_name=collection_name)
            logger.info("Collection deleted", collection=collection_name)
        except Exception as e:
            logger.error("Failed to delete collection", collection=collection_name, error=str(e))
            raise VectorStoreError(f"Failed to delete collection: {e}")

    async def collection_exists(self, collection_name: str) -> bool:
        """Check if collection exists."""
        try:
            collections = await self.client.get_collections()
            return any(c.name == collection_name for c in collections.collections)
        except Exception as e:
            logger.error("Failed to check collection existence", collection=collection_name, error=str(e))
            return False

    async def upsert(
        self,
        collection_name: str,
        documents: list[VectorDocument],
    ) -> None:
        """Upsert documents into collection."""
        if not documents:
            return

        points = [
            PointStruct(
                id=doc.id,
                vector=doc.vector,
                payload=doc.payload,
            )
            for doc in documents
        ]

        try:
            start = time.perf_counter()
            await self.client.upsert(
                collection_name=collection_name,
                points=points,
                wait=True,
            )
            duration = time.perf_counter() - start
            logger.debug("Documents upserted", collection=collection_name, count=len(documents), duration_ms=round(duration * 1000, 2))
        except Exception as e:
            logger.error("Failed to upsert documents", collection=collection_name, error=str(e))
            raise VectorStoreError(f"Failed to upsert documents: {e}")

    async def upsert_multi_vector(
        self,
        collection_name: str,
        documents: list[VectorDocument],
        vector_names: list[str],
    ) -> None:
        """Upsert documents with multiple named vectors."""
        if not documents:
            return

        # For multi-vector, payload must contain all vectors as named vectors
        points = []
        for doc in documents:
            if "vectors" not in doc.payload:
                raise VectorStoreError("Multi-vector documents must have 'vectors' in payload with named vectors")
            points.append(
                PointStruct(
                    id=doc.id,
                    vector=doc.payload["vectors"],
                    payload={k: v for k, v in doc.payload.items() if k != "vectors"},
                )
            )

        try:
            await self.client.upsert(
                collection_name=collection_name,
                points=points,
                wait=True,
            )
            logger.debug("Multi-vector documents upserted", collection=collection_name, count=len(documents))
        except Exception as e:
            logger.error("Failed to upsert multi-vector documents", collection=collection_name, error=str(e))
            raise VectorStoreError(f"Failed to upsert multi-vector documents: {e}")

    async def delete(
        self,
        collection_name: str,
        ids: list[str],
    ) -> None:
        """Delete documents by IDs."""
        if not ids:
            return

        try:
            await self.client.delete(
                collection_name=collection_name,
                points_selector=ids,
                wait=True,
            )
            logger.debug("Documents deleted", collection=collection_name, count=len(ids))
        except Exception as e:
            logger.error("Failed to delete documents", collection=collection_name, error=str(e))
            raise VectorStoreError(f"Failed to delete documents: {e}")

    async def search(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int = 10,
        score_threshold: Optional[float] = None,
        filter_condition: Optional[dict[str, Any]] = None,
        search_params: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> SearchResult:
        """Search for similar vectors."""
        start = time.perf_counter()

        # Build filter
        query_filter = None
        if filter_condition:
            conditions = []
            for key, value in filter_condition.items():
                conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
            query_filter = Filter(must=conditions) if conditions else None

        # Search params
        params = SearchParams(
            hnsw_ef=search_params.get("hnsw_ef", 128) if search_params else 128,
            exact=search_params.get("exact", False) if search_params else False,
        )

        try:
            results = await self.client.search(
                collection_name=collection_name,
                query_vector=query_vector,
                limit=limit,
                score_threshold=score_threshold,
                query_filter=query_filter,
                search_params=params,
                with_payload=True,
                with_vectors=False,
            )

            documents = [
                VectorDocument(
                    id=str(r.id),
                    vector=[],  # Not returned by default
                    payload=r.payload or {},
                    score=r.score,
                )
                for r in results
            ]

            duration = time.perf_counter() - start
            return SearchResult(
                documents=documents,
                total_count=len(documents),
                query_time_ms=round(duration * 1000, 2),
            )
        except Exception as e:
            logger.error("Search failed", collection=collection_name, error=str(e))
            raise VectorStoreError(f"Search failed: {e}")

    async def search_multi_vector(
        self,
        collection_name: str,
        query_vectors: dict[str, list[float]],
        limit: int = 10,
        vector_weights: Optional[dict[str, float]] = None,
        score_threshold: Optional[float] = None,
        filter_condition: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> SearchResult:
        """Search using multiple named vectors with optional weights."""
        start = time.perf_counter()

        # Build filter
        query_filter = None
        if filter_condition:
            conditions = []
            for key, value in filter_condition.items():
                conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
            query_filter = Filter(must=conditions) if conditions else None

        try:
            # Use recommend for multi-vector search
            if vector_weights:
                positive = []
                for name, vector in query_vectors.items():
                    weight = vector_weights.get(name, 1.0)
                    positive.append({"vector": vector, "weight": weight})
                results = await self.client.recommend(
                    collection_name=collection_name,
                    positive=positive,
                    limit=limit,
                    score_threshold=score_threshold,
                    query_filter=query_filter,
                    with_payload=True,
                    with_vectors=False,
                )
            else:
                # Default: search on first vector, then fuse
                first_vector = list(query_vectors.values())[0]
                results = await self.client.search(
                    collection_name=collection_name,
                    query_vector=first_vector,
                    limit=limit * 2,
                    score_threshold=score_threshold,
                    query_filter=query_filter,
                    with_payload=True,
                    with_vectors=False,
                )

            documents = [
                VectorDocument(
                    id=str(r.id),
                    vector=[],
                    payload=r.payload or {},
                    score=r.score,
                )
                for r in results
            ]

            duration = time.perf_counter() - start
            return SearchResult(
                documents=documents[:limit],
                total_count=len(documents),
                query_time_ms=round(duration * 1000, 2),
            )
        except Exception as e:
            logger.error("Multi-vector search failed", collection=collection_name, error=str(e))
            raise VectorStoreError(f"Multi-vector search failed: {e}")

    async def search_batch(
        self,
        collection_name: str,
        query_vectors: list[list[float]],
        limit: int = 10,
        score_threshold: Optional[float] = None,
        filter_condition: Optional[dict[str, Any]] = None,
    ) -> list[SearchResult]:
        """Batch search for multiple query vectors."""
        results = []
        for qv in query_vectors:
            result = await self.search(
                collection_name=collection_name,
                query_vector=qv,
                limit=limit,
                score_threshold=score_threshold,
                filter_condition=filter_condition,
            )
            results.append(result)
        return results

    async def get(
        self,
        collection_name: str,
        ids: list[str],
    ) -> list[VectorDocument]:
        """Get documents by IDs."""
        if not ids:
            return []

        try:
            points = await self.client.retrieve(
                collection_name=collection_name,
                ids=ids,
                with_payload=True,
                with_vectors=True,
            )

            return [
                VectorDocument(
                    id=str(p.id),
                    vector=p.vector if hasattr(p, 'vector') and p.vector else [],
                    payload=p.payload or {},
                )
                for p in points
            ]
        except Exception as e:
            logger.error("Get documents failed", collection=collection_name, error=str(e))
            raise VectorStoreError(f"Get documents failed: {e}")

    async def count(self, collection_name: str) -> int:
        """Count documents in collection."""
        try:
            info = await self.client.get_collection(collection_name=collection_name)
            return info.points_count
        except Exception as e:
            logger.error("Count failed", collection=collection_name, error=str(e))
            raise VectorStoreError(f"Count failed: {e}")

    async def scroll(
        self,
        collection_name: str,
        limit: int = 100,
        offset: Optional[int] = None,
        filter_condition: Optional[dict[str, Any]] = None,
    ) -> list[VectorDocument]:
        """Scroll through documents."""
        query_filter = None
        if filter_condition:
            conditions = []
            for key, value in filter_condition.items():
                conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
            query_filter = Filter(must=conditions) if conditions else None

        try:
            points, _ = await self.client.scroll(
                collection_name=collection_name,
                limit=limit,
                offset=offset,
                scroll_filter=query_filter,
                with_payload=True,
                with_vectors=False,
            )

            return [
                VectorDocument(
                    id=str(p.id),
                    vector=[],
                    payload=p.payload or {},
                )
                for p in points
            ]
        except Exception as e:
            logger.error("Scroll failed", collection=collection_name, error=str(e))
            raise VectorStoreError(f"Scroll failed: {e}")