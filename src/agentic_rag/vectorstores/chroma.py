"""Chroma Vector Store Implementation."""
from __future__ import annotations

import time
from typing import Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.api.models.Collection import Collection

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


class ChromaVectorStore(VectorStore, MultiVectorStore):
    """Chroma Vector Store Implementation with multi-vector support."""

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        persist_directory: Optional[str] = None,
        collection_metadata: Optional[dict[str, Any]] = None,
    ):
        settings = get_settings()
        self._host = host or settings.vector_store.chroma_host
        self._port = port or settings.vector_store.chroma_port
        self._persist_directory = persist_directory or settings.vector_store.chroma_persist_directory
        self._collection_metadata = collection_metadata or {"hnsw:space": "cosine"}
        self._client: Optional[chromadb.Client] = None
        self._collections: dict[str, Collection] = {}

    async def initialize(self) -> None:
        """Initialize the Chroma client."""
        if self._client is None:
            if self._host and self._port:
                # HTTP client for remote Chroma
                self._client = chromadb.HttpClient(
                    host=self._host,
                    port=self._port,
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
            else:
                # Local persistent client
                self._client = chromadb.PersistentClient(
                    path=self._persist_directory,
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
            logger.info("Chroma client initialized", host=self._host, port=self._port, path=self._persist_directory)

    async def close(self) -> None:
        """Close the Chroma client."""
        # Chroma client doesn't need explicit close for HTTP
        # For persistent, data is auto-persisted
        self._client = None
        self._collections.clear()
        logger.info("Chroma client closed")

    @property
    def client(self) -> chromadb.Client:
        if self._client is None:
            raise VectorStoreError("Chroma client not initialized. Call initialize() first.")
        return self._client

    def _get_collection(self, collection_name: str) -> Collection:
        """Get or create collection."""
        if collection_name not in self._collections:
            self._collections[collection_name] = self.client.get_or_create_collection(
                name=collection_name,
                metadata=self._collection_metadata,
            )
        return self._collections[collection_name]

    async def create_collection(
        self,
        collection_name: str,
        vector_size: int,
        distance: str = "Cosine",
        hnsw_config: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        """Create a new collection with optimized settings."""
        # Chroma handles dimension automatically on first add
        # We just create the collection with metadata
        metadata = self._collection_metadata.copy()
        if distance.lower() == "euclidean":
            metadata["hnsw:space"] = "l2"
        elif distance.lower() == "dot":
            metadata["hnsw:space"] = "ip"
        else:
            metadata["hnsw:space"] = "cosine"

        if hnsw_config:
            metadata["hnsw:construction_ef"] = hnsw_config.get("ef_construct", 64)
            metadata["hnsw:search_ef"] = hnsw_config.get("ef", 128)
            metadata["hnsw:M"] = hnsw_config.get("m", 16)

        try:
            self.client.create_collection(
                name=collection_name,
                metadata=metadata,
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
        """Create a collection with multiple named vectors.

        Note: Chroma doesn't natively support multi-vector collections.
        This creates a single collection; multi-vector is simulated via metadata.
        """
        # Use first vector config as primary
        primary_config = list(vector_configs.values())[0]
        await self.create_collection(
            collection_name=collection_name,
            vector_size=primary_config["size"],
            distance=primary_config.get("distance", "Cosine"),
            hnsw_config=primary_config,
        )
        logger.info("Multi-vector collection created (simulated)", collection=collection_name, vectors=list(vector_configs.keys()))

    async def delete_collection(self, collection_name: str) -> None:
        """Delete a collection."""
        try:
            self.client.delete_collection(name=collection_name)
            if collection_name in self._collections:
                del self._collections[collection_name]
            logger.info("Collection deleted", collection=collection_name)
        except Exception as e:
            logger.error("Failed to delete collection", collection=collection_name, error=str(e))
            raise VectorStoreError(f"Failed to delete collection: {e}")

    async def collection_exists(self, collection_name: str) -> bool:
        """Check if collection exists."""
        try:
            collections = self.client.list_collections()
            return any(c.name == collection_name for c in collections)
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

        collection = self._get_collection(collection_name)

        ids = [doc.id for doc in documents]
        embeddings = [doc.vector for doc in documents]
        metadatas = [doc.payload for doc in documents]

        try:
            start = time.perf_counter()
            collection.upsert(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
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
        """Upsert documents with multiple named vectors.

        Note: Chroma doesn't support native multi-vector. We store additional
        vectors in metadata as JSON strings.
        """
        if not documents:
            return

        collection = self._get_collection(collection_name)

        ids = []
        embeddings = []
        metadatas = []

        for doc in documents:
            ids.append(doc.id)
            embeddings.append(doc.vector)  # Primary vector

            # Store additional vectors in metadata
            meta = doc.payload.copy()
            if "vectors" in meta:
                import json
                for name in vector_names:
                    if name != "default" and name in meta["vectors"]:
                        meta[f"vector_{name}"] = json.dumps(meta["vectors"][name])
                del meta["vectors"]
            metadatas.append(meta)

        try:
            collection.upsert(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            logger.debug("Multi-vector documents upserted (simulated)", collection=collection_name, count=len(documents))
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

        collection = self._get_collection(collection_name)

        try:
            collection.delete(ids=ids)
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
        **kwargs,
    ) -> SearchResult:
        """Search for similar vectors."""
        start = time.perf_counter()

        collection = self._get_collection(collection_name)

        # Build where clause for filtering
        where = filter_condition if filter_condition else None

        try:
            results = collection.query(
                query_embeddings=[query_vector],
                n_results=limit,
                where=where,
                include=["metadatas", "distances", "documents"],
            )

            documents = []
            if results["ids"] and results["ids"][0]:
                for i, doc_id in enumerate(results["ids"][0]):
                    distance = results["distances"][0][i]
                    # Convert distance to score (cosine similarity)
                    score = 1.0 - distance if results["metadatas"][0][i].get("_distance_type") != "l2" else 1.0 / (1.0 + distance)

                    if score_threshold is not None and score < score_threshold:
                        continue

                    metadata = results["metadatas"][0][i].copy()
                    # Remove internal fields
                    metadata.pop("_distance_type", None)

                    documents.append(VectorDocument(
                        id=doc_id,
                        vector=[],
                        payload=metadata,
                        score=score,
                    ))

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
        """Search using multiple named vectors with optional weights.

        Note: Chroma doesn't support native multi-vector search.
        We search on primary vector and re-rank with additional vectors if available.
        """
        start = time.perf_counter()

        # Use primary vector (first one) for initial search
        primary_vector = list(query_vectors.values())[0]

        result = await self.search(
            collection_name=collection_name,
            query_vector=primary_vector,
            limit=limit * 2 if vector_weights else limit,
            score_threshold=score_threshold,
            filter_condition=filter_condition,
        )

        # If we have weights and additional vectors in metadata, re-rank
        if vector_weights and len(vector_weights) > 1 and result.documents:
            import json
            import numpy as np

            # Re-rank using weighted combination
            for doc in result.documents:
                combined_score = 0.0
                total_weight = 0.0

                for name, weight in vector_weights.items():
                    if name == "default":
                        combined_score += doc.score * weight
                        total_weight += weight
                    else:
                        # Try to get vector from metadata
                        vec_key = f"vector_{name}"
                        if vec_key in doc.payload:
                            try:
                                stored_vec = json.loads(doc.payload[vec_key])
                                query_vec = query_vectors[name]
                                # Cosine similarity
                                dot = sum(a * b for a, b in zip(stored_vec, query_vec))
                                norm_a = sum(a * a for a in stored_vec) ** 0.5
                                norm_b = sum(b * b for b in query_vec) ** 0.5
                                if norm_a > 0 and norm_b > 0:
                                    sim = dot / (norm_a * norm_b)
                                    combined_score += sim * weight
                                    total_weight += weight
                            except (json.JSONDecodeError, TypeError):
                                pass

                if total_weight > 0:
                    doc.score = combined_score / total_weight

            # Re-sort by score
            result.documents.sort(key=lambda d: d.score or 0, reverse=True)
            result.documents = result.documents[:limit]

        duration = time.perf_counter() - start
        result.query_time_ms = round(duration * 1000, 2)
        return result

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

        collection = self._get_collection(collection_name)

        try:
            results = collection.get(
                ids=ids,
                include=["metadatas", "embeddings"],
            )

            documents = []
            if results["ids"]:
                for i, doc_id in enumerate(results["ids"]):
                    metadata = results["metadatas"][i] if results["metadatas"] else {}
                    embedding = results["embeddings"][i] if results["embeddings"] else []
                    documents.append(VectorDocument(
                        id=doc_id,
                        vector=embedding,
                        payload=metadata,
                    ))
            return documents
        except Exception as e:
            logger.error("Get documents failed", collection=collection_name, error=str(e))
            raise VectorStoreError(f"Get documents failed: {e}")

    async def count(self, collection_name: str) -> int:
        """Count documents in collection."""
        try:
            collection = self._get_collection(collection_name)
            return collection.count()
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
        collection = self._get_collection(collection_name)

        try:
            # Chroma doesn't have native offset, so we use limit and skip
            # For proper pagination, we'd need to track last ID
            results = collection.get(
                limit=limit,
                where=filter_condition,
                include=["metadatas"],
            )

            documents = []
            if results["ids"]:
                start_idx = offset or 0
                for i, doc_id in enumerate(results["ids"][start_idx:]):
                    metadata = results["metadatas"][i + start_idx] if results["metadatas"] else {}
                    documents.append(VectorDocument(
                        id=doc_id,
                        vector=[],
                        payload=metadata,
                    ))
            return documents
        except Exception as e:
            logger.error("Scroll failed", collection=collection_name, error=str(e))
            raise VectorStoreError(f"Scroll failed: {e}")