"""Embedding Provider Abstraction Layer."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel

from agentic_rag.config import get_settings
from agentic_rag.exceptions import EmbeddingError
from agentic_rag.utils.logging import get_logger

logger = get_logger(__name__)


class EmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents."""
        pass

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query."""
        pass

    @abstractmethod
    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Async embed documents."""
        pass

    @abstractmethod
    async def aembed_query(self, text: str) -> list[float]:
        """Async embed query."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model name."""
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding dimension."""
        pass


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI Embedding Provider."""

    def __init__(self, model: str = "text-embedding-3-large", api_key: Optional[str] = None):
        self._model_name = model
        self._api_key = api_key
        self._client = None
        self._dimension = 3072 if "3-large" in model else 1536

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _get_client(self):
        if self._client is None:
            from langchain_openai import OpenAIEmbeddings
            self._client = OpenAIEmbeddings(
                model=self._model_name,
                api_key=self._api_key,
            )
        return self._client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        try:
            return client.embed_documents(texts)
        except Exception as e:
            logger.error("OpenAI embed documents failed", error=str(e))
            raise EmbeddingError(f"OpenAI embedding error: {e}")

    def embed_query(self, text: str) -> list[float]:
        client = self._get_client()
        try:
            return client.embed_query(text)
        except Exception as e:
            logger.error("OpenAI embed query failed", error=str(e))
            raise EmbeddingError(f"OpenAI embedding error: {e}")

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        try:
            return await client.aembed_documents(texts)
        except Exception as e:
            logger.error("OpenAI async embed documents failed", error=str(e))
            raise EmbeddingError(f"OpenAI embedding error: {e}")

    async def aembed_query(self, text: str) -> list[float]:
        client = self._get_client()
        try:
            return await client.aembed_query(text)
        except Exception as e:
            logger.error("OpenAI async embed query failed", error=str(e))
            raise EmbeddingError(f"OpenAI embedding error: {e}")


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    """Sentence Transformers (Local) Embedding Provider."""

    def __init__(self, model: str = "BAAI/bge-m3", device: Optional[str] = None):
        self._model_name = model
        self._device = device
        self._model = None
        self._dimension = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._load_model()
        return self._dimension

    def _load_model(self):
        from sentence_transformers import SentenceTransformer
        import torch

        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

        self._model = SentenceTransformer(self._model_name, device=self._device)
        # Get dimension from model
        test_emb = self._model.encode(["test"], normalize_embeddings=True)
        self._dimension = test_emb.shape[1]
        logger.info("Loaded sentence transformer model", model=self._model_name, device=self._device, dimension=self._dimension)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            self._load_model()
        try:
            embeddings = self._model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return embeddings.tolist()
        except Exception as e:
            logger.error("SentenceTransformer embed documents failed", error=str(e))
            raise EmbeddingError(f"SentenceTransformer error: {e}")

    def embed_query(self, text: str) -> list[float]:
        if self._model is None:
            self._load_model()
        try:
            embedding = self._model.encode(
                [text],
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return embedding[0].tolist()
        except Exception as e:
            logger.error("SentenceTransformer embed query failed", error=str(e))
            raise EmbeddingError(f"SentenceTransformer error: {e}")

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        # Run in thread pool for async compatibility
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed_documents, texts)

    async def aembed_query(self, text: str) -> list[float]:
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed_query, text)


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Ollama Local Embedding Provider."""

    def __init__(self, model: str = "nomic-embed-text", base_url: str = "http://localhost:11434"):
        self._model_name = model
        self._base_url = base_url
        self._client = None
        self._dimension = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._get_client()
        return self._dimension

    def _get_client(self):
        if self._client is None:
            from langchain_community.embeddings import OllamaEmbeddings
            self._client = OllamaEmbeddings(
                model=self._model_name,
                base_url=self._base_url,
            )
            # Determine dimension
            test_emb = self._client.embed_query("test")
            self._dimension = len(test_emb)
        return self._client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        try:
            return client.embed_documents(texts)
        except Exception as e:
            logger.error("Ollama embed documents failed", error=str(e))
            raise EmbeddingError(f"Ollama embedding error: {e}")

    def embed_query(self, text: str) -> list[float]:
        client = self._get_client()
        try:
            return client.embed_query(text)
        except Exception as e:
            logger.error("Ollama embed query failed", error=str(e))
            raise EmbeddingError(f"Ollama embedding error: {e}")

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        try:
            return await client.aembed_documents(texts)
        except Exception as e:
            logger.error("Ollama async embed documents failed", error=str(e))
            raise EmbeddingError(f"Ollama embedding error: {e}")

    async def aembed_query(self, text: str) -> list[float]:
        client = self._get_client()
        try:
            return await client.aembed_query(text)
        except Exception as e:
            logger.error("Ollama async embed query failed", error=str(e))
            raise EmbeddingError(f"Ollama embedding error: {e}")


class EmbeddingRegistry:
    """Registry for managing embedding providers."""

    def __init__(self):
        self._providers: dict[str, EmbeddingProvider] = {}
        self._default_provider: Optional[str] = None

    def register(self, name: str, provider: EmbeddingProvider, default: bool = False) -> None:
        """Register a provider."""
        self._providers[name] = provider
        if default or self._default_provider is None:
            self._default_provider = name

    def get(self, name: Optional[str] = None) -> EmbeddingProvider:
        """Get a provider by name."""
        name = name or self._default_provider
        if name is None or name not in self._providers:
            raise EmbeddingError(f"Embedding provider not found: {name}")
        return self._providers[name]

    def list_providers(self) -> list[str]:
        """List all registered providers."""
        return list(self._providers.keys())


# Global registry instance
embedding_registry = EmbeddingRegistry()


def initialize_embedding_registry() -> EmbeddingRegistry:
    """Initialize the embedding registry from settings."""
    settings = get_settings()
    registry = EmbeddingRegistry()

    if settings.llm.embedding_provider == "openai":
        if settings.llm.openai_api_key:
            registry.register("openai", OpenAIEmbeddingProvider(
                model=settings.llm.openai_embedding_model,
                api_key=settings.llm.openai_api_key,
            ), default=True)
        else:
            raise EmbeddingError("OpenAI API key required for OpenAI embeddings")

    elif settings.llm.embedding_provider == "sentence-transformers":
        registry.register("sentence-transformers", SentenceTransformerEmbeddingProvider(
            model=settings.llm.embedding_model,
        ), default=True)

    elif settings.llm.embedding_provider == "ollama":
        registry.register("ollama", OllamaEmbeddingProvider(
            model=settings.llm.embedding_model,
            base_url=settings.llm.ollama_base_url,
        ), default=True)

    else:
        # Default to sentence-transformers
        registry.register("sentence-transformers", SentenceTransformerEmbeddingProvider(
            model=settings.llm.embedding_model,
        ), default=True)

    return registry