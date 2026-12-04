"""Web Search Retriever Implementation."""
from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

import httpx
from pydantic import BaseModel, Field

from agentic_rag.config import get_settings
from agentic_rag.utils.logging import get_logger
from agentic_rag.retrieval.base import (
    BaseRetriever,
    RetrievalQuery,
    RetrievalResult,
    retriever_registry,
)
from agentic_rag.vectorstores.base import VectorDocument

logger = get_logger(__name__)


class SearchResult(BaseModel):
    """Single search result from web search."""
    title: str
    url: str
    snippet: str
    score: float = 1.0


class WebSearchResponse(BaseModel):
    """Response from web search API."""
    results: list[SearchResult]
    query: str
    total_results: int = 0


class WebSearchRetriever(BaseRetriever):
    """Web search retriever using external search APIs."""

    def __init__(
        self,
        name: str = "web",
        api_key: Optional[str] = None,
        search_engine: str = "serper",  # "serper", "google", "bing", "duckduckgo"
        config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(name, config)
        self._api_key = api_key or get_settings().web_search.api_key
        self._search_engine = search_engine
        self._base_url = self._get_base_url()
        self._client: Optional[httpx.AsyncClient] = None

    def _get_base_url(self) -> str:
        """Get base URL for search engine."""
        urls = {
            "serper": "https://google.serper.dev/search",
            "google": "https://www.googleapis.com/customsearch/v1",
            "bing": "https://api.bing.microsoft.com/v7.0/search",
            "duckduckgo": "https://api.duckduckgo.com/",
        }
        return urls.get(self._search_engine, urls["serper"])

    async def initialize(self) -> None:
        """Initialize HTTP client."""
        self._client = httpx.AsyncClient(timeout=30.0)
        logger.info("Web search retriever initialized", name=self.name, engine=self._search_engine)

    async def close(self) -> None:
        """Close HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    async def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        """Retrieve documents using web search."""
        start = time.perf_counter()

        if not self._client:
            await self.initialize()

        if not self._api_key:
            logger.warning("Web search API key not configured")
            return RetrievalResult(
                documents=[],
                total_count=0,
                query_time_ms=0.0,
                retriever_name=self.name,
                metadata={"error": "API key not configured"},
            )

        try:
            if self._search_engine == "serper":
                results = await self._search_serper(query.text, query.limit)
            elif self._search_engine == "google":
                results = await self._search_google(query.text, query.limit)
            elif self._search_engine == "bing":
                results = await self._search_bing(query.text, query.limit)
            else:
                raise ValueError(f"Unsupported search engine: {self._search_engine}")

            # Convert to VectorDocument format
            documents = []
            for i, result in enumerate(results):
                documents.append(VectorDocument(
                    id=f"web_{i}_{hash(result.url)}",
                    vector=[],
                    payload={
                        "title": result.title,
                        "url": result.url,
                        "content": result.snippet,
                        "source": "web",
                        "search_engine": self._search_engine,
                    },
                    score=result.score,
                ))

            duration = time.perf_counter() - start

            return RetrievalResult(
                documents=documents,
                total_count=len(documents),
                query_time_ms=round(duration * 1000, 2),
                retriever_name=self.name,
                metadata={
                    "search_engine": self._search_engine,
                    "query": query.text,
                },
            )
        except Exception as e:
            logger.error("Web search failed", error=str(e))
            duration = time.perf_counter() - start
            return RetrievalResult(
                documents=[],
                total_count=0,
                query_time_ms=round(duration * 1000, 2),
                retriever_name=self.name,
                metadata={"error": str(e)},
            )

    async def _search_serper(self, query: str, limit: int) -> list[SearchResult]:
        """Search using Serper API (Google)."""
        headers = {
            "X-API-KEY": self._api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "q": query,
            "num": limit,
        }

        response = await self._client.post(self._base_url, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()

        results = []
        for item in data.get("organic", [])[:limit]:
            results.append(SearchResult(
                title=item.get("title", ""),
                url=item.get("link", ""),
                snippet=item.get("snippet", ""),
                score=1.0,  # Serper doesn't provide scores
            ))
        return results

    async def _search_google(self, query: str, limit: int) -> list[SearchResult]:
        """Search using Google Custom Search API."""
        params = {
            "key": self._api_key,
            "cx": get_settings().web_search.google_cx,
            "q": query,
            "num": min(limit, 10),
        }

        response = await self._client.get(self._base_url, params=params)
        response.raise_for_status()
        data = response.json()

        results = []
        for item in data.get("items", []):
            results.append(SearchResult(
                title=item.get("title", ""),
                url=item.get("link", ""),
                snippet=item.get("snippet", ""),
                score=1.0,
            ))
        return results

    async def _search_bing(self, query: str, limit: int) -> list[SearchResult]:
        """Search using Bing Search API."""
        headers = {
            "Ocp-Apim-Subscription-Key": self._api_key,
        }
        params = {
            "q": query,
            "count": limit,
            "responseFilter": "Webpages",
        }

        response = await self._client.get(self._base_url, headers=headers, params=params)
        response.raise_for_status()
        data = response.json()

        results = []
        for item in data.get("webPages", {}).get("value", []):
            results.append(SearchResult(
                title=item.get("name", ""),
                url=item.get("url", ""),
                snippet=item.get("snippet", ""),
                score=1.0,
            ))
        return results

    async def retrieve_batch(self, queries: list[RetrievalQuery]) -> list[RetrievalResult]:
        """Retrieve documents for multiple queries."""
        # Process in parallel with concurrency limit
        semaphore = asyncio.Semaphore(3)

        async def _retrieve_one(q: RetrievalQuery) -> RetrievalResult:
            async with semaphore:
                return await self.retrieve(q)

        return await asyncio.gather(*[_retrieve_one(q) for q in queries])


async def create_web_retriever(
    name: str = "web",
    search_engine: str = "serper",
    api_key: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
) -> WebSearchRetriever:
    """Factory function to create a web search retriever."""
    retriever = WebSearchRetriever(
        name=name,
        api_key=api_key,
        search_engine=search_engine,
        config=config,
    )
    await retriever.initialize()
    return retriever


def register_web_retriever(
    name: str = "web",
    search_engine: str = "serper",
    api_key: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
    default: bool = False,
) -> WebSearchRetriever:
    """Create and register a web search retriever."""
    import asyncio

    async def _create():
        retriever = await create_web_retriever(
            name=name,
            search_engine=search_engine,
            api_key=api_key,
            config=config,
        )
        retriever_registry.register(name, retriever, default=default)
        return retriever

    return asyncio.run(_create())


__all__ = [
    "WebSearchRetriever",
    "create_web_retriever",
    "register_web_retriever",
]