"""Retriever Agent - Executes retrieval using configured retrievers."""
from __future__ import annotations

from typing import Any, Optional

from agentic_rag.agents.base import BaseAgent
from agentic_rag.agents.state import AgentState, RetrieverOutput
from agentic_rag.retrieval import get_retriever, RetrievalQuery
from agentic_rag.utils.logging import get_logger

logger = get_logger(__name__)


class RetrieverAgent(BaseAgent[RetrieverOutput]):
    """Retriever agent that executes retrieval strategies."""

    def __init__(
        self,
        retriever_name: str = "primary",
        config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            name="Retriever",
            config=config,
        )
        self.retriever_name = retriever_name
        self._retriever = None

    async def initialize(self) -> None:
        """Initialize the retriever."""
        self._retriever = await get_retriever(self.retriever_name)
        logger.info("Retriever agent initialized", retriever=self.retriever_name)

    async def process(self, state: AgentState) -> RetrieverOutput:
        """Execute retrieval based on routing decision."""
        route = state.route_decision
        query = state.query
        sub_queries = state.sub_queries

        # Determine queries to retrieve
        queries = [query]
        if route == "multi_step" and sub_queries:
            queries = sub_queries

        all_documents = []
        all_results = []

        for q in queries:
            retrieval_query = RetrievalQuery(
                text=q,
                filters=state.metadata.get("filters"),
                limit=state.metadata.get("top_k", 10),
                score_threshold=state.metadata.get("score_threshold"),
            )

            result = await self._retriever.retrieve(retrieval_query)
            all_results.append(result)
            all_documents.extend(result.documents)

        # Deduplicate by ID
        seen = set()
        unique_docs = []
        for doc in all_documents:
            if doc.id not in seen:
                seen.add(doc.id)
                unique_docs.append(doc)

        output = RetrieverOutput(
            documents=unique_docs,
            retrieval_results=all_results,
            strategy_used=self.retriever_name,
        )

        logger.info("Retrieval complete",
                   docs=len(unique_docs),
                   queries=len(queries))

        return output


async def create_retriever_agent(
    retriever_name: str = "primary",
    config: Optional[dict[str, Any]] = None,
) -> RetrieverAgent:
    """Factory function to create a retriever agent."""
    agent = RetrieverAgent(
        retriever_name=retriever_name,
        config=config,
    )
    await agent.initialize()
    return agent


__all__ = [
    "RetrieverAgent",
    "create_retriever_agent",
]