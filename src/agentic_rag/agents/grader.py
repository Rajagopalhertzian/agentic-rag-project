"""Grader Agent - Grades retrieved documents for relevance."""
from __future__ import annotations

from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentic_rag.agents.base import BaseAgent
from agentic_rag.agents.state import AgentState, GraderOutput, VectorDocument
from agentic_rag.utils.logging import get_logger

logger = get_logger(__name__)


class DocumentGrade(BaseModel):
    """Grade for a single document."""
    document_id: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    reasoning: str


class GraderDecision(BaseModel):
    """Structured output for grader decision."""
    grades: list[DocumentGrade]
    reasoning: str


class GraderAgent(BaseAgent[GraderOutput]):
    """Grader agent that evaluates document relevance to query."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        provider_name: Optional[str] = None,
        temperature: float = 0.0,
        relevance_threshold: float = 0.6,
        config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            name="Grader",
            model_name=model_name,
            provider_name=provider_name,
            temperature=temperature,
            config=config,
        )
        self.relevance_threshold = relevance_threshold

    async def process(self, state: AgentState) -> GraderOutput:
        """Grade retrieved documents for relevance."""
        query = state.query
        documents = state.fused_documents or state.retrieval_results[0].documents if state.retrieval_results else []

        if not documents:
            return GraderOutput(
                relevant_documents=[],
                relevance_scores={},
                reasoning="No documents to grade",
            )

        # Prepare document summaries for grading
        doc_summaries = []
        for doc in documents:
            content = doc.payload.get("content") or doc.payload.get("text") or doc.payload.get("body") or str(doc.payload)[:500]
            doc_summaries.append(f"ID: {doc.id}\nContent: {content[:500]}")

        system_prompt = self._create_system_prompt(f"""
Your task is to grade each retrieved document for relevance to the user's query.

Score each document from 0.0 (completely irrelevant) to 1.0 (highly relevant).
Only include documents with score >= {self.relevance_threshold} in the final results.

Consider:
- Does the document directly answer or relate to the query?
- Is the information accurate and from a credible source?
- Is the document specific enough to be useful?
""")

        user_prompt = f"""Grade these documents for relevance to the query:

Query: "{query}"

Documents:
{chr(10).join(doc_summaries)}

Return structured output with grades for each document."""

        llm = self.get_llm()
        structured_llm = llm.with_structured_output(GraderDecision)

        try:
            result = await structured_llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])

            # Filter relevant documents
            relevant_docs = []
            relevance_scores = {}

            for grade in result.grades:
                relevance_scores[grade.document_id] = grade.relevance_score
                if grade.relevance_score >= self.relevance_threshold:
                    doc = next((d for d in documents if d.id == grade.document_id), None)
                    if doc:
                        relevant_docs.append(doc)

            output = GraderOutput(
                relevant_documents=relevant_docs,
                relevance_scores=relevance_scores,
                reasoning=result.reasoning,
            )

            logger.info("Grading complete",
                       total=len(documents),
                       relevant=len(relevant_docs),
                       threshold=self.relevance_threshold)

            return output

        except Exception as e:
            logger.error("Grader failed", error=str(e))
            # Fallback: keep all documents
            return GraderOutput(
                relevant_documents=documents,
                relevance_scores={d.id: 1.0 for d in documents},
                reasoning=f"Grader error, keeping all documents: {e}",
            )


async def create_grader_agent(
    model_name: Optional[str] = None,
    provider_name: Optional[str] = None,
    temperature: float = 0.0,
    relevance_threshold: float = 0.6,
    config: Optional[dict[str, Any]] = None,
) -> GraderAgent:
    """Factory function to create a grader agent."""
    agent = GraderAgent(
        model_name=model_name,
        provider_name=provider_name,
        temperature=temperature,
        relevance_threshold=relevance_threshold,
        config=config,
    )
    await agent.initialize()
    return agent


__all__ = [
    "GraderAgent",
    "create_grader_agent",
    "DocumentGrade",
    "GraderDecision",
]