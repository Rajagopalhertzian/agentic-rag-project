"""Generator Agent - Generates final answer from retrieved documents."""
from __future__ import annotations

from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentic_rag.agents.base import BaseAgent
from agentic_rag.agents.state import AgentState, GeneratorOutput, VectorDocument
from agentic_rag.utils.logging import get_logger

logger = get_logger(__name__)


class Citation(BaseModel):
    """Citation for generated answer."""
    document_id: str
    text: str
    score: float


class GeneratorDecision(BaseModel):
    """Structured output for generator decision."""
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


class GeneratorAgent(BaseAgent[GeneratorOutput]):
    """Generator agent that creates the final answer with citations."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        provider_name: Optional[str] = None,
        temperature: float = 0.3,
        config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            name="Generator",
            model_name=model_name,
            provider_name=provider_name,
            temperature=temperature,
            config=config,
        )

    async def process(self, state: AgentState) -> GeneratorOutput:
        """Generate answer from relevant documents."""
        query = state.query
        documents = state.graded_documents

        if not documents:
            return GeneratorOutput(
                answer="I couldn't find any relevant information to answer your question.",
                citations=[],
                confidence=0.0,
                metadata={"reason": "no_documents"},
            )

        # Prepare context from documents
        context_parts = []
        for i, doc in enumerate(documents):
            content = doc.payload.get("content") or doc.payload.get("text") or doc.payload.get("body") or str(doc.payload)
            score = doc.score or 0.0
            context_parts.append(f"[Doc {i+1} | Score: {score:.3f} | ID: {doc.id}]\n{content[:1500]}")

        context = "\n\n---\n\n".join(context_parts)

        system_prompt = self._create_system_prompt("""
Your task is to generate a comprehensive, accurate answer based on the provided documents.

Guidelines:
- Use ONLY information from the provided documents
- Cite sources using [Doc N] format in your answer
- If documents don't contain enough information, say so
- Be concise but thorough
- Include confidence score based on document relevance and coverage
- If conflicting information exists, note it
""")

        user_prompt = f"""Answer the query using the provided documents:

Query: "{query}"

Context Documents:
{context}

Return structured output with answer, citations, confidence, and reasoning."""

        llm = self.get_llm()
        structured_llm = llm.with_structured_output(GeneratorDecision)

        try:
            result = await structured_llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])

            output = GeneratorOutput(
                answer=result.answer,
                citations=[c.model_dump() for c in result.citations],
                confidence=result.confidence,
                metadata={"reasoning": result.reasoning},
            )

            logger.info("Generation complete",
                       answer_length=len(result.answer),
                       citations=len(result.citations),
                       confidence=result.confidence)

            return output

        except Exception as e:
            logger.error("Generator failed", error=str(e))
            return GeneratorOutput(
                answer=f"I encountered an error generating the answer: {e}",
                citations=[],
                confidence=0.0,
                metadata={"error": str(e)},
            )


async def create_generator_agent(
    model_name: Optional[str] = None,
    provider_name: Optional[str] = None,
    temperature: float = 0.3,
    config: Optional[dict[str, Any]] = None,
) -> GeneratorAgent:
    """Factory function to create a generator agent."""
    agent = GeneratorAgent(
        model_name=model_name,
        provider_name=provider_name,
        temperature=temperature,
        config=config,
    )
    await agent.initialize()
    return agent


__all__ = [
    "GeneratorAgent",
    "create_generator_agent",
    "GeneratorDecision",
    "Citation",
]