"""Critic Agent - Self-reflection and quality critique of generated answers."""
from __future__ import annotations

from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentic_rag.agents.base import BaseAgent
from agentic_rag.agents.state import AgentState, CriticOutput, VectorDocument
from agentic_rag.utils.logging import get_logger

logger = get_logger(__name__)


class CriticDecision(BaseModel):
    """Structured output for critic decision."""
    score: float = Field(description="Overall quality score 0-1", ge=0.0, le=1.0)
    feedback: str = Field(description="Detailed feedback on the answer")
    needs_improvement: bool = Field(description="Whether the answer needs improvement")
    specific_issues: list[str] = Field(default_factory=list, description="Specific issues found")


class CriticAgent(BaseAgent[CriticOutput]):
    """Critic agent that evaluates and critiques generated answers."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        provider_name: Optional[str] = None,
        temperature: float = 0.0,
        confidence_threshold: float = 0.85,
        config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            name="Critic",
            model_name=model_name,
            provider_name=provider_name,
            temperature=temperature,
            config=config,
        )
        self.confidence_threshold = confidence_threshold

    async def process(self, state: AgentState) -> CriticOutput:
        """Critique the generated answer."""
        query = state.query
        answer = state.generated_answer
        documents = state.graded_documents
        iteration = state.reflection_iteration

        if not answer:
            return CriticOutput(
                score=0.0,
                feedback="No answer to critique",
                needs_improvement=True,
                specific_issues=["Empty answer"],
            )

        # Prepare context from documents
        context_parts = []
        for i, doc in enumerate(documents):
            content = doc.payload.get("content") or doc.payload.get("text") or doc.payload.get("body") or str(doc.payload)
            context_parts.append(f"[Doc {i+1}]\n{content[:1000]}")

        context = "\n\n---\n\n".join(context_parts) if context_parts else "No documents provided"

        system_prompt = self._create_system_prompt(f"""
Your task is to critically evaluate the generated answer for quality, accuracy, and completeness.

Evaluate on:
1. Accuracy - Does the answer correctly reflect the source documents?
2. Completeness - Does it address all aspects of the query?
3. Clarity - Is it well-structured and easy to understand?
4. Citation quality - Are claims properly supported by citations?
5. Hallucination check - Are there claims not supported by documents?

Score from 0.0 (poor) to 1.0 (excellent).
If score < {self.confidence_threshold}, set needs_improvement=true and list specific issues.
This is reflection iteration {iteration + 1}.
""")

        user_prompt = f"""Critique this answer:

Query: "{query}"

Generated Answer: "{answer}"

Source Documents:
{context}

Return structured output with score, feedback, needs_improvement, and specific_issues."""

        llm = self.get_llm()
        structured_llm = llm.with_structured_output(CriticDecision)

        try:
            result = await structured_llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])

            output = CriticOutput(
                score=result.score,
                feedback=result.feedback,
                needs_improvement=result.needs_improvement,
                specific_issues=result.specific_issues,
            )

            logger.info("Critique complete",
                       score=result.score,
                       needs_improvement=result.needs_improvement,
                       iteration=iteration + 1)

            return output

        except Exception as e:
            logger.error("Critic failed", error=str(e))
            return CriticOutput(
                score=0.5,
                feedback=f"Critic error: {e}",
                needs_improvement=False,
                specific_issues=[],
            )


async def create_critic_agent(
    model_name: Optional[str] = None,
    provider_name: Optional[str] = None,
    temperature: float = 0.0,
    confidence_threshold: float = 0.85,
    config: Optional[dict[str, Any]] = None,
) -> CriticAgent:
    """Factory function to create a critic agent."""
    agent = CriticAgent(
        model_name=model_name,
        provider_name=provider_name,
        temperature=temperature,
        confidence_threshold=confidence_threshold,
        config=config,
    )
    await agent.initialize()
    return agent


__all__ = [
    "CriticAgent",
    "create_critic_agent",
    "CriticDecision",
]