"""Planner Agent - Decomposes complex queries into sub-queries."""
from __future__ import annotations

from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentic_rag.agents.base import BaseAgent
from agentic_rag.agents.state import AgentState, PlannerOutput
from agentic_rag.utils.logging import get_logger

logger = get_logger(__name__)


class PlannerDecision(BaseModel):
    """Structured output for planner decision."""
    sub_queries: list[str] = Field(description="List of sub-queries to investigate")
    plan: str = Field(description="Overall plan for answering the query")
    reasoning: str = Field(description="Reasoning for the decomposition")


class PlannerAgent(BaseAgent[PlannerOutput]):
    """Planner agent that breaks down complex queries into sub-queries."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        provider_name: Optional[str] = None,
        temperature: float = 0.3,
        max_sub_queries: int = 5,
        config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            name="Planner",
            model_name=model_name,
            provider_name=provider_name,
            temperature=temperature,
            config=config,
        )
        self.max_sub_queries = max_sub_queries

    async def process(self, state: AgentState) -> PlannerOutput:
        """Process the query and create a plan with sub-queries."""
        query = state.query
        routing_reasoning = state.routing_reasoning

        system_prompt = self._create_system_prompt(f"""
Your task is to decompose a complex query into a set of focused sub-queries that can be
investigated independently and then synthesized into a comprehensive answer.

Guidelines:
- Generate up to {self.max_sub_queries} sub-queries
- Each sub-query should be specific and answerable
- Sub-queries should cover different aspects of the original query
- Avoid redundant or overlapping sub-queries
- Order sub-queries logically (dependencies first)
- Provide a clear plan for how to synthesize the results

The router determined this is a multi-step query: {routing_reasoning}
""")

        user_prompt = f"""Decompose this query into sub-queries:

Original Query: "{query}"

Router Reasoning: {routing_reasoning}

Return structured output with sub_queries, plan, and reasoning."""

        llm = self.get_llm()
        structured_llm = llm.with_structured_output(PlannerDecision)

        try:
            result = await structured_llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])

            # Limit sub-queries
            sub_queries = result.sub_queries[:self.max_sub_queries]

            output = PlannerOutput(
                sub_queries=sub_queries,
                plan=result.plan,
                reasoning=result.reasoning,
            )

            logger.info("Planning complete",
                       sub_queries=len(sub_queries),
                       query=query[:100])

            return output

        except Exception as e:
            logger.error("Planner failed", error=str(e), query=query[:100])
            # Fallback: use original query as single sub-query
            return PlannerOutput(
                sub_queries=[query],
                plan="Direct retrieval and answer",
                reasoning=f"Planner error, using fallback: {e}",
            )


async def create_planner_agent(
    model_name: Optional[str] = None,
    provider_name: Optional[str] = None,
    temperature: float = 0.3,
    max_sub_queries: int = 5,
    config: Optional[dict[str, Any]] = None,
) -> PlannerAgent:
    """Factory function to create a planner agent."""
    agent = PlannerAgent(
        model_name=model_name,
        provider_name=provider_name,
        temperature=temperature,
        max_sub_queries=max_sub_queries,
        config=config,
    )
    await agent.initialize()
    return agent


__all__ = [
    "PlannerAgent",
    "create_planner_agent",
    "PlannerDecision",
]