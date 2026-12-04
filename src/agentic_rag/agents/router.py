"""Router Agent - Determines retrieval strategy for queries."""
from __future__ import annotations

from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentic_rag.agents.base import BaseAgent
from agentic_rag.agents.state import AgentState, RouterOutput
from agentic_rag.utils.logging import get_logger

logger = get_logger(__name__)


class RouterDecision(BaseModel):
    """Structured output for router decision."""
    route: str = Field(description="Route type: no_retrieval, single_step, multi_step, tool_use")
    confidence: float = Field(description="Confidence score 0-1", ge=0.0, le=1.0)
    reasoning: str = Field(description="Reasoning for the decision")
    sub_queries: list[str] = Field(default_factory=list, description="Sub-queries for multi-step")


class RouterAgent(BaseAgent[RouterOutput]):
    """Router agent that classifies queries and determines retrieval strategy."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        provider_name: Optional[str] = None,
        temperature: float = 0.0,
        confidence_threshold: float = 0.7,
        config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            name="Router",
            model_name=model_name,
            provider_name=provider_name,
            temperature=temperature,
            config=config,
        )
        self.confidence_threshold = confidence_threshold

    async def process(self, state: AgentState) -> RouterOutput:
        """Process the query and determine routing strategy."""
        query = state.query

        system_prompt = self._create_system_prompt("""
Your task is to analyze the user's query and determine the best retrieval strategy.

ROUTE TYPES:
1. no_retrieval - Query can be answered directly without retrieval (greetings, simple facts, meta-questions)
2. single_step - Simple factual query needing one retrieval (direct lookup, definition, simple fact)
3. multi_step - Complex query needing multiple retrievals or reasoning (comparison, multi-hop, synthesis)
4. tool_use - Query requires external tools (calculations, current data, API calls)

Consider:
- Query complexity and scope
- Whether it needs factual grounding
- Whether multiple aspects need investigation
- Whether external tools are needed

Return structured output with route, confidence, reasoning, and sub_queries (for multi_step).
""")

        user_prompt = f"""Analyze this query and determine the retrieval strategy:

Query: "{query}"

Return your decision as structured output."""

        llm = self.get_llm()
        structured_llm = llm.with_structured_output(RouterDecision)

        try:
            result = await structured_llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])

            # Validate route
            valid_routes = ["no_retrieval", "single_step", "multi_step", "tool_use"]
            route = result.route if result.route in valid_routes else "single_step"

            # Adjust confidence based on threshold
            confidence = max(0.0, min(1.0, result.confidence))

            output = RouterOutput(
                route=route,
                confidence=confidence,
                reasoning=result.reasoning,
                sub_queries=result.sub_queries if route == "multi_step" else [],
            )

            logger.info("Routing decision",
                       route=output.route,
                       confidence=output.confidence,
                       query=query[:100])

            return output

        except Exception as e:
            logger.error("Router failed", error=str(e), query=query[:100])
            # Fallback to single_step
            return RouterOutput(
                route="single_step",
                confidence=0.5,
                reasoning=f"Router error, defaulting to single_step: {e}",
                sub_queries=[],
            )


async def create_router_agent(
    model_name: Optional[str] = None,
    provider_name: Optional[str] = None,
    temperature: float = 0.0,
    confidence_threshold: float = 0.7,
    config: Optional[dict[str, Any]] = None,
) -> RouterAgent:
    """Factory function to create a router agent."""
    agent = RouterAgent(
        model_name=model_name,
        provider_name=provider_name,
        temperature=temperature,
        confidence_threshold=confidence_threshold,
        config=config,
    )
    await agent.initialize()
    return agent


__all__ = [
    "RouterAgent",
    "create_router_agent",
    "RouterDecision",
]