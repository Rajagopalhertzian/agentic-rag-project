"""Agents Module - Unified access to all agents."""
from __future__ import annotations

from typing import Any, Optional

from agentic_rag.agents.base import BaseAgent
from agentic_rag.agents.state import (
    AgentState,
    RouterOutput,
    PlannerOutput,
    RetrieverOutput,
    GraderOutput,
    GeneratorOutput,
    CriticOutput,
    GuardrailOutput,
)

# Lazy imports
_RouterAgent = None
_PlannerAgent = None
_RetrieverAgent = None
_GraderAgent = None
_GeneratorAgent = None
_CriticAgent = None
_GuardrailAgent = None


def _get_router_agent():
    global _RouterAgent
    if _RouterAgent is None:
        from agentic_rag.agents.router import RouterAgent
        _RouterAgent = RouterAgent
    return _RouterAgent


def _get_planner_agent():
    global _PlannerAgent
    if _PlannerAgent is None:
        from agentic_rag.agents.planner import PlannerAgent
        _PlannerAgent = PlannerAgent
    return _PlannerAgent


def _get_retriever_agent():
    global _RetrieverAgent
    if _RetrieverAgent is None:
        from agentic_rag.agents.retriever_agent import RetrieverAgent
        _RetrieverAgent = RetrieverAgent
    return _RetrieverAgent


def _get_grader_agent():
    global _GraderAgent
    if _GraderAgent is None:
        from agentic_rag.agents.grader import GraderAgent
        _GraderAgent = GraderAgent
    return _GraderAgent


def _get_generator_agent():
    global _GeneratorAgent
    if _GeneratorAgent is None:
        from agentic_rag.agents.generator import GeneratorAgent
        _GeneratorAgent = GeneratorAgent
    return _GeneratorAgent


def _get_critic_agent():
    global _CriticAgent
    if _CriticAgent is None:
        from agentic_rag.agents.critic import CriticAgent
        _CriticAgent = CriticAgent
    return _CriticAgent


def _get_guardrail_agent():
    global _GuardrailAgent
    if _GuardrailAgent is None:
        from agentic_rag.agents.guardrail import GuardrailAgent
        _GuardrailAgent = GuardrailAgent
    return _GuardrailAgent


class AgentRegistry:
    """Registry for managing agent instances."""

    def __init__(self):
        self._agents: dict[str, BaseAgent] = {}

    def register(self, name: str, agent: BaseAgent) -> None:
        """Register an agent."""
        self._agents[name] = agent

    def get(self, name: str) -> BaseAgent:
        """Get an agent by name."""
        if name not in self._agents:
            raise ValueError(f"Agent not found: {name}")
        return self._agents[name]

    def list_agents(self) -> list[str]:
        """List all registered agents."""
        return list(self._agents.keys())


# Global registry instance
agent_registry = AgentRegistry()


async def create_agent_pipeline(
    config: Optional[dict[str, Any]] = None,
) -> dict[str, BaseAgent]:
    """Create all agents for the pipeline."""
    cfg = config or {}

    agents = {}

    # Router
    RouterAgent = _get_router_agent()
    agents["router"] = await RouterAgent(
        model_name=cfg.get("router_model"),
        provider_name=cfg.get("router_provider"),
        temperature=cfg.get("router_temperature", 0.0),
        confidence_threshold=cfg.get("router_confidence_threshold", 0.7),
    ).initialize() or RouterAgent(
        model_name=cfg.get("router_model"),
        provider_name=cfg.get("router_provider"),
        temperature=cfg.get("router_temperature", 0.0),
        confidence_threshold=cfg.get("router_confidence_threshold", 0.7),
    )

    # Planner
    PlannerAgent = _get_planner_agent()
    agents["planner"] = await PlannerAgent(
        model_name=cfg.get("planner_model"),
        provider_name=cfg.get("planner_provider"),
        temperature=cfg.get("planner_temperature", 0.3),
        max_sub_queries=cfg.get("planner_max_sub_queries", 5),
    ).initialize() or PlannerAgent(
        model_name=cfg.get("planner_model"),
        provider_name=cfg.get("planner_provider"),
        temperature=cfg.get("planner_temperature", 0.3),
        max_sub_queries=cfg.get("planner_max_sub_queries", 5),
    )

    # Retriever
    RetrieverAgent = _get_retriever_agent()
    agents["retriever"] = await RetrieverAgent(
        retriever_name=cfg.get("retriever_name", "primary"),
    ).initialize() or RetrieverAgent(
        retriever_name=cfg.get("retriever_name", "primary"),
    )

    # Grader
    GraderAgent = _get_grader_agent()
    agents["grader"] = await GraderAgent(
        model_name=cfg.get("grader_model"),
        provider_name=cfg.get("grader_provider"),
        temperature=cfg.get("grader_temperature", 0.0),
        relevance_threshold=cfg.get("grader_relevance_threshold", 0.6),
    ).initialize() or GraderAgent(
        model_name=cfg.get("grader_model"),
        provider_name=cfg.get("grader_provider"),
        temperature=cfg.get("grader_temperature", 0.0),
        relevance_threshold=cfg.get("grader_relevance_threshold", 0.6),
    )

    # Generator
    GeneratorAgent = _get_generator_agent()
    agents["generator"] = await GeneratorAgent(
        model_name=cfg.get("generator_model"),
        provider_name=cfg.get("generator_provider"),
        temperature=cfg.get("generator_temperature", 0.3),
    ).initialize() or GeneratorAgent(
        model_name=cfg.get("generator_model"),
        provider_name=cfg.get("generator_provider"),
        temperature=cfg.get("generator_temperature", 0.3),
    )

    # Critic
    CriticAgent = _get_critic_agent()
    agents["critic"] = await CriticAgent(
        model_name=cfg.get("critic_model"),
        provider_name=cfg.get("critic_provider"),
        temperature=cfg.get("critic_temperature", 0.0),
        confidence_threshold=cfg.get("critic_confidence_threshold", 0.85),
    ).initialize() or CriticAgent(
        model_name=cfg.get("critic_model"),
        provider_name=cfg.get("critic_provider"),
        temperature=cfg.get("critic_temperature", 0.0),
        confidence_threshold=cfg.get("critic_confidence_threshold", 0.85),
    )

    # Guardrail
    GuardrailAgent = _get_guardrail_agent()
    agents["guardrail"] = await GuardrailAgent(
        model_name=cfg.get("guardrail_model"),
        provider_name=cfg.get("guardrail_provider"),
        temperature=cfg.get("guardrail_temperature", 0.0),
    ).initialize() or GuardrailAgent(
        model_name=cfg.get("guardrail_model"),
        provider_name=cfg.get("guardrail_provider"),
        temperature=cfg.get("guardrail_temperature", 0.0),
    )

    return agents


async def initialize_agent_registry(config: Optional[dict[str, Any]] = None) -> AgentRegistry:
    """Initialize the agent registry with all agents."""
    registry = AgentRegistry()
    agents = await create_agent_pipeline(config)

    for name, agent in agents.items():
        registry.register(name, agent)

    return registry


__all__ = [
    "BaseAgent",
    "AgentState",
    "RouterOutput",
    "PlannerOutput",
    "RetrieverOutput",
    "GraderOutput",
    "GeneratorOutput",
    "CriticOutput",
    "GuardrailOutput",
    "AgentRegistry",
    "agent_registry",
    "create_agent_pipeline",
    "initialize_agent_registry",
]