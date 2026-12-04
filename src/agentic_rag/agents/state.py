"""Agent State Models for LangGraph Workflow."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional
from uuid import uuid4

from agentic_rag.vectorstores.base import VectorDocument
from agentic_rag.retrieval.base import RetrievalResult
from langchain_core.messages import BaseMessage


@dataclass
class AgentState:
    """Main state for the agentic RAG workflow."""

    # Request info
    query: str = ""
    session_id: str = field(default_factory=lambda: str(uuid4()))
    user_id: Optional[str] = None
    conversation_id: Optional[str] = None

    # Routing
    route_decision: Optional[str] = None  # "no_retrieval", "single_step", "multi_step", "tool_use"
    routing_confidence: float = 0.0
    routing_reasoning: str = ""

    # Planning
    sub_queries: list[str] = field(default_factory=list)
    plan: Optional[str] = None

    # Retrieval
    retrieval_results: list[RetrievalResult] = field(default_factory=list)
    fused_documents: list[VectorDocument] = field(default_factory=list)
    retrieval_strategy: str = "hybrid"

    # Grading
    graded_documents: list[VectorDocument] = field(default_factory=list)
    relevance_scores: dict[str, float] = field(default_factory=dict)

    # Generation
    generated_answer: str = ""
    generation_metadata: dict[str, Any] = field(default_factory=dict)

    # Reflection/Critic
    reflection_iteration: int = 0
    max_reflection_iterations: int = 3
    critic_feedback: str = ""
    critic_score: float = 0.0
    needs_reflection: bool = False

    # Guardrail
    guardrail_passed: bool = True
    guardrail_issues: list[str] = field(default_factory=list)

    # Messages for conversation
    messages: list[BaseMessage] = field(default_factory=list)

    # Metadata
    metadata: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    # Timing
    start_time: float = 0.0
    end_time: float = 0.0


@dataclass
class RouterOutput:
    """Output from Router agent."""
    route: Literal["no_retrieval", "single_step", "multi_step", "tool_use"]
    confidence: float
    reasoning: str
    sub_queries: list[str] = field(default_factory=list)


@dataclass
class PlannerOutput:
    """Output from Planner agent."""
    sub_queries: list[str]
    plan: str
    reasoning: str


@dataclass
class RetrieverOutput:
    """Output from Retriever agent."""
    documents: list[VectorDocument]
    retrieval_results: list[RetrievalResult]
    strategy_used: str


@dataclass
class GraderOutput:
    """Output from Grader agent."""
    relevant_documents: list[VectorDocument]
    relevance_scores: dict[str, float]
    reasoning: str


@dataclass
class GeneratorOutput:
    """Output from Generator agent."""
    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CriticOutput:
    """Output from Critic agent."""
    score: float
    feedback: str
    needs_improvement: bool
    specific_issues: list[str] = field(default_factory=list)


@dataclass
class GuardrailOutput:
    """Output from Guardrail agent."""
    passed: bool
    issues: list[str] = field(default_factory=list)
    reasoning: str = ""


__all__ = [
    "AgentState",
    "RouterOutput",
    "PlannerOutput",
    "RetrieverOutput",
    "GraderOutput",
    "GeneratorOutput",
    "CriticOutput",
    "GuardrailOutput",
]