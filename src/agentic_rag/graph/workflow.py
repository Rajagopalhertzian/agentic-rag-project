"""LangGraph Workflow for Agentic RAG."""
from __future__ import annotations

from typing import Any, Optional

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from agentic_rag.agents import (
    AgentState,
    initialize_agent_registry,
    agent_registry,
)
from agentic_rag.utils.logging import get_logger

logger = get_logger(__name__)


class AgenticRAGWorkflow:
    """Main workflow orchestrating all agents."""

    def __init__(self, config: Optional[dict[str, Any]] = None):
        self.config = config or {}
        self._agents: dict[str, Any] = {}
        self._graph = None
        self._checkpointer = MemorySaver()

    async def initialize(self) -> None:
        """Initialize all agents and build the graph."""
        # Initialize agent registry
        registry = await initialize_agent_registry(self.config)
        self._agents = {name: registry.get(name) for name in registry.list_agents()}

        # Build the graph
        self._build_graph()

        logger.info("Agentic RAG workflow initialized", agents=list(self._agents.keys()))

    def _build_graph(self) -> None:
        """Build the LangGraph workflow."""
        graph = StateGraph(AgentState)

        # Add nodes for each agent
        graph.add_node("router", self._router_node)
        graph.add_node("planner", self._planner_node)
        graph.add_node("retriever", self._retriever_node)
        graph.add_node("grader", self._grader_node)
        graph.add_node("generator", self._generator_node)
        graph.add_node("critic", self._critic_node)
        graph.add_node("guardrail", self._guardrail_node)

        # Add edges
        graph.add_edge(START, "router")

        # Router decides next step
        graph.add_conditional_edges(
            "router",
            self._route_decision,
            {
                "no_retrieval": "generator",
                "single_step": "retriever",
                "multi_step": "planner",
                "tool_use": "retriever",  # For now, use retriever
            }
        )

        # Planner -> Retriever
        graph.add_edge("planner", "retriever")

        # Retriever -> Grader
        graph.add_edge("retriever", "grader")

        # Grader -> Generator
        graph.add_edge("grader", "generator")

        # Generator -> Critic (reflection loop)
        graph.add_conditional_edges(
            "generator",
            self._should_reflect,
            {
                "reflect": "critic",
                "guardrail": "guardrail",
            }
        )

        # Critic -> Generator (if needs improvement) or Guardrail
        graph.add_conditional_edges(
            "critic",
            self._critic_decision,
            {
                "improve": "generator",
                "guardrail": "guardrail",
            }
        )

        # Guardrail -> END
        graph.add_edge("guardrail", END)

        # Compile with checkpointer
        self._graph = graph.compile(checkpointer=self._checkpointer)

    def _route_decision(self, state: AgentState) -> str:
        """Determine next step based on router decision."""
        route = state.route_decision or "single_step"
        return route

    def _should_reflect(self, state: AgentState) -> str:
        """Determine if reflection is needed."""
        if state.reflection_iteration >= state.max_reflection_iterations:
            return "guardrail"
        return "reflect"

    def _critic_decision(self, state: AgentState) -> str:
        """Determine next step based on critic feedback."""
        if state.needs_reflection and state.reflection_iteration < state.max_reflection_iterations:
            return "improve"
        return "guardrail"

    # Node implementations
    async def _router_node(self, state: AgentState) -> AgentState:
        """Router agent node."""
        router = self._agents["router"]
        result = await router.process(state)

        state.route_decision = result.route
        state.routing_confidence = result.confidence
        state.routing_reasoning = result.reasoning
        state.sub_queries = result.sub_queries

        return state

    async def _planner_node(self, state: AgentState) -> AgentState:
        """Planner agent node."""
        planner = self._agents["planner"]
        result = await planner.process(state)

        state.sub_queries = result.sub_queries
        state.plan = result.plan

        return state

    async def _retriever_node(self, state: AgentState) -> AgentState:
        """Retriever agent node."""
        retriever = self._agents["retriever"]
        result = await retriever.process(state)

        state.retrieval_results = result.retrieval_results
        state.fused_documents = result.documents
        state.retrieval_strategy = result.strategy_used

        return state

    async def _grader_node(self, state: AgentState) -> AgentState:
        """Grader agent node."""
        grader = self._agents["grader"]
        result = await grader.process(state)

        state.graded_documents = result.relevant_documents
        state.relevance_scores = result.relevance_scores

        return state

    async def _generator_node(self, state: AgentState) -> AgentState:
        """Generator agent node."""
        generator = self._agents["generator"]
        result = await generator.process(state)

        state.generated_answer = result.answer
        state.generation_metadata = result.metadata
        state.generation_metadata["citations"] = result.citations
        state.generation_metadata["confidence"] = result.confidence

        return state

    async def _critic_node(self, state: AgentState) -> AgentState:
        """Critic agent node."""
        critic = self._agents["critic"]
        result = await critic.process(state)

        state.reflection_iteration += 1
        state.critic_feedback = result.feedback
        state.critic_score = result.score
        state.needs_reflection = result.needs_improvement

        return state

    async def _guardrail_node(self, state: AgentState) -> AgentState:
        """Guardrail agent node."""
        guardrail = self._agents["guardrail"]
        result = await guardrail.process(state)

        state.guardrail_passed = result.passed
        state.guardrail_issues = result.issues

        if not result.passed:
            state.errors.append(f"Guardrail failed: {', '.join(result.issues)}")
            # Could modify answer here if needed

        return state

    async def run(
        self,
        query: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        config: Optional[dict[str, Any]] = None,
    ) -> AgentState:
        """Run the workflow with a query."""
        if self._graph is None:
            await self.initialize()

        initial_state = AgentState(
            query=query,
            session_id=session_id,
            user_id=user_id,
            conversation_id=conversation_id,
            max_reflection_iterations=self.config.get("max_reflection_iterations", 3),
            metadata=config or {},
        )

        # Run the graph
        final_state = await self._graph.ainvoke(
            initial_state,
            config={"configurable": {"thread_id": session_id or "default"}},
        )

        return final_state

    async def stream(
        self,
        query: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        config: Optional[dict[str, Any]] = None,
    ):
        """Stream the workflow execution."""
        if self._graph is None:
            await self.initialize()

        initial_state = AgentState(
            query=query,
            session_id=session_id,
            user_id=user_id,
            conversation_id=conversation_id,
            max_reflection_iterations=self.config.get("max_reflection_iterations", 3),
            metadata=config or {},
        )

        async for event in self._graph.astream(
            initial_state,
            config={"configurable": {"thread_id": session_id or "default"}},
        ):
            yield event


# Global workflow instance
_workflow: Optional[AgenticRAGWorkflow] = None


async def get_workflow(config: Optional[dict[str, Any]] = None) -> AgenticRAGWorkflow:
    """Get or create the global workflow instance."""
    global _workflow
    if _workflow is None:
        _workflow = AgenticRAGWorkflow(config)
        await _workflow.initialize()
    return _workflow


async def run_query(
    query: str,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
) -> AgentState:
    """Convenience function to run a query."""
    workflow = await get_workflow(config)
    return await workflow.run(query, session_id, user_id, conversation_id, config)


__all__ = [
    "AgenticRAGWorkflow",
    "get_workflow",
    "run_query",
]