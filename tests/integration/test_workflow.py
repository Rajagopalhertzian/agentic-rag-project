import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agentic_rag.graph.workflow import AgenticRAGWorkflow
from agentic_rag.agents.state import AgentState, RouterOutput, GeneratorOutput, CriticOutput, GuardrailOutput


class TestWorkflowIntegration:
    @pytest.fixture
    def workflow(self):
        """Create real workflow for integration testing."""
        return AgenticRAGWorkflow()

    @pytest.mark.asyncio
    async def test_full_query_pipeline(self, workflow):
        """Test full query pipeline with mocked external services."""
        with patch("agentic_rag.graph.workflow.initialize_agent_registry") as mock_init_registry:
            # Create mock registry
            mock_registry = MagicMock()
            mock_registry.list_agents.return_value = [
                "router", "planner", "retriever", "grader",
                "generator", "critic", "guardrail"
            ]

            # Create mock agents
            mock_router = AsyncMock()
            mock_router.process = AsyncMock(return_value=RouterOutput(
                route="no_retrieval",
                confidence=0.9,
                reasoning="General knowledge"
            ))

            mock_planner = AsyncMock()
            mock_planner.process = AsyncMock()

            mock_retriever = AsyncMock()
            mock_retriever.process = AsyncMock()

            mock_grader = AsyncMock()
            mock_grader.process = AsyncMock()

            mock_generator = AsyncMock()
            mock_generator.process = AsyncMock(return_value=GeneratorOutput(
                answer="Machine learning is a subset of AI...",
                citations=[],
                confidence=0.85,
                metadata={}
            ))

            mock_critic = AsyncMock()
            mock_critic.process = AsyncMock(return_value=CriticOutput(
                score=0.9,
                feedback="Accurate answer",
                needs_improvement=False,
                specific_issues=[]
            ))

            mock_guardrail = AsyncMock()
            mock_guardrail.process = AsyncMock(return_value=GuardrailOutput(
                passed=True,
                issues=[],
                reasoning="Safe content"
            ))

            mock_registry.get.side_effect = lambda name: {
                "router": mock_router,
                "planner": mock_planner,
                "retriever": mock_retriever,
                "grader": mock_grader,
                "generator": mock_generator,
                "critic": mock_critic,
                "guardrail": mock_guardrail,
            }[name]

            mock_init_registry.return_value = mock_registry

            await workflow.initialize()
            result = await workflow.run("What is machine learning?")

            assert result["generated_answer"] is not None
            assert "machine learning" in result["generated_answer"].lower()
            assert result["reflection_iteration"] >= 1

    @pytest.mark.asyncio
    async def test_conversation_context(self, workflow):
        """Test conversation context handling."""
        with patch("agentic_rag.graph.workflow.initialize_agent_registry") as mock_init_registry:
            # Create mock registry
            mock_registry = MagicMock()
            mock_registry.list_agents.return_value = [
                "router", "planner", "retriever", "grader",
                "generator", "critic", "guardrail"
            ]

            # Create mock agents
            mock_router = AsyncMock()
            mock_router.process = AsyncMock(return_value=RouterOutput(
                route="no_retrieval",
                confidence=0.9,
                reasoning="Follow-up question"
            ))

            mock_planner = AsyncMock()
            mock_planner.process = AsyncMock()

            mock_retriever = AsyncMock()
            mock_retriever.process = AsyncMock()

            mock_grader = AsyncMock()
            mock_grader.process = AsyncMock()

            mock_generator = AsyncMock()
            mock_generator.process = AsyncMock(return_value=GeneratorOutput(
                answer="As mentioned, ML is...",
                citations=[],
                confidence=0.85,
                metadata={}
            ))

            mock_critic = AsyncMock()
            mock_critic.process = AsyncMock(return_value=CriticOutput(
                score=0.9,
                feedback="Good follow-up",
                needs_improvement=False,
                specific_issues=[]
            ))

            mock_guardrail = AsyncMock()
            mock_guardrail.process = AsyncMock(return_value=GuardrailOutput(
                passed=True,
                issues=[],
                reasoning="Safe"
            ))

            mock_registry.get.side_effect = lambda name: {
                "router": mock_router,
                "planner": mock_planner,
                "retriever": mock_retriever,
                "grader": mock_grader,
                "generator": mock_generator,
                "critic": mock_critic,
                "guardrail": mock_guardrail,
            }[name]

            mock_init_registry.return_value = mock_registry

            await workflow.initialize()

            # First query
            result1 = await workflow.run("What is ML?", conversation_id="conv-1")

            # Follow-up query
            result2 = await workflow.run("Can you elaborate?", conversation_id="conv-1")

            assert result1["generated_answer"] is not None
            assert result2["generated_answer"] is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])