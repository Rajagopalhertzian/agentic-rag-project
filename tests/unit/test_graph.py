import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agentic_rag.graph.workflow import AgenticRAGWorkflow
from agentic_rag.agents.state import AgentState, RouterOutput, PlannerOutput, GraderOutput, GeneratorOutput, CriticOutput, GuardrailOutput, RetrieverOutput
from agentic_rag.vectorstores.base import VectorDocument
from agentic_rag.retrieval.base import RetrievalResult


class TestAgenticRAGWorkflow:
    @pytest.fixture
    def mock_agent_registry(self):
        """Mock the agent registry initialization."""
        with patch("agentic_rag.graph.workflow.initialize_agent_registry") as mock_init:
            mock_registry = MagicMock()
            mock_registry.list_agents.return_value = [
                "router", "planner", "retriever", "grader",
                "generator", "critic", "guardrail"
            ]

            # Create mock agents
            mock_router = AsyncMock()
            mock_router.process = AsyncMock()

            mock_planner = AsyncMock()
            mock_planner.process = AsyncMock()

            mock_retriever = AsyncMock()
            mock_retriever.process = AsyncMock()

            mock_grader = AsyncMock()
            mock_grader.process = AsyncMock()

            mock_generator = AsyncMock()
            mock_generator.process = AsyncMock()

            mock_critic = AsyncMock()
            mock_critic.process = AsyncMock()

            mock_guardrail = AsyncMock()
            mock_guardrail.process = AsyncMock()

            mock_registry.get.side_effect = lambda name: {
                "router": mock_router,
                "planner": mock_planner,
                "retriever": mock_retriever,
                "grader": mock_grader,
                "generator": mock_generator,
                "critic": mock_critic,
                "guardrail": mock_guardrail,
            }[name]

            mock_init.return_value = mock_registry

            yield {
                "registry": mock_registry,
                "router": mock_router,
                "planner": mock_planner,
                "retriever": mock_retriever,
                "grader": mock_grader,
                "generator": mock_generator,
                "critic": mock_critic,
                "guardrail": mock_guardrail,
            }

    @pytest.fixture
    def workflow(self, mock_agent_registry):
        """Create workflow with mocked agents."""
        wf = AgenticRAGWorkflow()
        return wf

    @pytest.mark.asyncio
    async def test_workflow_initialization(self, workflow, mock_agent_registry):
        """Test workflow initializes correctly."""
        await workflow.initialize()
        assert workflow._graph is not None
        assert workflow._checkpointer is not None

    @pytest.mark.asyncio
    async def test_route_no_retrieval(self, workflow, mock_agent_registry):
        """Test workflow routes to no_retrieval."""
        mock_agent_registry["router"].process.return_value = RouterOutput(
            route="no_retrieval",
            confidence=0.9,
            reasoning="General knowledge question"
        )
        mock_agent_registry["generator"].process.return_value = GeneratorOutput(
            answer="General answer",
            citations=[],
            confidence=0.8
        )
        mock_agent_registry["critic"].process.return_value = CriticOutput(
            score=0.9,
            feedback="Good",
            needs_improvement=False,
            specific_issues=[]
        )
        mock_agent_registry["guardrail"].process.return_value = GuardrailOutput(
            passed=True,
            issues=[],
            reasoning="Safe"
        )

        await workflow.initialize()
        result = await workflow.run("What is 2+2?")

        assert result["generated_answer"] is not None
        mock_agent_registry["router"].process.assert_called_once()
        mock_agent_registry["retriever"].process.assert_not_called()

    @pytest.mark.asyncio
    async def test_route_retrieve(self, workflow, mock_agent_registry):
        """Test workflow routes to retrieve."""
        mock_agent_registry["router"].process.return_value = RouterOutput(
            route="single_step",
            confidence=0.9,
            reasoning="Factual query"
        )
        mock_agent_registry["retriever"].process.return_value = RetrieverOutput(
            documents=[VectorDocument(id="1", vector=[0.1], payload={"content": "ML is..."})],
            retrieval_results=[RetrievalResult(
                documents=[VectorDocument(id="1", vector=[0.1], payload={"content": "ML is..."})],
                total_count=1,
                query_time_ms=5.0,
                retriever_name="vector"
            )],
            strategy_used="vector"
        )
        mock_agent_registry["grader"].process.return_value = GraderOutput(
            relevant_documents=[VectorDocument(id="1", vector=[0.1], payload={"content": "ML is..."})],
            relevance_scores={"1": 0.9},
            reasoning="Relevant"
        )
        mock_agent_registry["generator"].process.return_value = GeneratorOutput(
            answer="ML is...",
            citations=[{"doc_id": "1", "text": "ML is..."}],
            confidence=0.9
        )
        mock_agent_registry["critic"].process.return_value = CriticOutput(
            score=0.9,
            feedback="Good",
            needs_improvement=False,
            specific_issues=[]
        )
        mock_agent_registry["guardrail"].process.return_value = GuardrailOutput(
            passed=True,
            issues=[],
            reasoning="Safe"
        )

        await workflow.initialize()
        result = await workflow.run("What is ML?")

        assert result["generated_answer"] is not None
        mock_agent_registry["retriever"].process.assert_called_once()

    @pytest.mark.asyncio
    async def test_route_multi_step(self, workflow, mock_agent_registry):
        """Test workflow routes to multi_step with planner."""
        mock_agent_registry["router"].process.return_value = RouterOutput(
            route="multi_step",
            confidence=0.9,
            reasoning="Complex query"
        )
        mock_agent_registry["planner"].process.return_value = PlannerOutput(
            sub_queries=["What is ML?", "What is DL?"],
            plan="Search for both",
            reasoning="Decompose"
        )
        mock_agent_registry["retriever"].process.return_value = RetrieverOutput(
            documents=[VectorDocument(id="1", vector=[0.1], payload={"content": "ML is..."})],
            retrieval_results=[RetrievalResult(
                documents=[VectorDocument(id="1", vector=[0.1], payload={"content": "ML is..."})],
                total_count=1,
                query_time_ms=5.0,
                retriever_name="vector"
            )],
            strategy_used="vector"
        )
        mock_agent_registry["grader"].process.return_value = GraderOutput(
            relevant_documents=[VectorDocument(id="1", vector=[0.1], payload={"content": "ML is..."})],
            relevance_scores={"1": 0.9},
            reasoning="Relevant"
        )
        mock_agent_registry["generator"].process.return_value = GeneratorOutput(
            answer="ML and DL...",
            citations=[{"doc_id": "1", "text": "ML is..."}],
            confidence=0.9
        )
        mock_agent_registry["critic"].process.return_value = CriticOutput(
            score=0.9,
            feedback="Good",
            needs_improvement=False,
            specific_issues=[]
        )
        mock_agent_registry["guardrail"].process.return_value = GuardrailOutput(
            passed=True,
            issues=[],
            reasoning="Safe"
        )

        await workflow.initialize()
        result = await workflow.run("Compare ML and DL")

        assert result["generated_answer"] is not None
        mock_agent_registry["planner"].process.assert_called_once()

    @pytest.mark.asyncio
    async def test_reflection_loop(self, workflow, mock_agent_registry):
        """Test reflection loop with critic feedback."""
        mock_agent_registry["router"].process.return_value = RouterOutput(
            route="single_step",
            confidence=0.9,
            reasoning="Factual query"
        )
        mock_agent_registry["retriever"].process.return_value = RetrieverOutput(
            documents=[VectorDocument(id="1", vector=[0.1], payload={"content": "ML is..."})],
            retrieval_results=[RetrievalResult(
                documents=[VectorDocument(id="1", vector=[0.1], payload={"content": "ML is..."})],
                total_count=1,
                query_time_ms=5.0,
                retriever_name="vector"
            )],
            strategy_used="vector"
        )
        mock_agent_registry["grader"].process.return_value = GraderOutput(
            relevant_documents=[VectorDocument(id="1", vector=[0.1], payload={"content": "ML is..."})],
            relevance_scores={"1": 0.9},
            reasoning="Relevant"
        )
        mock_agent_registry["generator"].process.return_value = GeneratorOutput(
            answer="ML is...",
            citations=[{"doc_id": "1", "text": "ML is..."}],
            confidence=0.9
        )
        # First critic says needs improvement, second says good
        mock_agent_registry["critic"].process.side_effect = [
            CriticOutput(
                score=0.6,
                feedback="Needs more detail",
                needs_improvement=True,
                specific_issues=["Add examples"]
            ),
            CriticOutput(
                score=0.9,
                feedback="Good",
                needs_improvement=False,
                specific_issues=[]
            )
        ]
        mock_agent_registry["guardrail"].process.return_value = GuardrailOutput(
            passed=True,
            issues=[],
            reasoning="Safe"
        )

        await workflow.initialize()
        result = await workflow.run("What is ML?")

        assert result["generated_answer"] is not None
        # Should have called critic twice (reflection loop)
        assert mock_agent_registry["critic"].process.call_count == 2

    @pytest.mark.asyncio
    async def test_guardrail_blocks_unsafe(self, workflow, mock_agent_registry):
        """Test guardrail blocks unsafe content."""
        mock_agent_registry["router"].process.return_value = RouterOutput(
            route="no_retrieval",
            confidence=0.9,
            reasoning="General"
        )
        mock_agent_registry["generator"].process.return_value = GeneratorOutput(
            answer="Unsafe content",
            citations=[],
            confidence=0.8
        )
        mock_agent_registry["critic"].process.return_value = CriticOutput(
            score=0.9,
            feedback="Good",
            needs_improvement=False,
            specific_issues=[]
        )
        mock_agent_registry["guardrail"].process.return_value = GuardrailOutput(
            passed=False,
            issues=["pii_detected"],
            reasoning="Contains PII"
        )

        await workflow.initialize()
        result = await workflow.run("My SSN is 123-45-6789")

        # Should have guardrail violation
        assert result["guardrail_passed"] is False
        assert "pii_detected" in result["guardrail_issues"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])