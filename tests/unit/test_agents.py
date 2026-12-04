import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agentic_rag.agents.state import (
    AgentState,
    RouterOutput,
    PlannerOutput,
    GraderOutput,
    GeneratorOutput,
    CriticOutput,
    GuardrailOutput,
    RetrieverOutput,
)
from agentic_rag.vectorstores.base import VectorDocument
from agentic_rag.retrieval.base import RetrievalResult


class TestAgentState:
    def test_agent_state_creation(self):
        """Test AgentState creation."""
        state = AgentState(
            query="test query",
            session_id="test-session",
            user_id="user-123"
        )
        assert state.query == "test query"
        assert state.session_id == "test-session"
        assert state.user_id == "user-123"

    def test_agent_state_defaults(self):
        """Test AgentState defaults."""
        state = AgentState(query="test")
        assert state.query == "test"
        assert state.route_decision is None
        assert state.routing_confidence == 0.0
        assert state.sub_queries == []
        assert state.reflection_iteration == 0
        assert state.max_reflection_iterations == 3
        assert state.guardrail_passed is True
        assert state.messages == []


class TestRouterOutput:
    def test_router_output_creation(self):
        """Test RouterOutput creation."""
        output = RouterOutput(
            route="single_step",
            confidence=0.9,
            reasoning="Test query needs retrieval"
        )
        assert output.route == "single_step"
        assert output.confidence == 0.9
        assert output.reasoning == "Test query needs retrieval"
        assert output.sub_queries == []

    def test_router_output_routes(self):
        """Test all valid route types."""
        for route in ["no_retrieval", "single_step", "multi_step", "tool_use"]:
            output = RouterOutput(route=route, confidence=0.5, reasoning="test")
            assert output.route == route


class TestPlannerOutput:
    def test_planner_output_creation(self):
        """Test PlannerOutput creation."""
        output = PlannerOutput(
            sub_queries=["sub1", "sub2"],
            plan="Search for docs then answer",
            reasoning="Need to break down query"
        )
        assert output.sub_queries == ["sub1", "sub2"]
        assert output.plan == "Search for docs then answer"
        assert output.reasoning == "Need to break down query"


class TestGraderOutput:
    def test_grader_output_creation(self):
        """Test GraderOutput creation."""
        docs = [
            VectorDocument(id="1", vector=[0.1], payload={"content": "Doc 1"}),
            VectorDocument(id="2", vector=[0.2], payload={"content": "Doc 2"})
        ]
        output = GraderOutput(
            relevant_documents=docs,
            relevance_scores={"1": 0.9, "2": 0.7},
            reasoning="Both docs relevant"
        )
        assert len(output.relevant_documents) == 2
        assert output.relevance_scores["1"] == 0.9


class TestGeneratorOutput:
    def test_generator_output_creation(self):
        """Test GeneratorOutput creation."""
        output = GeneratorOutput(
            answer="Test answer",
            citations=[{"doc_id": "1", "text": "source"}],
            confidence=0.95
        )
        assert output.answer == "Test answer"
        assert len(output.citations) == 1
        assert output.confidence == 0.95


class TestCriticOutput:
    def test_critic_output_creation(self):
        """Test CriticOutput creation."""
        output = CriticOutput(
            score=0.8,
            feedback="Good but could be better",
            needs_improvement=True,
            specific_issues=["Missing citation"]
        )
        assert output.score == 0.8
        assert output.feedback == "Good but could be better"
        assert output.needs_improvement is True
        assert "Missing citation" in output.specific_issues


class TestGuardrailOutput:
    def test_guardrail_output_safe(self):
        """Test GuardrailOutput for safe content."""
        output = GuardrailOutput(
            passed=True,
            issues=[],
            reasoning="Content is safe"
        )
        assert output.passed is True
        assert output.issues == []

    def test_guardrail_output_unsafe(self):
        """Test GuardrailOutput for unsafe content."""
        output = GuardrailOutput(
            passed=False,
            issues=["Contains PII"],
            reasoning="Found email address"
        )
        assert output.passed is False
        assert "Contains PII" in output.issues


class TestRetrieverOutput:
    def test_retriever_output_creation(self):
        """Test RetrieverOutput creation."""
        docs = [VectorDocument(id="1", vector=[0.1], payload={"content": "Doc 1"})]
        results = [RetrievalResult(documents=docs, total_count=1, query_time_ms=5.0, retriever_name="vector")]
        output = RetrieverOutput(
            documents=docs,
            retrieval_results=results,
            strategy_used="hybrid"
        )
        assert len(output.documents) == 1
        assert output.strategy_used == "hybrid"


class TestRouterAgent:
    @pytest.fixture
    def mock_llm_provider(self):
        with patch("agentic_rag.models.llm.llm_registry") as mock:
            mock_provider = MagicMock()
            mock_provider.model_name = "test-model"
            mock_provider.ainvoke = AsyncMock(return_value=MagicMock(
                route="single_step",
                confidence=0.9,
                reasoning="Test query needs retrieval",
                sub_queries=[]
            ))
            mock.get.return_value = mock_provider
            yield mock

    @pytest.fixture
    def router_agent(self, mock_llm_provider):
        from agentic_rag.agents.router import RouterAgent
        agent = RouterAgent(provider_name="test")
        agent._llm_provider = mock_llm_provider.get.return_value
        return agent

    @pytest.mark.asyncio
    async def test_router_execute(self, router_agent):
        """Test router agent process."""
        state = AgentState(query="What is AI?")
        result = await router_agent.process(state)
        assert isinstance(result, RouterOutput)


class TestPlannerAgent:
    @pytest.fixture
    def mock_llm_provider(self):
        with patch("agentic_rag.models.llm.llm_registry") as mock:
            mock_provider = MagicMock()
            mock_provider.model_name = "test-model"
            mock_provider.ainvoke = AsyncMock(return_value=MagicMock(
                sub_queries=["sub1", "sub2"],
                plan="Search and answer",
                reasoning="Break down query"
            ))
            mock.get.return_value = mock_provider
            yield mock

    @pytest.fixture
    def planner_agent(self, mock_llm_provider):
        from agentic_rag.agents.planner import PlannerAgent
        agent = PlannerAgent(provider_name="test")
        agent._llm_provider = mock_llm_provider.get.return_value
        return agent

    @pytest.mark.asyncio
    async def test_planner_execute(self, planner_agent):
        """Test planner agent process."""
        state = AgentState(query="What is AI?", sub_queries=[])
        result = await planner_agent.process(state)
        assert isinstance(result, PlannerOutput)


class TestGraderAgent:
    @pytest.fixture
    def mock_llm_provider(self):
        with patch("agentic_rag.models.llm.llm_registry") as mock:
            mock_provider = MagicMock()
            mock_provider.model_name = "test-model"
            mock_provider.ainvoke = AsyncMock(return_value=MagicMock(
                relevant_documents=[],
                relevance_scores={},
                reasoning="All relevant"
            ))
            mock.get.return_value = mock_provider
            yield mock

    @pytest.fixture
    def grader_agent(self, mock_llm_provider):
        from agentic_rag.agents.grader import GraderAgent
        agent = GraderAgent(provider_name="test")
        agent._llm_provider = mock_llm_provider.get.return_value
        return agent

    @pytest.mark.asyncio
    async def test_grader_execute(self, grader_agent):
        """Test grader agent process."""
        state = AgentState(
            query="What is AI?",
            fused_documents=[VectorDocument(id="1", vector=[0.1], payload={"content": "Doc 1"})],
            retrieval_results=[RetrievalResult(documents=[], total_count=0, query_time_ms=5.0, retriever_name="test")]
        )
        result = await grader_agent.process(state)
        assert isinstance(result, GraderOutput)


class TestGeneratorAgent:
    @pytest.fixture
    def mock_llm_provider(self):
        with patch("agentic_rag.models.llm.llm_registry") as mock:
            mock_provider = MagicMock()
            mock_provider.model_name = "test-model"
            mock_provider.ainvoke = AsyncMock(return_value=MagicMock(
                answer="AI is artificial intelligence",
                citations=[],
                confidence=0.9,
                metadata={}
            ))
            mock.get.return_value = mock_provider
            yield mock

    @pytest.fixture
    def generator_agent(self, mock_llm_provider):
        from agentic_rag.agents.generator import GeneratorAgent
        agent = GeneratorAgent(provider_name="test")
        agent._llm_provider = mock_llm_provider.get.return_value
        return agent

    @pytest.mark.asyncio
    async def test_generator_execute(self, generator_agent):
        """Test generator agent process."""
        state = AgentState(
            query="What is AI?",
            graded_documents=[VectorDocument(id="1", vector=[0.1], payload={"content": "AI is artificial intelligence"})]
        )
        result = await generator_agent.process(state)
        assert isinstance(result, GeneratorOutput)


class TestCriticAgent:
    @pytest.fixture
    def mock_llm_provider(self):
        with patch("agentic_rag.models.llm.llm_registry") as mock:
            mock_provider = MagicMock()
            mock_provider.model_name = "test-model"
            mock_provider.ainvoke = AsyncMock(return_value=MagicMock(
                score=0.8,
                feedback="Good answer",
                needs_improvement=False,
                specific_issues=[]
            ))
            mock.get.return_value = mock_provider
            yield mock

    @pytest.fixture
    def critic_agent(self, mock_llm_provider):
        from agentic_rag.agents.critic import CriticAgent
        agent = CriticAgent(provider_name="test")
        agent._llm_provider = mock_llm_provider.get.return_value
        return agent

    @pytest.mark.asyncio
    async def test_critic_execute(self, critic_agent):
        """Test critic agent process."""
        state = AgentState(
            query="What is AI?",
            generated_answer="AI is artificial intelligence"
        )
        result = await critic_agent.process(state)
        assert isinstance(result, CriticOutput)


class TestGuardrailAgent:
    @pytest.fixture
    def mock_llm_provider(self):
        with patch("agentic_rag.models.llm.llm_registry") as mock:
            mock_provider = MagicMock()
            mock_provider.model_name = "test-model"
            # Mock with_structured_output to return a mock that has ainvoke
            mock_structured = MagicMock()
            mock_structured.ainvoke = AsyncMock(return_value=MagicMock(
                passed=True,
                issues=[],
                reasoning="Safe content"
            ))
            mock_provider.with_structured_output.return_value = mock_structured
            mock.get.return_value = mock_provider
            yield mock

    @pytest.fixture
    def guardrail_agent(self, mock_llm_provider):
        from agentic_rag.agents.guardrail import GuardrailAgent
        agent = GuardrailAgent(provider_name="test")
        agent._llm_provider = mock_llm_provider.get.return_value
        return agent

    @pytest.mark.asyncio
    async def test_guardrail_execute_safe(self, guardrail_agent):
        """Test guardrail agent with safe content."""
        state = AgentState(query="What is AI?", generated_answer="AI is artificial intelligence")
        result = await guardrail_agent.process(state)
        assert isinstance(result, GuardrailOutput)
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_guardrail_execute_unsafe(self, guardrail_agent):
        """Test guardrail agent with unsafe content."""
        # Override the mock for this test
        guardrail_agent._llm_provider.with_structured_output.return_value.ainvoke = AsyncMock(
            return_value=MagicMock(
                passed=False,
                issues=["Contains PII"],
                reasoning="Found email"
            )
        )
        state = AgentState(query="What is my email?", generated_answer="Your email is test@example.com")
        result = await guardrail_agent.process(state)
        assert isinstance(result, GuardrailOutput)
        assert result.passed is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])