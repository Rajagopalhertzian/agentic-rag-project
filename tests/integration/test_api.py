import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from httpx import AsyncClient, ASGITransport

from agentic_rag.api.main import app
from agentic_rag.agents.state import AgentState


class TestAPIEndpoints:
    @pytest.fixture
    def mock_run_query(self):
        with patch("agentic_rag.api.main.run_query") as mock:
            yield mock

    @pytest.fixture
    def mock_workflow(self):
        with patch("agentic_rag.api.main._workflow", new_callable=MagicMock) as mock:
            yield mock

    @pytest.fixture
    async def client(self):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac

    @pytest.mark.asyncio
    async def test_health_endpoint(self, client):
        """Test health check endpoint."""
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data

    @pytest.mark.asyncio
    async def test_query_endpoint(self, client, mock_run_query):
        """Test query endpoint."""
        from agentic_rag.agents.state import AgentState
        mock_result = AgentState(
            query="What is ML?",
            generated_answer="Test answer",
            generation_metadata={"citations": [{"doc_id": "1", "text": "source"}], "confidence": 0.9},
            guardrail_passed=True,
            route_decision="no_retrieval",
            retrieval_strategy=None,
            fused_documents=[],
            graded_documents=[],
            reflection_iteration=1,
            errors=[]
        )
        mock_run_query.return_value = mock_result

        response = await client.post(
            "/query",
            json={"query": "What is ML?", "conversation_id": "test-1"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "Test answer"
        assert data["confidence"] == 0.9

    @pytest.mark.asyncio
    async def test_query_endpoint_stream(self, client, mock_workflow):
        """Test streaming query endpoint."""
        async def mock_stream():
            yield {"router": {"route_decision": "no_retrieval"}}
            yield {"generator": {"generated_answer": "Test answer"}}
            yield {"guardrail": {"guardrail_passed": True}}
            yield {"__end__": {}}

        mock_workflow.stream.return_value = mock_stream()
        mock_workflow.__bool__ = lambda self: True  # Make _workflow truthy

        response = await client.post(
            "/query/stream",
            json={"query": "What is ML?", "conversation_id": "test-1"}
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/x-ndjson"

    @pytest.mark.asyncio
    async def test_query_validation(self, client):
        """Test query validation."""
        response = await client.post("/query", json={})
        assert response.status_code == 422

        response = await client.post("/query", json={"query": ""})
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_query_with_filters(self, client, mock_run_query):
        """Test query with filters."""
        from agentic_rag.agents.state import AgentState
        mock_result = AgentState(
            query="What is ML?",
            generated_answer="Filtered answer",
            generation_metadata={"citations": [], "confidence": 0.8},
            guardrail_passed=True,
            route_decision="single_step",
            retrieval_strategy="vector",
            fused_documents=[],
            graded_documents=[],
            reflection_iteration=1,
            errors=[]
        )
        mock_run_query.return_value = mock_result

        response = await client.post(
            "/query",
            json={
                "query": "What is ML?",
                "filters": {"category": "tech"},
                "top_k": 5
            }
        )
        assert response.status_code == 200


if __name__ == "__main__":
    pytest.main([__file__, "-v"])