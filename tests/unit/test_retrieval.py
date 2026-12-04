import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agentic_rag.retrieval.base import RetrievalQuery, RetrievalResult, BaseRetriever
from agentic_rag.vectorstores.base import VectorDocument, SearchResult
from agentic_rag.retrieval import RetrievalMode, create_retriever


class TestRetrievalQuery:
    def test_retrieval_query_creation(self):
        """Test RetrievalQuery creation."""
        query = RetrievalQuery(
            text="test query",
            limit=10,
            filters={"category": "tech"}
        )
        assert query.text == "test query"
        assert query.limit == 10
        assert query.filters == {"category": "tech"}

    def test_retrieval_query_defaults(self):
        """Test RetrievalQuery defaults."""
        query = RetrievalQuery(text="test")
        assert query.limit == 10
        assert query.filters is None
        assert query.query_vector is None


class TestRetrievalResult:
    def test_retrieval_result_creation(self):
        """Test RetrievalResult creation."""
        docs = [
            VectorDocument(id="1", vector=[0.1], payload={"content": "Doc 1"}),
            VectorDocument(id="2", vector=[0.2], payload={"content": "Doc 2"})
        ]
        result = RetrievalResult(
            documents=docs,
            total_count=2,
            query_time_ms=5.5,
            retriever_name="vector"
        )
        assert len(result.documents) == 2
        assert result.total_count == 2
        assert result.query_time_ms == 5.5
        assert result.retriever_name == "vector"


class TestVectorRetriever:
    @pytest.fixture
    def mock_vector_store(self):
        with patch("agentic_rag.retrieval.vector.get_vector_store") as mock:
            yield mock

    @pytest.fixture
    def mock_embedding(self):
        with patch("agentic_rag.retrieval.vector.embedding_registry") as mock:
            mock_model = MagicMock()
            mock_model.aembed_query = AsyncMock(return_value=[0.1, 0.2, 0.3])
            mock_model.model_name = "test-model"
            mock.get.return_value = mock_model
            yield mock

    @pytest.fixture
    def vector_retriever(self, mock_vector_store, mock_embedding):
        from agentic_rag.retrieval.vector import VectorRetriever
        mock_store = AsyncMock()
        mock_vector_store.return_value = mock_store
        retriever = VectorRetriever(
            name="test_vector",
            collection_name="test",
            embedding_provider="test-provider"
        )
        retriever._vector_store = mock_store
        retriever._embedding_provider = mock_embedding.get.return_value
        return retriever

    @pytest.mark.asyncio
    async def test_retrieve(self, vector_retriever):
        """Test vector retrieval."""
        mock_search_result = SearchResult(
            documents=[
                VectorDocument(id="1", vector=[0.1], payload={"content": "Doc 1"}, score=0.9),
                VectorDocument(id="2", vector=[0.2], payload={"content": "Doc 2"}, score=0.8)
            ],
            total_count=2,
            query_time_ms=5.0
        )
        vector_retriever._vector_store.search.return_value = mock_search_result

        query = RetrievalQuery(text="test", limit=2)
        results = await vector_retriever.retrieve(query)

        assert len(results.documents) == 2
        assert results.total_count == 2
        assert results.retriever_name == "test_vector"


class TestBM25Retriever:
    @pytest.fixture
    def bm25_retriever(self):
        from agentic_rag.retrieval.keyword import BM25Retriever
        with patch("agentic_rag.retrieval.keyword.get_vector_store") as mock_get_store:
            mock_store = AsyncMock()
            mock_store.scroll.return_value = []
            mock_get_store.return_value = mock_store

            retriever = BM25Retriever(index_path=None)
            # Manually set up the BM25 index
            from rank_bm25 import BM25Okapi

            retriever._documents = [
                {"id": "1", "payload": {"content": "Doc 1"}, "text": "Doc 1"},
                {"id": "2", "payload": {"content": "Doc 2"}, "text": "Doc 2"},
                {"id": "3", "payload": {"content": "Doc 3"}, "text": "Doc 3"}
            ]
            retriever._corpus_tokens = [
                ["doc", "1"],
                ["doc", "2"],
                ["doc", "3"]
            ]
            retriever._id_to_idx = {"1": 0, "2": 1, "3": 2}
            retriever._bm25 = BM25Okapi(retriever._corpus_tokens)
            return retriever

    @pytest.mark.asyncio
    async def test_retrieve(self, bm25_retriever):
        """Test BM25 retrieval."""
        query = RetrievalQuery(text="test", limit=2)
        results = await bm25_retriever.retrieve(query)

        assert len(results.documents) == 2
        assert results.retriever_name == "bm25"


class TestHybridRetriever:
    @pytest.fixture
    def mock_vector_retriever(self):
        retriever = AsyncMock()
        retriever.name = "vector"
        docs = [
            VectorDocument(id="1", vector=[0.1], payload={"content": "Doc 1"}),
            VectorDocument(id="2", vector=[0.2], payload={"content": "Doc 2"})
        ]
        retriever.retrieve.return_value = RetrievalResult(
            documents=docs,
            total_count=2,
            query_time_ms=5.0,
            retriever_name="vector"
        )
        return retriever

    @pytest.fixture
    def mock_keyword_retriever(self):
        retriever = AsyncMock()
        retriever.name = "keyword"
        docs = [
            VectorDocument(id="1", vector=[0.1], payload={"content": "Doc 1"}),
            VectorDocument(id="3", vector=[0.3], payload={"content": "Doc 3"})
        ]
        retriever.retrieve.return_value = RetrievalResult(
            documents=docs,
            total_count=2,
            query_time_ms=5.0,
            retriever_name="keyword"
        )
        return retriever

    @pytest.fixture
    def hybrid_retriever(self, mock_vector_retriever, mock_keyword_retriever):
        from agentic_rag.retrieval.hybrid import HybridRetriever
        retriever = HybridRetriever(
            vector_retriever=mock_vector_retriever,
            keyword_retriever=mock_keyword_retriever,
            vector_weight=0.6,
            keyword_weight=0.4
        )
        return retriever

    @pytest.mark.asyncio
    async def test_rrf_fusion(self, hybrid_retriever):
        """Test RRF fusion in hybrid retrieval."""
        query = RetrievalQuery(text="test", limit=3)
        results = await hybrid_retriever.retrieve(query)

        # Should have 3 unique docs (1, 2, 3)
        assert len(results.documents) == 3
        # Doc 1 appears in both, should rank highest
        assert results.documents[0].id == "1"

    @pytest.mark.asyncio
    async def test_weighted_fusion(self, hybrid_retriever):
        """Test weighted score fusion."""
        hybrid_retriever.fusion_method = "weighted"
        query = RetrievalQuery(text="test", limit=3)
        results = await hybrid_retriever.retrieve(query)

        assert len(results.documents) == 3


class TestRetrieverFactory:
    @pytest.mark.asyncio
    async def test_create_vector_retriever(self):
        """Test creating vector retriever."""
        with patch("agentic_rag.retrieval._get_vector_retriever") as mock_get:
            mock_class = MagicMock()
            mock_instance = AsyncMock()
            mock_instance.initialize = AsyncMock()
            mock_class.return_value = mock_instance
            mock_get.return_value = mock_class

            retriever = await create_retriever(
                mode=RetrievalMode.VECTOR,
                collection_name="test"
            )
            assert retriever is mock_instance

    @pytest.mark.asyncio
    async def test_create_hybrid_retriever(self):
        """Test creating hybrid retriever."""
        with patch("agentic_rag.retrieval._get_hybrid_retriever") as mock_get:
            mock_class = MagicMock()
            mock_instance = AsyncMock()
            mock_instance.initialize = AsyncMock()
            mock_class.return_value = mock_instance
            mock_get.return_value = mock_class

            retriever = await create_retriever(
                mode=RetrievalMode.HYBRID,
                collection_name="test"
            )
            assert retriever is mock_instance

    @pytest.mark.asyncio
    async def test_invalid_mode_defaults_to_hybrid(self):
        """Test factory with invalid mode defaults to hybrid."""
        with patch("agentic_rag.retrieval._get_hybrid_retriever") as mock_get:
            mock_class = MagicMock()
            mock_instance = AsyncMock()
            mock_instance.initialize = AsyncMock()
            mock_class.return_value = mock_instance
            mock_get.return_value = mock_class

            retriever = await create_retriever(mode="invalid_mode")
            assert retriever is mock_instance


if __name__ == "__main__":
    pytest.main([__file__, "-v"])