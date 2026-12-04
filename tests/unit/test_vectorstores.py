import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agentic_rag.vectorstores.base import VectorStore, VectorDocument, SearchResult, MultiVectorStore
from agentic_rag.vectorstores import create_vector_store, VectorStoreType


class TestVectorDocument:
    def test_vector_document_creation(self):
        """Test VectorDocument creation."""
        doc = VectorDocument(
            id="test-1",
            vector=[0.1, 0.2, 0.3],
            payload={"content": "Test content", "metadata": {"source": "test"}},
            score=0.95
        )
        assert doc.id == "test-1"
        assert doc.vector == [0.1, 0.2, 0.3]
        assert doc.payload == {"content": "Test content", "metadata": {"source": "test"}}
        assert doc.score == 0.95

    def test_vector_document_optional_score(self):
        """Test VectorDocument without score."""
        doc = VectorDocument(
            id="test-2",
            vector=[0.1, 0.2],
            payload={"content": "Test"}
        )
        assert doc.score is None


class TestSearchResult:
    def test_search_result_creation(self):
        """Test SearchResult creation."""
        docs = [
            VectorDocument(id="1", vector=[0.1], payload={"content": "Doc 1"}),
            VectorDocument(id="2", vector=[0.2], payload={"content": "Doc 2"})
        ]
        result = SearchResult(
            documents=docs,
            total_count=2,
            query_time_ms=5.5
        )
        assert len(result.documents) == 2
        assert result.total_count == 2
        assert result.query_time_ms == 5.5


class TestQdrantVectorStore:
    @pytest.fixture
    def mock_qdrant_client(self):
        with patch("agentic_rag.vectorstores.qdrant.AsyncQdrantClient") as mock:
            yield mock

    @pytest.fixture
    def qdrant_store(self, mock_qdrant_client):
        from agentic_rag.vectorstores.qdrant import QdrantVectorStore
        mock_client = AsyncMock()
        mock_qdrant_client.return_value = mock_client
        store = QdrantVectorStore(
            url="http://localhost:6333",
            api_key=None
        )
        store._client = mock_client  # Set directly since we're mocking initialize
        return store

    def test_initialization(self, qdrant_store):
        """Test Qdrant store initialization."""
        assert qdrant_store._url == "http://localhost:6333"

    @pytest.mark.asyncio
    async def test_upsert(self, qdrant_store):
        """Test upsert operation."""
        docs = [
            VectorDocument(id="1", vector=[0.1, 0.2], payload={"content": "Doc 1"}),
            VectorDocument(id="2", vector=[0.3, 0.4], payload={"content": "Doc 2"})
        ]
        await qdrant_store.upsert("test", docs)
        qdrant_store._client.upsert.assert_called_once()

    @pytest.mark.asyncio
    async def test_search(self, qdrant_store):
        """Test search operation."""
        mock_result = [
            MagicMock(id="1", payload={"content": "Doc 1"}, score=0.9),
            MagicMock(id="2", payload={"content": "Doc 2"}, score=0.8)
        ]
        qdrant_store._client.search.return_value = mock_result

        query_vector = [0.1, 0.2]
        results = await qdrant_store.search("test", query_vector, limit=2)
        assert len(results.documents) == 2

    @pytest.mark.asyncio
    async def test_delete(self, qdrant_store):
        """Test delete operation."""
        await qdrant_store.delete("test", ["1", "2"])
        qdrant_store._client.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_collection_exists(self, qdrant_store):
        """Test collection existence check."""
        mock_collection1 = MagicMock()
        mock_collection1.name = "test"
        mock_collection2 = MagicMock()
        mock_collection2.name = "other"

        mock_collections = MagicMock()
        mock_collections.collections = [mock_collection1, mock_collection2]
        qdrant_store._client.get_collections.return_value = mock_collections

        exists = await qdrant_store.collection_exists("test")
        assert exists is True


class TestChromaVectorStore:
    @pytest.fixture
    def mock_chroma_client(self):
        with patch("chromadb.HttpClient") as mock:
            yield mock

    @pytest.fixture
    def chroma_store(self, mock_chroma_client):
        from agentic_rag.vectorstores.chroma import ChromaVectorStore
        mock_client = MagicMock()
        mock_chroma_client.return_value = mock_client
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection
        store = ChromaVectorStore(
            host="localhost",
            port=8000
        )
        # Initialize to set up _collection
        import asyncio
        asyncio.run(store.initialize())
        store._collection = mock_collection
        return store

    def test_initialization(self, chroma_store):
        """Test Chroma store initialization."""
        assert chroma_store._host == "localhost"
        assert chroma_store._port == 8000

    @pytest.mark.asyncio
    async def test_upsert(self, chroma_store):
        """Test upsert operation."""
        docs = [
            VectorDocument(id="1", vector=[0.1, 0.2], payload={"content": "Doc 1"}),
            VectorDocument(id="2", vector=[0.3, 0.4], payload={"content": "Doc 2"})
        ]
        await chroma_store.upsert("test", docs)
        chroma_store._collection.upsert.assert_called_once()

    @pytest.mark.asyncio
    async def test_search(self, chroma_store):
        """Test search operation."""
        chroma_store._collection.query.return_value = {
            "ids": [["1", "2"]],
            "documents": [["Doc 1", "Doc 2"]],
            "metadatas": [[{}, {}]],
            "distances": [[0.1, 0.2]]
        }

        results = await chroma_store.search("test", [0.1, 0.2], limit=2)
        assert len(results.documents) == 2


class TestVectorStoreFactory:
    @pytest.mark.asyncio
    async def test_create_qdrant(self):
        """Test creating Qdrant store via factory."""
        with patch("agentic_rag.vectorstores._get_qdrant_class") as mock_get:
            mock_class = MagicMock()
            mock_instance = AsyncMock()
            mock_instance.initialize = AsyncMock()
            mock_class.return_value = mock_instance
            mock_get.return_value = mock_class

            store = await create_vector_store(
                VectorStoreType.QDRANT,
                host="localhost",
                port=6333,
                collection_name="test"
            )
            assert store is mock_instance

    @pytest.mark.asyncio
    async def test_create_chroma(self):
        """Test creating Chroma store via factory."""
        with patch("agentic_rag.vectorstores._get_chroma_class") as mock_get:
            mock_class = MagicMock()
            mock_instance = AsyncMock()
            mock_instance.initialize = AsyncMock()
            mock_class.return_value = mock_instance
            mock_get.return_value = mock_class

            store = await create_vector_store(
                VectorStoreType.CHROMA,
                host="localhost",
                port=8000,
                collection_name="test"
            )
            assert store is mock_instance

    def test_invalid_type(self):
        """Test factory with invalid type."""
        from agentic_rag.exceptions import VectorStoreError
        with pytest.raises(VectorStoreError):
            import asyncio
            asyncio.run(create_vector_store("invalid_type"))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])