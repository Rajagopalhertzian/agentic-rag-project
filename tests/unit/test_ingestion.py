import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from pathlib import Path
import tempfile
import os

from agentic_rag.ingestion.pipeline import (
    IngestionConfig,
    IngestionResult,
    DocumentProcessor,
    create_ingestion_pipeline,
)
from agentic_rag.vectorstores.base import VectorDocument


class TestDocumentProcessor:
    @pytest.fixture
    def mock_vector_store(self):
        with patch("agentic_rag.ingestion.pipeline.get_vector_store") as mock:
            mock_store = AsyncMock()
            mock_store.create_collection = AsyncMock()
            mock_store.upsert = AsyncMock()
            mock.return_value = mock_store
            yield mock

    @pytest.fixture
    def mock_embedding(self):
        with patch("agentic_rag.ingestion.pipeline.embedding_registry") as mock:
            mock_provider = MagicMock()
            mock_provider.dimension = 384
            mock_provider.aembed_documents = AsyncMock(return_value=[[0.1] * 384, [0.2] * 384])
            mock.get.return_value = mock_provider
            yield mock

    @pytest.fixture
    def processor(self, mock_vector_store, mock_embedding):
        config = IngestionConfig(
            chunk_size=100,
            chunk_overlap=20,
            collection_name="test",
        )
        proc = DocumentProcessor(config)
        proc._embedding_provider = mock_embedding.get.return_value
        proc._vector_store = mock_vector_store.return_value
        return proc

    def test_processor_initialization(self, processor):
        """Test processor initialization."""
        assert processor.config.chunk_size == 100
        assert processor.config.chunk_overlap == 20
        assert processor.config.collection_name == "test"

    def test_split_text(self, processor):
        """Test text splitting."""
        text = "This is a test document. " * 20
        metadata = {"source": "test.txt"}
        chunks = processor._chunk_text(text, metadata)

        assert len(chunks) > 1
        for chunk in chunks:
            assert "text" in chunk
            assert "metadata" in chunk
            assert chunk["metadata"]["source"] == "test.txt"

    @pytest.mark.asyncio
    async def test_process_text(self, processor):
        """Test processing text directly."""
        # We'll test _embed_chunks directly
        chunks = [
            {"text": "Chunk 1", "metadata": {"source": "test.txt", "chunk_index": 0}},
            {"text": "Chunk 2", "metadata": {"source": "test.txt", "chunk_index": 1}},
        ]

        documents = await processor._embed_chunks(chunks)

        assert len(documents) == 2
        assert all(isinstance(d, VectorDocument) for d in documents)
        assert all(d.vector is not None for d in documents)

    @pytest.mark.asyncio
    async def test_process_file_txt(self, processor):
        """Test processing a text file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("This is a test document. " * 50)
            temp_path = f.name

        try:
            result = await processor.process_file(Path(temp_path))

            assert result.success is True
            assert result.chunks_created > 0
            assert result.vectors_upserted > 0
            assert result.duration_ms > 0
        finally:
            os.unlink(temp_path)

    @pytest.mark.asyncio
    async def test_process_file_pdf(self, processor):
        """Test processing a PDF file (mocked)."""
        with tempfile.NamedTemporaryFile(mode='wb', suffix='.pdf', delete=False) as f:
            f.write(b"%PDF-1.4\n%Test PDF")
            temp_path = f.name

        try:
            # Mock pypdf - it's imported inside _extract_text
            with patch("pypdf.PdfReader") as mock_reader_class:
                mock_reader = MagicMock()
                mock_page = MagicMock()
                mock_page.extract_text.return_value = "PDF content here"
                mock_reader.pages = [mock_page]
                mock_reader_class.return_value = mock_reader

                result = await processor.process_file(Path(temp_path))

                # Should handle the PDF
                assert result.success is True
        finally:
            os.unlink(temp_path)

    @pytest.mark.asyncio
    async def test_process_batch(self, processor):
        """Test processing multiple files."""
        temp_files = []
        try:
            for i in range(3):
                with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
                    f.write(f"Document {i} content. " * 20)
                    temp_files.append(f.name)

            results = []
            for temp_path in temp_files:
                result = await processor.process_file(Path(temp_path))
                results.append(result)

            assert len(results) == 3
            assert all(r.success for r in results)
        finally:
            for f in temp_files:
                if os.path.exists(f):
                    os.unlink(f)

    def test_create_documents(self, processor):
        """Test IngestionConfig and IngestionResult creation."""
        config = IngestionConfig(
            chunk_size=500,
            chunk_overlap=50,
            collection_name="test_collection"
        )
        assert config.chunk_size == 500
        assert config.collection_name == "test_collection"

        result = IngestionResult(
            document_id="doc1",
            file_path="/path/to/file.txt",
            chunks_created=5,
            vectors_upserted=5,
            duration_ms=100.0,
            success=True
        )
        assert result.document_id == "doc1"
        assert result.success is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])