"""Document Ingestion Pipeline."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from agentic_rag.config import get_settings
from agentic_rag.models.embeddings import embedding_registry, initialize_embedding_registry
from agentic_rag.utils.logging import get_logger
from agentic_rag.vectorstores import get_vector_store, VectorDocument
from agentic_rag.vectorstores.base import VectorStore

logger = get_logger(__name__)


@dataclass
class IngestionConfig:
    """Configuration for document ingestion."""
    chunk_size: int = 1000
    chunk_overlap: int = 200
    collection_name: str = "documents"
    vector_store_name: Optional[str] = None
    embedding_provider: Optional[str] = None
    batch_size: int = 100
    max_file_size_mb: int = 50
    supported_extensions: list[str] = field(default_factory=lambda: [".txt", ".md", ".pdf", ".json", ".html", ".py", ".js", ".ts", ".java", ".cpp", ".cs", ".go", ".rs"])


@dataclass
class IngestionResult:
    """Result of document ingestion."""
    document_id: str
    file_path: str
    chunks_created: int
    vectors_upserted: int
    duration_ms: float
    success: bool
    error: Optional[str] = None


class DocumentProcessor:
    """Processes documents into chunks and embeddings."""

    def __init__(self, config: IngestionConfig):
        self.config = config
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._embedding_provider = None
        self._vector_store: Optional[VectorStore] = None

    async def initialize(self) -> None:
        """Initialize dependencies."""
        # Initialize embedding registry
        try:
            embedding_registry.get(self.config.embedding_provider)
        except Exception:
            initialize_embedding_registry()

        self._embedding_provider = embedding_registry.get(self.config.embedding_provider)

        # Get vector store
        self._vector_store = await get_vector_store(self.config.vector_store_name)

        # Ensure collection exists
        await self._vector_store.create_collection(
            collection_name=self.config.collection_name,
            vector_size=self._embedding_provider.dimension,
        )

    def _extract_text(self, file_path: Path) -> str:
        """Extract text from file based on extension."""
        suffix = file_path.suffix.lower()

        if suffix in [".txt", ".md", ".py", ".js", ".ts", ".java", ".cpp", ".cs", ".go", ".rs", ".json", ".html"]:
            return file_path.read_text(encoding="utf-8", errors="ignore")
        elif suffix == ".pdf":
            # Try to extract text from PDF
            try:
                import pypdf
                with open(file_path, "rb") as f:
                    reader = pypdf.PdfReader(f)
                    text = []
                    for page in reader.pages:
                        text.append(page.extract_text() or "")
                    return "\n".join(text)
            except ImportError:
                logger.warning("pypdf not installed, skipping PDF", file=str(file_path))
                return ""
            except Exception as e:
                logger.error("PDF extraction failed", file=str(file_path), error=str(e))
                return ""

        return ""

    def _chunk_text(self, text: str, metadata: dict[str, Any]) -> list[dict[str, Any]]:
        """Split text into chunks with metadata."""
        chunks = self._text_splitter.split_text(text)

        result = []
        for i, chunk in enumerate(chunks):
            chunk_metadata = metadata.copy()
            chunk_metadata.update({
                "chunk_index": i,
                "chunk_count": len(chunks),
                "chunk_size": len(chunk),
            })
            result.append({
                "text": chunk,
                "metadata": chunk_metadata,
            })

        return result

    async def _embed_chunks(self, chunks: list[dict[str, Any]]) -> list[VectorDocument]:
        """Generate embeddings for chunks."""
        texts = [c["text"] for c in chunks]

        # Generate embeddings in batches
        all_embeddings = []
        for i in range(0, len(texts), self.config.batch_size):
            batch = texts[i:i + self.config.batch_size]
            embeddings = await self._embedding_provider.aembed_documents(batch)
            all_embeddings.extend(embeddings)

        # Create VectorDocuments
        documents = []
        for i, (chunk, embedding) in enumerate(zip(chunks, all_embeddings)):
            doc_id = hashlib.sha256(f"{chunk['metadata'].get('source', '')}_{chunk['metadata']['chunk_index']}_{i}".encode()).hexdigest()[:16]

            payload = {
                "content": chunk["text"],
                **chunk["metadata"],
            }

            documents.append(VectorDocument(
                id=doc_id,
                vector=embedding,
                payload=payload,
            ))

        return documents

    async def process_file(self, file_path: Path) -> IngestionResult:
        """Process a single file."""
        start = time.perf_counter()

        try:
            # Check file size
            file_size_mb = file_path.stat().st_size / (1024 * 1024)
            if file_size_mb > self.config.max_file_size_mb:
                return IngestionResult(
                    document_id="",
                    file_path=str(file_path),
                    chunks_created=0,
                    vectors_upserted=0,
                    duration_ms=0,
                    success=False,
                    error=f"File too large: {file_size_mb:.1f}MB > {self.config.max_file_size_mb}MB",
                )

            # Extract text
            text = self._extract_text(file_path)
            if not text.strip():
                return IngestionResult(
                    document_id="",
                    file_path=str(file_path),
                    chunks_created=0,
                    vectors_upserted=0,
                    duration_ms=round((time.perf_counter() - start) * 1000, 2),
                    success=False,
                    error="No text extracted",
                )

            # Create document metadata
            doc_metadata = {
                "source": str(file_path),
                "filename": file_path.name,
                "extension": file_path.suffix,
                "size_bytes": file_path.stat().st_size,
            }

            # Chunk text
            chunks = self._chunk_text(text, doc_metadata)

            # Generate embeddings
            documents = await self._embed_chunks(chunks)

            # Upsert to vector store
            await self._vector_store.upsert(
                collection_name=self.config.collection_name,
                documents=documents,
            )

            duration = (time.perf_counter() - start) * 1000

            return IngestionResult(
                document_id=hashlib.sha256(str(file_path).encode()).hexdigest()[:16],
                file_path=str(file_path),
                chunks_created=len(chunks),
                vectors_upserted=len(documents),
                duration_ms=round(duration, 2),
                success=True,
            )

        except Exception as e:
            logger.error("File processing failed", file=str(file_path), error=str(e))
            duration = (time.perf_counter() - start) * 1000
            return IngestionResult(
                document_id="",
                file_path=str(file_path),
                chunks_created=0,
                vectors_upserted=0,
                duration_ms=round(duration, 2),
                success=False,
                error=str(e),
            )

    async def process_directory(
        self,
        directory: Path,
        recursive: bool = True,
        pattern: str = "**/*",
    ) -> list[IngestionResult]:
        """Process all supported files in a directory."""
        files = []

        if recursive:
            for ext in self.config.supported_extensions:
                files.extend(directory.rglob(f"*{ext}"))
        else:
            for ext in self.config.supported_extensions:
                files.extend(directory.glob(f"*{ext}"))

        # Remove duplicates
        files = list(set(files))

        logger.info("Processing directory", directory=str(directory), files=len(files))

        results = []
        for file_path in files:
            result = await self.process_file(file_path)
            results.append(result)

        return results


async def create_ingestion_pipeline(
    config: Optional[IngestionConfig] = None,
) -> DocumentProcessor:
    """Factory function to create ingestion pipeline."""
    cfg = config or IngestionConfig()
    processor = DocumentProcessor(cfg)
    await processor.initialize()
    return processor


__all__ = [
    "IngestionConfig",
    "IngestionResult",
    "DocumentProcessor",
    "create_ingestion_pipeline",
]