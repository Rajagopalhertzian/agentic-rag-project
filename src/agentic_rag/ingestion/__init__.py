"""Ingestion Module - Document Processing Pipeline."""
from __future__ import annotations

from agentic_rag.ingestion.pipeline import (
    IngestionConfig,
    IngestionResult,
    DocumentProcessor,
    create_ingestion_pipeline,
)

__all__ = [
    "IngestionConfig",
    "IngestionResult",
    "DocumentProcessor",
    "create_ingestion_pipeline",
]