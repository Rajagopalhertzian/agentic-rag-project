import os
import pytest
from pydantic import ValidationError

from agentic_rag.config import Settings


class TestSettings:
    def test_default_settings(self):
        """Test that default settings load correctly."""
        settings = Settings()
        assert settings.llm.embedding_provider == "sentence-transformers"
        assert settings.vector_store.type.value == "qdrant"
        assert settings.observability.log_level == "INFO"

    def test_llm_settings_defaults(self):
        """Test LLM settings defaults."""
        settings = Settings()
        assert settings.llm.embedding_model == "BAAI/bge-m3"
        assert settings.llm.router_model == "claude-3-5-sonnet-20241022"

    def test_vector_store_settings_defaults(self):
        """Test vector store settings defaults."""
        settings = Settings()
        assert settings.vector_store.type.value == "qdrant"
        assert settings.vector_store.qdrant_url == "http://localhost:6333"

    def test_retrieval_settings_defaults(self):
        """Test retrieval settings defaults."""
        settings = Settings()
        assert settings.retrieval.top_k == 10
        assert settings.retrieval.rrf_k == 60

    def test_settings_from_env(self, monkeypatch):
        """Test settings override from environment variables."""
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")
        monkeypatch.setenv("VECTOR_STORE_TYPE", "chroma")

        settings = Settings()
        assert settings.observability.log_level == "DEBUG"
        assert settings.vector_store.type.value == "chroma"

    def test_invalid_log_level(self):
        """Test that invalid log level raises validation error."""
        with pytest.raises(ValidationError):
            Settings(observability={"log_level": "INVALID"})

    def test_vector_store_type_validation(self, monkeypatch):
        """Test vector store type accepts valid values via env."""
        monkeypatch.setenv("VECTOR_STORE_TYPE", "chroma")
        settings = Settings()
        assert settings.vector_store.type.value == "chroma"


class TestLLMSettings:
    def test_openai_config(self):
        """Test OpenAI specific configuration."""
        settings = Settings(llm={"openai_api_key": "test-key", "router_model": "gpt-4"})
        assert settings.llm.router_model == "gpt-4"

    def test_anthropic_config(self):
        """Test Anthropic specific configuration."""
        settings = Settings(llm={"anthropic_api_key": "test-key", "router_model": "claude-3-opus"})
        assert settings.llm.router_model == "claude-3-opus"

    def test_ollama_config(self):
        """Test Ollama specific configuration."""
        settings = Settings(llm={"ollama_base_url": "http://localhost:11434", "local_llm_model": "llama3.1"})
        assert settings.llm.local_llm_model == "llama3.1"


class TestRetrievalSettings:
    def test_hybrid_alpha(self):
        """Test hybrid alpha configuration."""
        settings = Settings(retrieval={"hybrid_alpha": 0.7})
        assert settings.retrieval.hybrid_alpha == 0.7

    def test_rrf_k_validation(self):
        """Test RRF k parameter validation."""
        settings = Settings(retrieval={"rrf_k": 100})
        assert settings.retrieval.rrf_k == 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])