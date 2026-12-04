"""Base Agent Class."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from agentic_rag.models.llm import LLMProvider, llm_registry, initialize_llm_registry
from agentic_rag.utils.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


class BaseAgent(ABC, Generic[T]):
    """Base class for all agents."""

    def __init__(
        self,
        name: str,
        model_name: Optional[str] = None,
        provider_name: Optional[str] = None,
        temperature: float = 0.0,
        config: Optional[dict[str, Any]] = None,
    ):
        self.name = name
        self.model_name = model_name
        self.provider_name = provider_name
        self.temperature = temperature
        self.config = config or {}
        self._llm_provider: Optional[LLMProvider] = None

    async def initialize(self) -> None:
        """Initialize the agent's LLM provider."""
        # Initialize LLM registry if not already done
        try:
            llm_registry.get(self.provider_name)
        except Exception:
            initialize_llm_registry()

        self._llm_provider = llm_registry.get(self.provider_name)
        logger.info("Agent initialized", name=self.name, provider=self._llm_provider.model_name)

    def get_llm(self) -> LLMProvider:
        """Get the LLM provider."""
        if self._llm_provider is None:
            raise RuntimeError(f"Agent {self.name} not initialized. Call initialize() first.")
        return self._llm_provider

    @abstractmethod
    async def process(self, state: Any) -> T:
        """Process the state and return output."""
        pass

    def _create_system_prompt(self, prompt: str) -> str:
        """Create a system prompt with agent identity."""
        return f"""You are {self.name}, a specialized agent in an Agentic RAG system.
{prompt}

Your role: {self.name}
Model: {self.model_name or 'unknown'}
Be precise, concise, and follow the output format exactly."""