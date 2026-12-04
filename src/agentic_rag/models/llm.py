"""LLM Provider Abstraction Layer."""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Generic, TypeVar, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from agentic_rag.config import get_settings
from agentic_rag.exceptions import ProviderError, RateLimitError, TimeoutError
from agentic_rag.utils.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    async def ainvoke(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AIMessage:
        """Invoke the model asynchronously."""
        pass

    @abstractmethod
    def invoke(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AIMessage:
        """Invoke the model synchronously."""
        pass

    @abstractmethod
    async def astream(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AsyncIterator[AIMessage]:
        """Stream the model response asynchronously."""
        pass

    @abstractmethod
    def with_structured_output(
        self, schema: type[T], **kwargs: Any
    ) -> "StructuredLLMProvider[T]":
        """Return a provider that outputs structured data."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model name."""
        pass


class StructuredLLMProvider(LLMProvider, Generic[T]):
    """LLM Provider that outputs structured data."""

    def __init__(self, provider: LLMProvider, schema: type[T]):
        self._provider = provider
        self._schema = schema

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> T:
        """Invoke and parse structured output."""
        raise NotImplementedError

    def invoke(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> T:
        """Invoke synchronously and parse structured output."""
        raise NotImplementedError

    async def astream(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AsyncIterator[T]:
        """Stream structured output."""
        raise NotImplementedError

    def with_structured_output(
        self, schema: type[T], **kwargs: Any
    ) -> "StructuredLLMProvider[T]":
        return self.__class__(self._provider, schema)

    @property
    def model_name(self) -> str:
        return self._provider.model_name


class OpenAIProvider(LLMProvider):
    """OpenAI LLM Provider."""

    def __init__(self, model: str, api_key: Optional[str] = None, **kwargs):
        self._model_name = model
        self._api_key = api_key
        self._kwargs = kwargs
        self._client: Optional[BaseChatModel] = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_client(self) -> BaseChatModel:
        if self._client is None:
            from langchain_openai import ChatOpenAI
            self._client = ChatOpenAI(
                model=self._model_name,
                api_key=self._api_key,
                temperature=self._kwargs.get("temperature", 0.0),
                max_tokens=self._kwargs.get("max_tokens"),
                streaming=self._kwargs.get("streaming", False),
                **{k: v for k, v in self._kwargs.items() if k not in ["temperature", "max_tokens", "streaming"]},
            )
        return self._client

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AIMessage:
        client = self._get_client()
        try:
            result = await client.ainvoke(messages, config=config, **kwargs)
            return result
        except Exception as e:
            logger.error("OpenAI invocation failed", error=str(e), model=self._model_name)
            if "rate limit" in str(e).lower():
                raise RateLimitError(f"OpenAI rate limit: {e}")
            if "timeout" in str(e).lower():
                raise TimeoutError(f"OpenAI timeout: {e}")
            raise ProviderError(f"OpenAI error: {e}")

    def invoke(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AIMessage:
        client = self._get_client()
        try:
            return client.invoke(messages, config=config, **kwargs)
        except Exception as e:
            logger.error("OpenAI sync invocation failed", error=str(e), model=self._model_name)
            raise ProviderError(f"OpenAI error: {e}")

    async def astream(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AsyncIterator[AIMessage]:
        client = self._get_client()
        async for chunk in client.astream(messages, config=config, **kwargs):
            yield chunk

    def with_structured_output(
        self, schema: type[T], **kwargs: Any
    ) -> StructuredLLMProvider[T]:
        client = self._get_client()
        structured_client = client.with_structured_output(schema, **kwargs)
        return _LangChainStructuredProvider(structured_client, self._model_name)


class AnthropicProvider(LLMProvider):
    """Anthropic LLM Provider."""

    def __init__(self, model: str, api_key: Optional[str] = None, **kwargs):
        self._model_name = model
        self._api_key = api_key
        self._kwargs = kwargs
        self._client: Optional[BaseChatModel] = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_client(self) -> BaseChatModel:
        if self._client is None:
            from langchain_anthropic import ChatAnthropic
            self._client = ChatAnthropic(
                model=self._model_name,
                api_key=self._api_key,
                temperature=self._kwargs.get("temperature", 0.0),
                max_tokens=self._kwargs.get("max_tokens"),
                streaming=self._kwargs.get("streaming", False),
                **{k: v for k, v in self._kwargs.items() if k not in ["temperature", "max_tokens", "streaming"]},
            )
        return self._client

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AIMessage:
        client = self._get_client()
        try:
            return await client.ainvoke(messages, config=config, **kwargs)
        except Exception as e:
            logger.error("Anthropic invocation failed", error=str(e), model=self._model_name)
            if "rate limit" in str(e).lower():
                raise RateLimitError(f"Anthropic rate limit: {e}")
            if "timeout" in str(e).lower():
                raise TimeoutError(f"Anthropic timeout: {e}")
            raise ProviderError(f"Anthropic error: {e}")

    def invoke(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AIMessage:
        client = self._get_client()
        try:
            return client.invoke(messages, config=config, **kwargs)
        except Exception as e:
            logger.error("Anthropic sync invocation failed", error=str(e), model=self._model_name)
            raise ProviderError(f"Anthropic error: {e}")

    async def astream(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AsyncIterator[AIMessage]:
        client = self._get_client()
        async for chunk in client.astream(messages, config=config, **kwargs):
            yield chunk

    def with_structured_output(
        self, schema: type[T], **kwargs: Any
    ) -> StructuredLLMProvider[T]:
        client = self._get_client()
        structured_client = client.with_structured_output(schema, **kwargs)
        return _LangChainStructuredProvider(structured_client, self._model_name)


class GroqProvider(LLMProvider):
    """Groq LLM Provider (OpenAI-compatible)."""

    def __init__(self, model: str, api_key: Optional[str] = None, **kwargs):
        self._model_name = model
        self._api_key = api_key
        self._kwargs = kwargs
        self._client: Optional[BaseChatModel] = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_client(self) -> BaseChatModel:
        if self._client is None:
            from langchain_groq import ChatGroq
            self._client = ChatGroq(
                model=self._model_name,
                api_key=self._api_key,
                temperature=self._kwargs.get("temperature", 0.0),
                max_tokens=self._kwargs.get("max_tokens"),
                streaming=self._kwargs.get("streaming", False),
                **{k: v for k, v in self._kwargs.items() if k not in ["temperature", "max_tokens", "streaming"]},
            )
        return self._client

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AIMessage:
        client = self._get_client()
        try:
            return await client.ainvoke(messages, config=config, **kwargs)
        except Exception as e:
            logger.error("Groq invocation failed", error=str(e), model=self._model_name)
            if "rate limit" in str(e).lower():
                raise RateLimitError(f"Groq rate limit: {e}")
            raise ProviderError(f"Groq error: {e}")

    def invoke(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AIMessage:
        client = self._get_client()
        try:
            return client.invoke(messages, config=config, **kwargs)
        except Exception as e:
            logger.error("Groq sync invocation failed", error=str(e), model=self._model_name)
            raise ProviderError(f"Groq error: {e}")

    async def astream(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AsyncIterator[AIMessage]:
        client = self._get_client()
        async for chunk in client.astream(messages, config=config, **kwargs):
            yield chunk

    def with_structured_output(
        self, schema: type[T], **kwargs: Any
    ) -> StructuredLLMProvider[T]:
        client = self._get_client()
        structured_client = client.with_structured_output(schema, **kwargs)
        return _LangChainStructuredProvider(structured_client, self._model_name)


class OllamaProvider(LLMProvider):
    """Ollama Local LLM Provider."""

    def __init__(self, model: str, base_url: str = "http://localhost:11434", **kwargs):
        self._model_name = model
        self._base_url = base_url
        self._kwargs = kwargs
        self._client: Optional[BaseChatModel] = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_client(self) -> BaseChatModel:
        if self._client is None:
            from langchain_community.chat_models import ChatOllama
            self._client = ChatOllama(
                model=self._model_name,
                base_url=self._base_url,
                temperature=self._kwargs.get("temperature", 0.0),
                **{k: v for k, v in self._kwargs.items() if k != "temperature"},
            )
        return self._client

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AIMessage:
        client = self._get_client()
        try:
            return await client.ainvoke(messages, config=config, **kwargs)
        except Exception as e:
            logger.error("Ollama invocation failed", error=str(e), model=self._model_name)
            raise ProviderError(f"Ollama error: {e}")

    def invoke(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AIMessage:
        client = self._get_client()
        try:
            return client.invoke(messages, config=config, **kwargs)
        except Exception as e:
            logger.error("Ollama sync invocation failed", error=str(e), model=self._model_name)
            raise ProviderError(f"Ollama error: {e}")

    async def astream(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AsyncIterator[AIMessage]:
        client = self._get_client()
        async for chunk in client.astream(messages, config=config, **kwargs):
            yield chunk

    def with_structured_output(
        self, schema: type[T], **kwargs: Any
    ) -> StructuredLLMProvider[T]:
        client = self._get_client()
        structured_client = client.with_structured_output(schema, **kwargs)
        return _LangChainStructuredProvider(structured_client, self._model_name)


class _LangChainStructuredProvider(StructuredLLMProvider[T]):
    """Wrapper for LangChain structured output."""

    def __init__(self, client: BaseChatModel, model_name: str):
        self._client = client
        self._model_name = model_name

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> T:
        result = await self._client.ainvoke(messages, config=config, **kwargs)
        return result

    def invoke(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> T:
        return self._client.invoke(messages, config=config, **kwargs)

    async def astream(
        self,
        messages: list[BaseMessage],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AsyncIterator[T]:
        async for chunk in self._client.astream(messages, config=config, **kwargs):
            yield chunk

    @property
    def model_name(self) -> str:
        return self._model_name


class LLMRegistry:
    """Registry for managing LLM providers."""

    def __init__(self):
        self._providers: dict[str, LLMProvider] = {}
        self._default_provider: Optional[str] = None

    def register(self, name: str, provider: LLMProvider, default: bool = False) -> None:
        """Register a provider."""
        self._providers[name] = provider
        if default or self._default_provider is None:
            self._default_provider = name

    def get(self, name: Optional[str] = None) -> LLMProvider:
        """Get a provider by name."""
        name = name or self._default_provider
        if name is None or name not in self._providers:
            raise ProviderError(f"Provider not found: {name}")
        return self._providers[name]

    def list_providers(self) -> list[str]:
        """List all registered providers."""
        return list(self._providers.keys())


# Global registry instance
llm_registry = LLMRegistry()


def initialize_llm_registry() -> LLMRegistry:
    """Initialize the LLM registry from settings."""
    settings = get_settings()
    registry = LLMRegistry()

    # Register Anthropic (default for reasoning tasks)
    if settings.llm.anthropic_api_key:
        registry.register("anthropic", AnthropicProvider(
            model=settings.llm.router_model,
            api_key=settings.llm.anthropic_api_key,
            temperature=0.0,
        ), default=True)

    # Register OpenAI
    if settings.llm.openai_api_key:
        registry.register("openai", OpenAIProvider(
            model=settings.llm.generator_model,
            api_key=settings.llm.openai_api_key,
            temperature=0.0,
        ))

    # Register Groq
    if settings.llm.groq_api_key:
        registry.register("groq", GroqProvider(
            model=settings.llm.tool_model,
            api_key=settings.llm.groq_api_key,
            temperature=0.0,
        ))

    # Register Ollama (local)
    registry.register("ollama", OllamaProvider(
        model=settings.llm.local_llm_model,
        base_url=settings.llm.ollama_base_url,
        temperature=0.0,
    ))

    return registry