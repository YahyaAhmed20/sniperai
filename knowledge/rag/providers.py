"""
LLM provider abstractions for the RAG pipeline.

Defines a provider-neutral contract for text generation (chat completion)
and shared result types. Intentionally does not import Django ORM models
so providers can be tested in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class LLMResponse:
    """A single LLM text-generation result.

    Attributes:
        content: The generated text response.
        model: The model identifier used for generation.
        provider_id: Stable identifier for the provider (e.g. ``"openai"``).
    """

    content: str
    model: str
    provider_id: str


@runtime_checkable
class LLMProvider(Protocol):
    """Contract every LLM provider must satisfy.

    Attributes:
        provider_id: Stable identifier for the provider.
        model_id: Chat/completion model identifier.
    """

    provider_id: str
    model_id: str

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Generate a text response given system and user prompts.

        Parameters:
            system_prompt: System-level instructions for the LLM.
            user_prompt: User-level prompt containing context and question.

        Returns:
            An :class:`LLMResponse` with the generated content.

        Raises:
            LLMProviderError: If the provider API fails.
            LLMTimeoutError: If the request times out.
            LLMResponseError: If the response is malformed or empty.
        """
        raise NotImplementedError
