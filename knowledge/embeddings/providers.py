"""
Provider-neutral interface for text embedding.

This module defines the embedding provider contract and the shared result
types. It intentionally does not import Django or any Django ORM model so
that alternative providers can be implemented and tested in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class Embedding:
    """A single embedding vector with its position in the input batch.

    Attributes:
        index: Zero-based position of the source text in the input list.
        vector: The embedding vector, a list of ``dimensions`` floats.
    """

    index: int
    vector: list[float]


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Contract every embedding provider must satisfy.

    Attributes:
        provider_id: Stable identifier for the provider (e.g. ``"openai"``).
        model_id: Embedding model identifier (e.g. ``"text-embedding-3-small"``).
        dimensions: Output vector dimensionality.
        max_batch_size: Hard provider limit on the number of inputs per
            embeddings request.
    """

    provider_id: str
    model_id: str
    dimensions: int
    max_batch_size: int

    def embed_many(self, texts: list[str]) -> list[Embedding]:
        """Embed multiple texts, preserving input ordering.

        Returns exactly one :class:`Embedding` per input text, ordered to
        match the input list.

        Raises:
            EmbeddingInputError: If any input is empty or whitespace-only.
            EmbeddingAPIError: If the provider API fails.
            EmbeddingResponseError: If the provider response is malformed.
        """
        raise NotImplementedError

    def embed_query(self, text: str) -> Embedding:
        """Embed a single query text.

        Returns an :class:`Embedding` with ``index == 0``.
        """
        raise NotImplementedError
