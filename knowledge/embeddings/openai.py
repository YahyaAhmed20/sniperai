"""
OpenAI embedding provider using the official Python SDK.

Configuration:
  - API key: read from the ``OPENAI_API_KEY`` environment variable only.
  - Model / dimensions / timeout / retries: read from Django settings with
    conservative defaults.

Security:
  - The API key is never logged.
  - Complete document contents are never logged.
  - Raw provider errors are wrapped in safe typed application exceptions.
"""

from __future__ import annotations

import logging
import math
import os
from typing import List

from django.conf import settings

from openai import OpenAI
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, RateLimitError

from .exceptions import (
    EmbeddingAPIError,
    EmbeddingConfigurationError,
    EmbeddingInputError,
    EmbeddingResponseError,
    EmbeddingTimeoutError,
)
from .providers import Embedding, EmbeddingProvider

logger = logging.getLogger(__name__)


class OpenAIEmbeddingProvider:
    """OpenAI text-embedding provider.

    Uses ``text-embedding-3-small`` with exactly 1536 output dimensions.
    Retries are configured once on the SDK client (exponential backoff for
    retryable errors); no second retry layer is added on top.
    """

    provider_id = "openai"
    # OpenAI documented hard limit: 2048 inputs per embeddings request.
    max_batch_size = 2048

    def __init__(
        self,
        *,
        model: str | None = None,
        dimensions: int | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        # The API key is read from the environment variable only. It is never
        # hardcoded and never logged.
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key or not api_key.strip():
            raise EmbeddingConfigurationError(
                "OPENAI_API_KEY environment variable is required to use the "
                "OpenAI embedding provider."
            )
        self._api_key = api_key

        self.model_id = model or getattr(
            settings, "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        )
        self.dimensions = int(
            dimensions or getattr(settings, "OPENAI_EMBEDDING_DIMENSIONS", 1536)
        )

        request_timeout = float(
            timeout or getattr(settings, "OPENAI_EMBEDDING_REQUEST_TIMEOUT", 30)
        )
        max_retries = int(
            max_retries or getattr(settings, "OPENAI_EMBEDDING_MAX_RETRIES", 3)
        )

        # Retries are configured once on the SDK client. We intentionally do
        # not implement a second retry loop in this provider.
        self._client = OpenAI(
            api_key=api_key,
            timeout=request_timeout,
            max_retries=max_retries,
        )

    # -- Public API -----------------------------------------------------

    def embed_many(self, texts: List[str]) -> List[Embedding]:
        """Embed multiple texts, preserving input ordering."""
        if not texts:
            raise EmbeddingInputError("Cannot embed an empty list of texts.")
        for text in texts:
            if not text or not text.strip():
                raise EmbeddingInputError(
                    "Embedding input must not be empty or whitespace-only."
                )

        batches = self._make_batches(texts)
        results: List[Embedding] = []
        for batch in batches:
            results.extend(self._embed_batch(batch))
        return results

    def embed_query(self, text: str) -> Embedding:
        """Embed a single query text."""
        if not text or not text.strip():
            raise EmbeddingInputError(
                "Query text must not be empty or whitespace-only."
            )
        return self._embed_batch([text])[0]

    # -- Internals ------------------------------------------------------

    def _make_batches(self, texts: List[str]) -> List[List[str]]:
        batch_size = int(getattr(settings, "OPENAI_EMBEDDING_BATCH_SIZE", 100) or 100)
        batch_size = max(1, min(batch_size, self.max_batch_size))
        return [
            texts[start : start + batch_size]
            for start in range(0, len(texts), batch_size)
        ]

    def _embed_batch(self, texts: List[str]) -> List[Embedding]:
        try:
            response = self._client.embeddings.create(
                model=self.model_id,
                input=texts,
                dimensions=self.dimensions,
            )
        except APITimeoutError as exc:
            raise EmbeddingTimeoutError(
                "Request to the embedding provider timed out.",
                provider="openai",
                status_code=getattr(exc, "status_code", None),
                error_category="timeout",
            ) from exc
        except APIConnectionError as exc:
            raise EmbeddingAPIError(
                "Unable to connect to the embedding provider.",
                provider="openai",
                status_code=getattr(exc, "status_code", None),
                error_category="connection",
            ) from exc
        except RateLimitError as exc:
            raise EmbeddingAPIError(
                "Embedding provider rate limit exceeded.",
                provider="openai",
                status_code=getattr(exc, "status_code", None),
                error_category="rate_limit",
            ) from exc
        except APIStatusError as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code in (401, 403):
                error_category = "authentication"
            elif status_code == 429:
                error_category = "rate_limit"
            elif status_code and 500 <= status_code < 600:
                error_category = "provider_error"
            elif status_code and 400 <= status_code < 500:
                error_category = "provider_error"
            else:
                error_category = "provider_error"
            raise EmbeddingAPIError(
                "Embedding provider returned an error.",
                provider="openai",
                status_code=status_code,
                error_category=error_category,
            ) from exc
        except APIError as exc:
            raise EmbeddingAPIError(
                "Embedding provider request failed.",
                provider="openai",
                status_code=getattr(exc, "status_code", None),
                error_category="provider_error",
            ) from exc
        except Exception as exc:  # defensive: never expose SDK internals
            logger.error(
                "Unexpected error calling embedding provider | exception_class=%s",
                type(exc).__name__,
            )
            raise EmbeddingAPIError(
                "Embedding provider request failed.",
                provider="openai",
                status_code=None,
                error_category="provider_error",
            ) from exc

        return self._validate_response(response, len(texts))

    def _validate_response(self, response, expected_count: int) -> List[Embedding]:
        data = getattr(response, "data", None)
        if not isinstance(data, list):
            raise EmbeddingResponseError(
                "Embedding provider response is missing the data list."
            )
        if len(data) != expected_count:
            raise EmbeddingResponseError(
                f"Expected {expected_count} embeddings, got {len(data)}."
            )

        seen_indexes = set()
        embeddings: List[Embedding | None] = [None] * expected_count
        for item in data:
            index = getattr(item, "index", None)
            if not isinstance(index, int) or isinstance(index, bool):
                raise EmbeddingResponseError(
                    "Embedding response item is missing a valid index."
                )
            if index < 0 or index >= expected_count:
                raise EmbeddingResponseError(
                    f"Embedding response index {index} is out of range."
                )
            if index in seen_indexes:
                raise EmbeddingResponseError(
                    f"Duplicate embedding response index {index}."
                )
            seen_indexes.add(index)

            vector = getattr(item, "embedding", None)
            if not isinstance(vector, list):
                raise EmbeddingResponseError(
                    f"Embedding at index {index} is missing a vector."
                )
            if len(vector) != self.dimensions:
                raise EmbeddingResponseError(
                    f"Embedding at index {index} has {len(vector)} dimensions; "
                    f"expected {self.dimensions}."
                )
            for value in vector:
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise EmbeddingResponseError(
                        f"Embedding at index {index} contains a non-numeric value."
                    )
                if math.isnan(value) or math.isinf(value):
                    raise EmbeddingResponseError(
                        f"Embedding at index {index} contains a non-finite value."
                    )

            embeddings[index] = Embedding(
                index=index, vector=[float(value) for value in vector]
            )

        missing = [i for i, item in enumerate(embeddings) if item is None]
        if missing:
            raise EmbeddingResponseError(
                f"Missing embedding response items at indexes: {missing}."
            )

        return [item for item in embeddings if item is not None]  # type: ignore[return-value]
