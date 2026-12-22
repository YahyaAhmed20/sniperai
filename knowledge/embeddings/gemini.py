"""
Google Gemini text-embedding provider using the Gemini REST API.

Configuration:
  - API key: read from the ``GEMINI_API_KEY`` environment variable only.
  - Model / dimensions / timeout: read from Django settings.
  - Base URL: ``https://generativelanguage.googleapis.com/v1beta``.

Security:
  - The API key is never logged.
  - Complete document contents are never logged.
  - Raw provider errors are wrapped in safe typed application exceptions.

The Gemini ``gemini-embedding-001`` model supports ``outputDimensionality``
and can return exactly 1536 dimensions (truncated from the 3072 default).
"""

from __future__ import annotations

import logging
import math
import os
from typing import List

import httpx

from django.conf import settings

from .exceptions import (
    EmbeddingAPIError,
    EmbeddingConfigurationError,
    EmbeddingInputError,
    EmbeddingResponseError,
    EmbeddingTimeoutError,
)
from .providers import Embedding, EmbeddingProvider

logger = logging.getLogger(__name__)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_EMBED_ENDPOINT = "/models/{model}:embedContent"
GEMINI_BATCH_EMBED_ENDPOINT = "/models/{model}:batchEmbedContents"
GEMINI_REQUEST_TIMEOUT = 30.0
GEMINI_MAX_BATCH_SIZE = 100


class GeminiEmbeddingProvider:
    """Google Gemini text-embedding provider.

    Calls the Gemini embedding REST API directly via httpx. No
    ``google-generativeai`` package is required.
    """

    provider_id = "gemini"
    max_batch_size = GEMINI_MAX_BATCH_SIZE

    def __init__(
        self,
        *,
        model: str | None = None,
        dimensions: int | None = None,
        timeout: float | None = None,
    ) -> None:
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key or not api_key.strip():
            raise EmbeddingConfigurationError(
                "GEMINI_API_KEY environment variable is required to use the "
                "Gemini embedding provider."
            )
        self._api_key = api_key

        if model is None:
            model = getattr(
                settings, "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
            )
        if not isinstance(model, str) or not model.strip():
            raise EmbeddingConfigurationError(
                "Gemini embedding model must be a non-empty string."
            )
        self.model_id = model.strip()

        if dimensions is None:
            dimensions = int(
                getattr(settings, "GEMINI_EMBEDDING_DIMENSIONS", 1536)
            )
        if not isinstance(dimensions, int) or dimensions <= 0:
            raise EmbeddingConfigurationError(
                "Gemini embedding dimensions must be a positive integer."
            )
        self.dimensions = dimensions

        if timeout is None:
            timeout = GEMINI_REQUEST_TIMEOUT
        timeout = float(timeout)
        if math.isnan(timeout) or math.isinf(timeout) or timeout <= 0:
            raise EmbeddingConfigurationError(
                "Gemini request timeout must be a finite positive number."
            )
        self._timeout = timeout

        self._client = httpx.Client(
            base_url=GEMINI_BASE_URL,
            timeout=self._timeout,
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
        offset = 0
        for batch in batches:
            batch_embeddings = self._embed_batch(batch)
            for i, emb in enumerate(batch_embeddings):
                results.append(
                    Embedding(index=offset + i, vector=emb)
                )
            offset += len(batch)
        return results

    def embed_query(self, text: str) -> Embedding:
        """Embed a single query text."""
        if not text or not text.strip():
            raise EmbeddingInputError(
                "Query text must not be empty or whitespace-only."
            )
        vectors = self._embed_batch([text])
        return Embedding(index=0, vector=vectors[0])

    # -- Internals ------------------------------------------------------

    def _make_batches(self, texts: List[str]) -> List[List[str]]:
        return [
            texts[start : start + self.max_batch_size]
            for start in range(0, len(texts), self.max_batch_size)
        ]

    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        endpoint = GEMINI_BATCH_EMBED_ENDPOINT.format(model=self.model_id)
        url = f"{endpoint}?key={self._api_key}"

        requests_body = []
        for text in texts:
            requests_body.append(
                {
                    "model": f"models/{self.model_id}",
                    "content": {
                        "parts": [
                            {
                                "text": text,
                            }
                        ]
                    },
                    "taskType": "RETRIEVAL_QUERY",
                    "outputDimensionality": self.dimensions,
                }
            )

        try:
            response = self._client.post(
                url,
                json={"requests": requests_body},
            )
        except httpx.TimeoutException as exc:
            raise EmbeddingTimeoutError(
                "Request to the Gemini embedding provider timed out.",
                provider="gemini",
                status_code=None,
                error_category="timeout",
            ) from exc
        except httpx.ConnectError as exc:
            raise EmbeddingAPIError(
                "Unable to connect to the Gemini embedding provider.",
                provider="gemini",
                status_code=None,
                error_category="connection",
            ) from exc
        except httpx.HTTPError as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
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
                "Gemini embedding provider request failed.",
                provider="gemini",
                status_code=status_code,
                error_category=error_category,
            ) from exc

        if response.status_code >= 400:
            status_code = response.status_code
            if status_code in (401, 403):
                error_category = "authentication"
            elif status_code == 429:
                error_category = "rate_limit"
            elif 500 <= status_code < 600:
                error_category = "provider_error"
            elif 400 <= status_code < 500:
                error_category = "provider_error"
            else:
                error_category = "provider_error"
            raise EmbeddingAPIError(
                "Gemini embedding provider returned an error.",
                provider="gemini",
                status_code=status_code,
                error_category=error_category,
            )

        return self._validate_response(response, len(texts))

    def _validate_response(
        self, response: httpx.Response, expected_count: int
    ) -> List[List[float]]:
        try:
            data = response.json()
        except ValueError as exc:
            raise EmbeddingResponseError(
                "Gemini embedding provider response is not valid JSON."
            ) from exc

        embeddings_data = data.get("embeddings")
        if not isinstance(embeddings_data, list):
            raise EmbeddingResponseError(
                "Gemini embedding provider response is missing the "
                "embeddings list."
            )
        if len(embeddings_data) != expected_count:
            raise EmbeddingResponseError(
                f"Expected {expected_count} embeddings, got "
                f"{len(embeddings_data)}."
            )

        results: List[List[float]] = []
        for i, item in enumerate(embeddings_data):
            if not isinstance(item, dict):
                raise EmbeddingResponseError(
                    f"Gemini embedding at index {i} is not an object."
                )
            values = item.get("values")
            if not isinstance(values, list):
                raise EmbeddingResponseError(
                    f"Gemini embedding at index {i} is missing a values list."
                )
            if len(values) != self.dimensions:
                raise EmbeddingResponseError(
                    f"Gemini embedding at index {i} has "
                    f"{len(values)} dimensions; expected {self.dimensions}."
                )
            for value in values:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise EmbeddingResponseError(
                        f"Gemini embedding at index {i} contains a "
                        f"non-numeric value."
                    )
                if math.isnan(value) or math.isinf(value):
                    raise EmbeddingResponseError(
                        f"Gemini embedding at index {i} contains a "
                        f"non-finite value."
                    )
            results.append([float(v) for v in values])

        return results

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
