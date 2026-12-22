"""
Independent unit tests for embedding provider error classification.

These tests use unittest.TestCase (not django.test.TestCase) so they can run
without a Django database. They mock the provider's HTTP client and verify
that OpenAIEmbeddingProvider and GeminiEmbeddingProvider correctly classify
provider errors into EmbeddingAPIError with the right provider, status_code,
and error_category.

No real API calls are made. No API keys or secrets are used.
Environment variables are temporarily patched during each test via
unittest.mock.patch.dict and restored afterward.
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

# Configure Django settings before importing project modules so that
# django.conf.settings is available without a database connection.
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "project.settings")
import django

django.setup()

from openai import APIStatusError, RateLimitError, APIConnectionError, APITimeoutError
import httpx

from knowledge.embeddings.exceptions import EmbeddingAPIError, EmbeddingTimeoutError
from knowledge.embeddings.openai import OpenAIEmbeddingProvider
from knowledge.embeddings.gemini import GeminiEmbeddingProvider


class TestOpenAIEmbeddingProviderClassification(unittest.TestCase):
    """Unit tests for OpenAIEmbeddingProvider error classification."""

    def setUp(self):
        self._env_patch = patch.dict(
            os.environ, {"OPENAI_API_KEY": "test-key-12345"}
        )
        self._env_patch.start()
        self.provider = OpenAIEmbeddingProvider()
        self.provider._client = MagicMock()

    def tearDown(self):
        self._env_patch.stop()

    def _make_status_error(self, status_code: int, message: str = "error"):
        """Build an APIStatusError with a mock response carrying status_code."""
        mock_response = MagicMock()
        mock_response.status_code = status_code
        return APIStatusError(message, response=mock_response, body=None)

    def test_openai_authentication_401(self):
        """OpenAI 401 -> authentication category."""
        exc = self._make_status_error(401, "Unauthorized")
        self.provider._client.embeddings.create = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.provider, "openai")
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertEqual(ctx.exception.error_category, "authentication")

    def test_openai_authentication_403(self):
        """OpenAI 403 -> authentication category."""
        mock_response = MagicMock()
        mock_response.status_code = 403
        exc = APIStatusError("Forbidden", response=mock_response, body=None)
        self.provider._client.embeddings.create = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.provider, "openai")
        self.assertEqual(ctx.exception.status_code, 403)
        self.assertEqual(ctx.exception.error_category, "authentication")

    def test_openai_rate_limit_429(self):
        """OpenAI 429 -> rate_limit category."""
        mock_response = MagicMock()
        mock_response.status_code = 429
        exc = RateLimitError("Rate limited", response=mock_response, body=None)
        self.provider._client.embeddings.create = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.provider, "openai")
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(ctx.exception.error_category, "rate_limit")

    def test_openai_connection_error(self):
        """OpenAI connection error -> connection category."""
        exc = APIConnectionError(message="Connection failed", request=MagicMock())
        self.provider._client.embeddings.create = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.provider, "openai")
        self.assertEqual(ctx.exception.error_category, "connection")
        self.assertIsNone(ctx.exception.status_code)

    def test_openai_timeout(self):
        """OpenAI timeout -> timeout category."""
        exc = APITimeoutError(request=MagicMock())
        self.provider._client.embeddings.create = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingTimeoutError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.provider, "openai")
        self.assertEqual(ctx.exception.error_category, "timeout")
        self.assertIsNone(ctx.exception.status_code)

    def test_openai_provider_error_503(self):
        """OpenAI 503 -> provider_error category."""
        mock_response = MagicMock()
        mock_response.status_code = 503
        exc = APIStatusError("Server error", response=mock_response, body=None)
        self.provider._client.embeddings.create = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.provider, "openai")
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertEqual(ctx.exception.error_category, "provider_error")


class TestGeminiEmbeddingProviderClassification(unittest.TestCase):
    """Unit tests for GeminiEmbeddingProvider error classification."""

    def setUp(self):
        self._env_patch = patch.dict(
            os.environ, {"GEMINI_API_KEY": "test-key-12345"}
        )
        self._env_patch.start()
        self.provider = GeminiEmbeddingProvider()
        self.provider._client = MagicMock()

    def tearDown(self):
        self._env_patch.stop()

    def _make_status_error(self, status_code: int, message: str = "error"):
        """Build an httpx.HTTPStatusError with a mock response carrying status_code."""
        mock_response = MagicMock()
        mock_response.status_code = status_code
        return httpx.HTTPStatusError(message, request=MagicMock(), response=mock_response)

    def test_gemini_authentication_401(self):
        """Gemini 401 -> authentication category."""
        exc = self._make_status_error(401, "Unauthorized")
        self.provider._client.post = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.provider, "gemini")
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertEqual(ctx.exception.error_category, "authentication")

    def test_gemini_authentication_403(self):
        """Gemini 403 -> authentication category."""
        mock_response = MagicMock()
        mock_response.status_code = 403
        exc = httpx.HTTPStatusError("Forbidden", request=MagicMock(), response=mock_response)
        self.provider._client.post = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.provider, "gemini")
        self.assertEqual(ctx.exception.status_code, 403)
        self.assertEqual(ctx.exception.error_category, "authentication")

    def test_gemini_rate_limit_429(self):
        """Gemini 429 -> rate_limit category."""
        mock_response = MagicMock()
        mock_response.status_code = 429
        exc = httpx.HTTPStatusError("Rate limited", request=MagicMock(), response=mock_response)
        self.provider._client.post = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.provider, "gemini")
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(ctx.exception.error_category, "rate_limit")

    def test_gemini_provider_error_503(self):
        """Gemini 503 -> provider_error category."""
        mock_response = MagicMock()
        mock_response.status_code = 503
        exc = httpx.HTTPStatusError("Server error", request=MagicMock(), response=mock_response)
        self.provider._client.post = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.provider, "gemini")
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertEqual(ctx.exception.error_category, "provider_error")

    def test_gemini_connection_error(self):
        """Gemini connection error -> connection category."""
        exc = httpx.ConnectError("Connection failed")
        self.provider._client.post = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.provider, "gemini")
        self.assertEqual(ctx.exception.error_category, "connection")
        self.assertIsNone(ctx.exception.status_code)

    def test_gemini_timeout(self):
        """Gemini timeout -> timeout category."""
        exc = httpx.TimeoutException("Request timed out")
        self.provider._client.post = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingTimeoutError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.provider, "gemini")
        self.assertEqual(ctx.exception.error_category, "timeout")
        self.assertIsNone(ctx.exception.status_code)


if __name__ == "__main__":
    unittest.main()
