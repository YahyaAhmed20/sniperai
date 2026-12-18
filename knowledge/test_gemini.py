"""
Isolated unit tests for the Gemini embedding provider.

No real API calls are made. The httpx client is mocked everywhere.
These tests do not access the database.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import httpx
import unittest

from knowledge.embeddings.exceptions import (
    EmbeddingAPIError,
    EmbeddingConfigurationError,
    EmbeddingInputError,
    EmbeddingResponseError,
    EmbeddingTimeoutError,
)
from knowledge.embeddings.gemini import GeminiEmbeddingProvider
from knowledge.embeddings.providers import Embedding

FAKE_API_KEY = "gemini_test1234567890abcdef"
FAKE_MODEL = "gemini-embedding-001"
DIMENSIONS = 1536


def _make_embedding_response(values_list):
    """Build a fake Gemini batchEmbedContents response."""
    embeddings = []
    for values in values_list:
        embeddings.append({"embedding": {"values": values}})
    return {"embeddings": embeddings}


def _make_httpx_response(json_data, status_code=200):
    """Build a fake httpx Response."""
    response = MagicMock(spec=httpx.Response)
    response.status_code = status_code
    response.json.return_value = json_data
    return response


class TestGeminiProviderIdentity(unittest.TestCase):
    def test_provider_identity(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.gemini.httpx.Client") as mock_client:
                mock_client.return_value = MagicMock()
                provider = GeminiEmbeddingProvider()
        self.assertEqual(provider.provider_id, "gemini")
        self.assertEqual(provider.model_id, FAKE_MODEL)
        self.assertEqual(provider.dimensions, DIMENSIONS)
        self.assertEqual(provider.max_batch_size, 100)

    def test_client_base_url(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.gemini.httpx.Client") as mock_client:
                mock_client.return_value = MagicMock()
                GeminiEmbeddingProvider()
                _, kwargs = mock_client.call_args
                self.assertEqual(
                    kwargs["base_url"],
                    "https://generativelanguage.googleapis.com/v1beta",
                )


class TestGeminiProviderConfiguration(unittest.TestCase):
    def test_missing_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(EmbeddingConfigurationError):
                GeminiEmbeddingProvider()

    def test_empty_api_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "   "}):
            with self.assertRaises(EmbeddingConfigurationError):
                GeminiEmbeddingProvider()


class TestGeminiProviderEmbedMany(unittest.TestCase):
    def test_embed_many_preserves_order(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.gemini.httpx.Client") as mock_client_class:
                mock_client = MagicMock()
                mock_client_class.return_value = mock_client

                vectors = [
                    [0.1] * DIMENSIONS,
                    [0.2] * DIMENSIONS,
                    [0.3] * DIMENSIONS,
                ]
                mock_client.post.return_value = _make_httpx_response(
                    _make_embedding_response(vectors)
                )

                provider = GeminiEmbeddingProvider()
                result = provider.embed_many(["first", "second", "third"])

        self.assertEqual(len(result), 3)
        self.assertEqual([r.index for r in result], [0, 1, 2])
        self.assertEqual(result[0].vector, [0.1] * DIMENSIONS)
        self.assertEqual(result[2].vector, [0.3] * DIMENSIONS)

    def test_embed_many_single_batch(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.gemini.httpx.Client") as mock_client_class:
                mock_client = MagicMock()
                mock_client_class.return_value = mock_client
                mock_client.post.return_value = _make_httpx_response(
                    _make_embedding_response([[0.5] * DIMENSIONS])
                )
                provider = GeminiEmbeddingProvider()
                result = provider.embed_many(["hello"])

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].index, 0)
        self.assertEqual(result[0].vector, [0.5] * DIMENSIONS)
        # Verify the API call used batchEmbedContents
        call_args = mock_client.post.call_args
        self.assertIn("batchEmbedContents", call_args[0][0])
        self.assertIn(FAKE_API_KEY, call_args[0][0])

    def test_empty_input_rejected(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.gemini.httpx.Client") as mock_client_class:
                mock_client_class.return_value = MagicMock()
                provider = GeminiEmbeddingProvider()
                with self.assertRaises(EmbeddingInputError):
                    provider.embed_many([])
                with self.assertRaises(EmbeddingInputError):
                    provider.embed_query("")
                with self.assertRaises(EmbeddingInputError):
                    provider.embed_query("   \n\t")
                with self.assertRaises(EmbeddingInputError):
                    provider.embed_many(["ok", ""])

    def test_wrong_dimensions_rejected(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.gemini.httpx.Client") as mock_client_class:
                mock_client = MagicMock()
                mock_client_class.return_value = mock_client
                # Return 1024-dim vectors when 1536 expected
                mock_client.post.return_value = _make_httpx_response(
                    _make_embedding_response([[0.1] * 1024])
                )
                provider = GeminiEmbeddingProvider()
                with self.assertRaises(EmbeddingResponseError):
                    provider.embed_query("hello")

    def test_api_error_raises(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.gemini.httpx.Client") as mock_client_class:
                mock_client = MagicMock()
                mock_client_class.return_value = mock_client
                mock_client.post.return_value = _make_httpx_response(
                    {"error": {"message": "bad request"}}, status_code=400
                )
                provider = GeminiEmbeddingProvider()
                with self.assertRaises(EmbeddingAPIError):
                    provider.embed_query("hello")

    def test_timeout_raises(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.gemini.httpx.Client") as mock_client_class:
                mock_client = MagicMock()
                mock_client_class.return_value = mock_client
                mock_client.post.side_effect = httpx.TimeoutException("timeout")
                provider = GeminiEmbeddingProvider()
                with self.assertRaises(EmbeddingTimeoutError):
                    provider.embed_query("hello")

    def test_connect_error_raises(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.gemini.httpx.Client") as mock_client_class:
                mock_client = MagicMock()
                mock_client_class.return_value = mock_client
                mock_client.post.side_effect = httpx.ConnectError("connect")
                provider = GeminiEmbeddingProvider()
                with self.assertRaises(EmbeddingAPIError):
                    provider.embed_query("hello")

    def test_non_numeric_value_rejected(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.gemini.httpx.Client") as mock_client_class:
                mock_client = MagicMock()
                mock_client_class.return_value = mock_client
                bad_vector = ["not-a-number"] + [0.1] * (DIMENSIONS - 1)
                mock_client.post.return_value = _make_httpx_response(
                    _make_embedding_response([bad_vector])
                )
                provider = GeminiEmbeddingProvider()
                with self.assertRaises(EmbeddingResponseError):
                    provider.embed_query("hello")

    def test_nan_value_rejected(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.gemini.httpx.Client") as mock_client_class:
                mock_client = MagicMock()
                mock_client_class.return_value = mock_client
                bad_vector = [float("nan")] + [0.1] * (DIMENSIONS - 1)
                mock_client.post.return_value = _make_httpx_response(
                    _make_embedding_response([bad_vector])
                )
                provider = GeminiEmbeddingProvider()
                with self.assertRaises(EmbeddingResponseError):
                    provider.embed_query("hello")


class TestGeminiProviderEmbedQuery(unittest.TestCase):
    def test_embed_query_returns_index_zero(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.gemini.httpx.Client") as mock_client_class:
                mock_client = MagicMock()
                mock_client_class.return_value = mock_client
                mock_client.post.return_value = _make_httpx_response(
                    _make_embedding_response([[0.7] * DIMENSIONS])
                )
                provider = GeminiEmbeddingProvider()
                result = provider.embed_query("query text")

        self.assertEqual(result.index, 0)
        self.assertEqual(result.vector, [0.7] * DIMENSIONS)

    def test_embed_query_request_format(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.gemini.httpx.Client") as mock_client_class:
                mock_client = MagicMock()
                mock_client_class.return_value = mock_client
                mock_client.post.return_value = _make_httpx_response(
                    _make_embedding_response([[0.1] * DIMENSIONS])
                )
                provider = GeminiEmbeddingProvider()
                provider.embed_query("hello world")

        call_args = mock_client.post.call_args
        url = call_args[0][0]
        body = call_args[1]["json"]

        # API key in URL
        self.assertIn(f"key={FAKE_API_KEY}", url)
        # Batch endpoint used
        self.assertIn("batchEmbedContents", url)
        # Request body format
        self.assertEqual(len(body["requests"]), 1)
        req = body["requests"][0]
        self.assertEqual(req["model"], f"models/{FAKE_MODEL}")
        self.assertEqual(
            req["content"]["parts"][0]["text"], "hello world"
        )
        self.assertEqual(req["taskType"], "RETRIEVAL_QUERY")
        self.assertEqual(req["outputDimensionality"], DIMENSIONS)


if __name__ == "__main__":
    unittest.main()
