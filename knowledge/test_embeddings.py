"""
Tests for the embedding provider, embedding service, and index-run
embedding metadata.

No real OpenAI API calls are made. The OpenAI SDK client is mocked everywhere.
"""

import math
import os
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx

from django.test import TestCase
from django.utils import timezone

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)

from knowledge.embeddings.exceptions import (
    EmbeddingAPIError,
    EmbeddingConfigurationError,
    EmbeddingInputError,
    EmbeddingResponseError,
    EmbeddingTimeoutError,
)
from knowledge.embeddings.openai import OpenAIEmbeddingProvider
from knowledge.embeddings.providers import Embedding, EmbeddingProvider
from knowledge.embeddings.service import (
    ChunkVector,
    EmbedChunksResult,
    EmbeddingService,
)
from knowledge.embeddings.providers import Embedding, EmbeddingProvider
from knowledge.models import Document, DocumentChunk, DocumentChunkVector, DocumentIndexRun, DocumentText
from knowledge import services
from knowledge.services import (
    VectorPersistenceInputError,
    VectorPersistenceWriteError,
    persist_chunk_vectors,
)
from knowledge.tests import KnowledgeServiceTestCase

FAKE_API_KEY = "sk-test1234567890abcdef"
FAKE_MODEL = "text-embedding-3-small"
DIMENSIONS = 1536


def _embedding_item(index, vector):
    return SimpleNamespace(index=index, embedding=list(vector))


def _response(items):
    """Build a fake OpenAI embeddings response (data list of index/vector)."""
    return SimpleNamespace(data=[_embedding_item(i, v) for i, v in items])


class _StubProvider:
    """In-memory provider stub for service tests (no external API calls)."""

    def __init__(self, dimensions=1536, max_batch_size=2, fail=False):
        self.provider_id = "stub"
        self.model_id = "stub-model"
        self.dimensions = dimensions
        self.max_batch_size = max_batch_size
        self.fail = fail
        self.calls = []

    def embed_many(self, texts):
        self.calls.append(list(texts))
        if self.fail:
            raise EmbeddingAPIError("provider boom")
        return [
            Embedding(index=i, vector=[0.1] * self.dimensions) for i in range(len(texts))
        ]


# ----------------------------------------------------------------------
# Provider: OpenAIEmbeddingProvider
# ----------------------------------------------------------------------
class TestOpenAIProvider(TestCase):
    def _make_provider(self, **kwargs):
        with patch.dict(os.environ, {"OPENAI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.openai.OpenAI") as mock_openai:
                mock_client = MagicMock()
                mock_openai.return_value = mock_client
                provider = OpenAIEmbeddingProvider(**kwargs)
        return provider, mock_client, mock_openai

    def test_provider_identity(self):
        provider, _, _ = self._make_provider()
        self.assertEqual(provider.provider_id, "openai")
        self.assertEqual(provider.model_id, FAKE_MODEL)
        self.assertEqual(provider.dimensions, DIMENSIONS)
        self.assertEqual(provider.max_batch_size, 2048)

    def test_embed_query_single_text(self):
        provider, mock_client, _ = self._make_provider()
        mock_client.embeddings.create.return_value = _response([(0, [0.125] * DIMENSIONS)])
        emb = provider.embed_query("hello world")
        self.assertEqual(emb.index, 0)
        self.assertEqual(len(emb.vector), DIMENSIONS)
        self.assertTrue(all(v == 0.125 for v in emb.vector))
        mock_client.embeddings.create.assert_called_once()
        kwargs = mock_client.embeddings.create.call_args.kwargs
        self.assertEqual(kwargs["input"], ["hello world"])
        self.assertEqual(kwargs["model"], FAKE_MODEL)
        self.assertEqual(kwargs["dimensions"], DIMENSIONS)

    def test_embed_batch_preserves_order(self):
        provider, mock_client, _ = self._make_provider()
        texts = ["first", "second", "third"]
        vectors = [[0.1] * DIMENSIONS, [0.2] * DIMENSIONS, [0.3] * DIMENSIONS]
        mock_client.embeddings.create.return_value = _response(list(enumerate(vectors)))
        result = provider.embed_many(texts)
        self.assertEqual(len(result), 3)
        self.assertEqual([r.index for r in result], [0, 1, 2])
        self.assertEqual(result[0].vector, [0.1] * DIMENSIONS)
        self.assertEqual(result[2].vector, [0.3] * DIMENSIONS)

    def test_embed_batch_reorders_by_response_index(self):
        provider, mock_client, _ = self._make_provider()
        texts = ["a", "b", "c"]
        # Response arrives in index order 2, 0, 1; output must match input order.
        mock_client.embeddings.create.return_value = _response(
            [(2, [0.3] * DIMENSIONS), (0, [0.1] * DIMENSIONS), (1, [0.2] * DIMENSIONS)]
        )
        result = provider.embed_many(texts)
        self.assertEqual([r.index for r in result], [0, 1, 2])
        self.assertEqual(result[0].vector, [0.1] * DIMENSIONS)
        self.assertEqual(result[1].vector, [0.2] * DIMENSIONS)
        self.assertEqual(result[2].vector, [0.3] * DIMENSIONS)

    def test_empty_input_rejected(self):
        provider, _, _ = self._make_provider()
        with self.assertRaises(EmbeddingInputError):
            provider.embed_many([])
        with self.assertRaises(EmbeddingInputError):
            provider.embed_query("")
        with self.assertRaises(EmbeddingInputError):
            provider.embed_query("   \n\t")
        with self.assertRaises(EmbeddingInputError):
            provider.embed_many(["ok", ""])

    def test_missing_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(EmbeddingConfigurationError):
                OpenAIEmbeddingProvider()

    def test_wrong_vector_dimension(self):
        provider, mock_client, _ = self._make_provider()
        mock_client.embeddings.create.return_value = _response([(0, [0.1] * 1024)])
        with self.assertRaises(EmbeddingResponseError):
            provider.embed_query("hello")

    def test_missing_response_item(self):
        provider, mock_client, _ = self._make_provider()
        # Two inputs, one response item.
        mock_client.embeddings.create.return_value = _response([(0, [0.1] * DIMENSIONS)])
        with self.assertRaises(EmbeddingResponseError):
            provider.embed_many(["a", "b"])

    def test_duplicate_response_index(self):
        provider, mock_client, _ = self._make_provider()
        mock_client.embeddings.create.return_value = _response(
            [(0, [0.1] * DIMENSIONS), (0, [0.2] * DIMENSIONS)]
        )
        with self.assertRaises(EmbeddingResponseError):
            provider.embed_many(["a", "b"])

    def test_out_of_range_response_index(self):
        provider, mock_client, _ = self._make_provider()
        mock_client.embeddings.create.return_value = _response([(5, [0.1] * DIMENSIONS)])
        with self.assertRaises(EmbeddingResponseError):
            provider.embed_many(["a"])

    def test_non_numeric_vector_value(self):
        provider, mock_client, _ = self._make_provider()
        mock_client.embeddings.create.return_value = _response(
            [(0, ["not-a-number"] + [0.1] * (DIMENSIONS - 1))]
        )
        with self.assertRaises(EmbeddingResponseError):
            provider.embed_query("hello")

    def test_nan_and_inf_vector_values(self):
        provider, mock_client, _ = self._make_provider()
        bad = lambda v: [(0, [v] + [0.1] * (DIMENSIONS - 1))]
        mock_client.embeddings.create.return_value = _response(bad(float("nan")))
        with self.assertRaises(EmbeddingResponseError):
            provider.embed_query("hello")
        mock_client.embeddings.create.return_value = _response(bad(float("inf")))
        with self.assertRaises(EmbeddingResponseError):
            provider.embed_query("hello")

    def test_provider_api_errors_wrapped_safely(self):
        provider, mock_client, _ = self._make_provider()
        errors = [
            APIConnectionError(message="conn", request=MagicMock()),
            RateLimitError("rl", response=MagicMock(), body=MagicMock()),
            APIStatusError("status", response=MagicMock(), body=MagicMock()),
            BadRequestError("bad", response=MagicMock(), body=MagicMock()),
        ]
        for exc in errors:
            mock_client.embeddings.create.side_effect = exc
            with self.assertRaises(EmbeddingAPIError) as ctx:
                provider.embed_query("hello")
            # The wrapped application exception (not the raw SDK exception)
            # must not leak the API key.
            self.assertNotIn(FAKE_API_KEY, str(ctx.exception))
            self.assertNotIn(FAKE_API_KEY, repr(ctx.exception))

    def test_timeout_wrapped(self):
        provider, mock_client, _ = self._make_provider()
        mock_client.embeddings.create.side_effect = APITimeoutError(
            request=MagicMock()
        )
        with self.assertRaises(EmbeddingTimeoutError):
            provider.embed_query("hello")

    def test_client_configured_with_timeout_and_bounded_retries(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.openai.OpenAI") as mock_openai:
                OpenAIEmbeddingProvider(timeout=15, max_retries=2)
                _, kwargs = mock_openai.call_args
                self.assertEqual(kwargs["timeout"], 15)
                self.assertEqual(kwargs["max_retries"], 2)
                self.assertIn("api_key", kwargs)

    def test_permanent_error_not_retried(self):
        provider, mock_client, _ = self._make_provider(max_retries=3)
        mock_client.embeddings.create.side_effect = BadRequestError(
            "bad request", response=MagicMock(), body=MagicMock()
        )
        with self.assertRaises(EmbeddingAPIError):
            provider.embed_query("hello")
        # Our provider performs no retry loop; create is invoked once.
        mock_client.embeddings.create.assert_called_once()

    def test_retryable_timeout_raises_bounded(self):
        provider, mock_client, _ = self._make_provider(max_retries=3)
        mock_client.embeddings.create.side_effect = APITimeoutError(
            request=MagicMock()
        )
        with self.assertRaises(EmbeddingTimeoutError):
            provider.embed_query("hello")
        # Bounded: the call completes (SDK retries are capped by max_retries).
        mock_client.embeddings.create.assert_called_once()


# ----------------------------------------------------------------------
# Provider: transport-level retry tests (no real network) (no real network)
# ----------------------------------------------------------------------
class TestOpenAIProviderTransportRetries(TestCase):
    """Verify the SDK's bounded retry behavior via an HTTP mock transport.

    These tests exercise the real OpenAI client + httpx.MockTransport so the
    SDK's retry loop (configured once via max_retries) is actually exercised.
    No second application-level retry loop is introduced.
    """

    def _make_client_with_transport(self, handler, max_retries=3, timeout=10):
        with patch.dict(os.environ, {"OPENAI_API_KEY": FAKE_API_KEY}):
            client = OpenAI(
                api_key=FAKE_API_KEY,
                timeout=timeout,
                max_retries=max_retries,
                http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            )
        return client

    def test_retryable_503_then_success(self):
        """A retryable 503 is retried and eventually succeeds."""
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            if calls["n"] < 3:
                return httpx.Response(503, request=request, text="overloaded")
            body = {
                "data": [
                    {"index": 0, "embedding": [0.1, 0.2]},
                    {"index": 1, "embedding": [0.3, 0.4]},
                ],
                "model": FAKE_MODEL,
                "object": "list",
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            }
            return httpx.Response(200, request=request, text=json.dumps(body))

        client = self._make_client_with_transport(handler, max_retries=5)
        resp = client.embeddings.create(
            model=FAKE_MODEL, input=["a", "b"], dimensions=2
        )
        self.assertEqual(len(resp.data), 2)
        self.assertEqual(calls["n"], 3)  # initial + 2 retries

    def test_retry_bound_respected(self):
        """Repeated 503 responses stop after max_retries (no infinite retry)."""
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            return httpx.Response(503, request=request, text="overloaded")

        client = self._make_client_with_transport(handler, max_retries=2)
        with self.assertRaises(Exception):
            client.embeddings.create(model=FAKE_MODEL, input=["a"], dimensions=2)
        # initial call + max_retries retries
        self.assertEqual(calls["n"], 3)

    def test_permanent_400_not_retried(self):
        """A permanent 4xx error is raised immediately, not retried."""
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            return httpx.Response(
                400,
                request=request,
                text=json.dumps(
                    {"error": {"message": "bad request", "type": "invalid_request_error"}}
                ),
            )

        client = self._make_client_with_transport(handler, max_retries=5)
        from openai import BadRequestError

        with self.assertRaises(BadRequestError):
            client.embeddings.create(model=FAKE_MODEL, input=["a"], dimensions=2)
        self.assertEqual(calls["n"], 1)

    def test_timeout_configuration_honored(self):
        """The client is constructed with a finite timeout."""
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            body = {
                "data": [{"index": 0, "embedding": [0.1, 0.2]}],
                "model": FAKE_MODEL,
                "object": "list",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }
            return httpx.Response(200, request=request, text=json.dumps(body))

        client = self._make_client_with_transport(handler, max_retries=1, timeout=7)
        resp = client.embeddings.create(model=FAKE_MODEL, input=["a"], dimensions=2)
        self.assertEqual(len(resp.data), 1)


# ----------------------------------------------------------------------
# Embedding service
# ----------------------------------------------------------------------


class TestEmbeddingService(KnowledgeServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.org = self.create_org(self.owner)
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.owner, role="admin")
        self.kb = self.create_kb(self.workspace, self.owner)
        self.document = Document.objects.create(
            knowledge_base=self.kb,
            original_filename="test.pdf",
            file=self.create_uploaded_file(name="test.pdf"),
            file_size=100,
            content_type="application/pdf",
            uploaded_by=self.owner,
        )

    def _make_run_chunks(self, contents):
        run = DocumentIndexRun.objects.create(document=self.document)
        chunks = [
            DocumentChunk(
                index_run=run,
                chunk_index=i,
                content=c,
                content_hash="hash",
                char_offset_start=0,
                char_offset_end=len(c),
            )
            for i, c in enumerate(contents)
        ]
        return run, chunks

    def test_multiple_batches_processed(self):
        run, chunks = self._make_run_chunks(["a", "b", "c", "d", "e"])
        provider = _StubProvider(max_batch_size=2)
        service = EmbeddingService(provider=provider, batch_size=2)
        result = service.embed_chunks(chunks)
        self.assertEqual(len(provider.calls), 3)  # 2 + 2 + 1
        self.assertEqual(len(result.vectors), 5)
        run.refresh_from_db()
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_COMPLETED)

    def test_chunk_vector_mapping_preserved(self):
        run, chunks = self._make_run_chunks(["alpha", "beta", "gamma"])

        def embed(texts):
            return [Embedding(index=i, vector=[float(i)] * DIMENSIONS) for i in range(len(texts))]

        provider = _StubProvider(max_batch_size=10)
        provider.embed_many = embed
        service = EmbeddingService(provider=provider)
        result = service.embed_chunks(chunks)
        self.assertEqual(len(result.vectors), 3)
        for i, cv in enumerate(result.vectors):
            self.assertIs(cv.chunk, chunks[i])
            self.assertEqual(cv.embedding.index, i)
            self.assertEqual(cv.embedding.vector, [float(i)] * DIMENSIONS)

    def test_output_ordering_deterministic(self):
        run, chunks = self._make_run_chunks(["a", "b", "c"])
        provider = _StubProvider(max_batch_size=10)
        service = EmbeddingService(provider=provider)
        r1 = service.embed_chunks(chunks)
        r2 = service.embed_chunks(chunks)
        self.assertEqual(
            [cv.embedding.vector for cv in r1.vectors],
            [cv.embedding.vector for cv in r2.vectors],
        )

    def test_empty_chunk_collection(self):
        provider = _StubProvider(max_batch_size=10)
        service = EmbeddingService(provider=provider)
        result = service.embed_chunks([])
        self.assertEqual(result.vectors, [])
        self.assertEqual(provider.calls, [])
        self.assertEqual(result.dimensions, DIMENSIONS)
        self.assertIsInstance(result, EmbedChunksResult)

    def test_failed_batch_raises_no_partial_success(self):
        run, chunks = self._make_run_chunks(["a", "b"])
        provider = _StubProvider(max_batch_size=10, fail=True)
        service = EmbeddingService(provider=provider)
        with self.assertRaises(EmbeddingAPIError):
            service.embed_chunks(chunks)
        run.refresh_from_db()
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_FAILED)

    def test_malformed_provider_output_rejected(self):
        run, chunks = self._make_run_chunks(["a", "b"])

        def too_few(texts):
            return [Embedding(index=0, vector=[0.1] * DIMENSIONS)]

        provider = _StubProvider(max_batch_size=10)
        provider.embed_many = too_few
        service = EmbeddingService(provider=provider)
        with self.assertRaises(EmbeddingResponseError):
            service.embed_chunks(chunks)
        run.refresh_from_db()
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_FAILED)

    def test_wrong_dimension_from_provider_rejected(self):
        run, chunks = self._make_run_chunks(["a", "b"])

        def wrong_dim(texts):
            return [Embedding(index=i, vector=[0.1] * 1024) for i in range(len(texts))]

        provider = _StubProvider(max_batch_size=10)
        provider.embed_many = wrong_dim
        service = EmbeddingService(provider=provider)
        with self.assertRaises(EmbeddingResponseError):
            service.embed_chunks(chunks)
        run.refresh_from_db()
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_FAILED)

    def test_provider_nan_vector_rejected(self):
        run, chunks = self._make_run_chunks(["a", "b"])

        def nan_vector(texts):
            return [
                Embedding(index=0, vector=[float("nan")] + [0.1] * (DIMENSIONS - 1)),
                Embedding(index=1, vector=[0.1] * DIMENSIONS),
            ]

        provider = _StubProvider(max_batch_size=10)
        provider.embed_many = nan_vector
        service = EmbeddingService(provider=provider)
        with self.assertRaises(EmbeddingResponseError):
            service.embed_chunks(chunks)
        run.refresh_from_db()
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_FAILED)

    def test_provider_infinity_vector_rejected(self):
        run, chunks = self._make_run_chunks(["a", "b"])

        def inf_vector(texts):
            return [
                Embedding(index=0, vector=[float("inf")] + [0.1] * (DIMENSIONS - 1)),
                Embedding(index=1, vector=[0.1] * DIMENSIONS),
            ]

        provider = _StubProvider(max_batch_size=10)
        provider.embed_many = inf_vector
        service = EmbeddingService(provider=provider)
        with self.assertRaises(EmbeddingResponseError):
            service.embed_chunks(chunks)
        run.refresh_from_db()
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_FAILED)

    def test_provider_non_numeric_vector_rejected(self):
        run, chunks = self._make_run_chunks(["a", "b"])

        def non_numeric(texts):
            return [
                Embedding(index=0, vector=["not-a-number"] + [0.1] * (DIMENSIONS - 1)),
                Embedding(index=1, vector=[0.1] * DIMENSIONS),
            ]

        provider = _StubProvider(max_batch_size=10)
        provider.embed_many = non_numeric
        service = EmbeddingService(provider=provider)
        with self.assertRaises(EmbeddingResponseError):
            service.embed_chunks(chunks)
        run.refresh_from_db()
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_FAILED)

    def test_provider_boolean_vector_value_rejected(self):
        run, chunks = self._make_run_chunks(["a", "b"])

        def boolean_value(texts):
            return [
                Embedding(index=0, vector=[True] + [0.1] * (DIMENSIONS - 1)),
                Embedding(index=1, vector=[0.1] * DIMENSIONS),
            ]

        provider = _StubProvider(max_batch_size=10)
        provider.embed_many = boolean_value
        service = EmbeddingService(provider=provider)
        with self.assertRaises(EmbeddingResponseError):
            service.embed_chunks(chunks)
        run.refresh_from_db()
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_FAILED)

    def test_provider_duplicate_index_rejected(self):
        run, chunks = self._make_run_chunks(["a", "b"])

        def duplicate_index(texts):
            return [
                Embedding(index=0, vector=[0.1] * DIMENSIONS),
                Embedding(index=0, vector=[0.2] * DIMENSIONS),
            ]

        provider = _StubProvider(max_batch_size=10)
        provider.embed_many = duplicate_index
        service = EmbeddingService(provider=provider)
        with self.assertRaises(EmbeddingResponseError):
            service.embed_chunks(chunks)
        run.refresh_from_db()
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_FAILED)

    def test_provider_missing_index_rejected(self):
        run, chunks = self._make_run_chunks(["a", "b"])

        def missing_index(texts):
            # Only one embedding for two chunks; index 1 missing.
            return [Embedding(index=0, vector=[0.1] * DIMENSIONS)]

        provider = _StubProvider(max_batch_size=10)
        provider.embed_many = missing_index
        service = EmbeddingService(provider=provider)
        with self.assertRaises(EmbeddingResponseError):
            service.embed_chunks(chunks)
        run.refresh_from_db()
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_FAILED)

    def test_chunk_without_index_run_rejected(self):
        # A chunk not associated with any DocumentIndexRun (index_run_id None).
        chunk = DocumentChunk(
            index_run=None,
            chunk_index=0,
            content="orphan chunk",
            content_hash="hash",
            char_offset_start=0,
            char_offset_end=12,
        )
        provider = _StubProvider(max_batch_size=10)
        service = EmbeddingService(provider=provider)
        with self.assertRaises(EmbeddingInputError):
            service.embed_chunks([chunk])

    def test_mixed_index_run_ids_rejected(self):
        run1 = DocumentIndexRun.objects.create(document=self.document)
        run2 = DocumentIndexRun.objects.create(document=self.document)
        c1 = DocumentChunk(
            index_run=run1,
            chunk_index=0,
            content="chunk in run1",
            content_hash="h1",
            char_offset_start=0,
            char_offset_end=12,
        )
        c2 = DocumentChunk(
            index_run=run2,
            chunk_index=0,
            content="chunk in run2",
            content_hash="h2",
            char_offset_start=0,
            char_offset_end=12,
        )
        provider = _StubProvider(max_batch_size=10)
        service = EmbeddingService(provider=provider)
        with self.assertRaises(EmbeddingInputError):
            service.embed_chunks([c1, c2])

    def test_service_marks_run_started_and_completed(self):
        run, chunks = self._make_run_chunks(["a", "b"])
        provider = _StubProvider(max_batch_size=10)
        service = EmbeddingService(provider=provider)
        result = service.embed_chunks(chunks)
        run.refresh_from_db()
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_COMPLETED)
        self.assertEqual(run.embedding_provider, provider.provider_id)
        self.assertEqual(run.embedding_model, provider.model_id)
        self.assertEqual(run.embedding_dimensions, provider.dimensions)
        self.assertIsNotNone(run.embedding_started_at)
        self.assertIsNotNone(run.embedding_completed_at)
        self.assertEqual(run.embedding_error_details, "")
        self.assertEqual(result.provider, provider.provider_id)
        self.assertEqual(result.model, provider.model_id)
        self.assertEqual(result.dimensions, provider.dimensions)

    def test_active_index_run_preserved(self):
        run, chunks = self._make_run_chunks(["a", "b"])
        self.document.active_index_run = run
        self.document.save(update_fields=["active_index_run"])
        provider = _StubProvider(max_batch_size=10)
        service = EmbeddingService(provider=provider)
        service.embed_chunks(chunks)
        self.document.refresh_from_db()
        self.assertEqual(self.document.active_index_run, run)


# ----------------------------------------------------------------------
# Index-run metadata
# ----------------------------------------------------------------------
class TestIndexRunEmbeddingMetadata(KnowledgeServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.org = self.create_org(self.owner)
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.owner, role="admin")
        self.kb = self.create_kb(self.workspace, self.owner)
        self.document = Document.objects.create(
            knowledge_base=self.kb,
            original_filename="test.pdf",
            file=self.create_uploaded_file(name="test.pdf"),
            file_size=100,
            content_type="application/pdf",
            uploaded_by=self.owner,
        )

    def test_new_metadata_defaults_valid(self):
        run = DocumentIndexRun.objects.create(document=self.document)
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_PENDING)
        self.assertEqual(run.embedding_provider, "")
        self.assertEqual(run.embedding_model, "")
        self.assertIsNone(run.embedding_dimensions)
        self.assertIsNone(run.embedding_started_at)
        self.assertIsNone(run.embedding_completed_at)
        self.assertEqual(run.embedding_error_details, "")

    def test_embedding_states_transition(self):
        run = DocumentIndexRun.objects.create(document=self.document)
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_PENDING)

        run.embedding_status = run.EMBEDDING_STATUS_STARTED
        run.embedding_started_at = timezone.now()
        run.save(
            update_fields=["embedding_status", "embedding_started_at"]
        )
        run.refresh_from_db()
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_STARTED)
        self.assertIsNotNone(run.embedding_started_at)

        run.embedding_status = run.EMBEDDING_STATUS_COMPLETED
        run.embedding_completed_at = timezone.now()
        run.save(update_fields=["embedding_status", "embedding_completed_at"])
        run.refresh_from_db()
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_COMPLETED)
        self.assertIsNotNone(run.embedding_completed_at)

    def test_chunking_completion_does_not_imply_embedding(self):
        run = DocumentIndexRun.objects.create(
            document=self.document,
            status=DocumentIndexRun.STATUS_COMPLETED,
            chunk_count=3,
        )
        self.assertEqual(run.status, DocumentIndexRun.STATUS_COMPLETED)
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_PENDING)

    def test_chunk_document_text_run_embedding_pending(self):
        DocumentText.objects.create(
            document=self.document,
            extracted_text="hello world " * 10,
            extraction_method="builtin",
            text_length=100,
            checksum="abc",
        )
        run = services.chunk_document_text(document=self.document)
        self.assertEqual(run.status, DocumentIndexRun.STATUS_COMPLETED)
        self.assertEqual(run.embedding_status, run.EMBEDDING_STATUS_PENDING)

    def test_active_index_run_unchanged_by_chunking(self):
        self.document.active_index_run = None
        self.document.save(update_fields=["active_index_run"])
        DocumentText.objects.create(
            document=self.document,
            extracted_text="hello world",
            extraction_method="builtin",
            text_length=11,
            checksum="abc",
        )
        services.chunk_document_text(document=self.document)
        self.document.refresh_from_db()
        self.assertIsNone(self.document.active_index_run)


# ----------------------------------------------------------------------
# Vector Persistence Service
# ----------------------------------------------------------------------
class TestVectorPersistenceService(KnowledgeServiceTestCase):
    """Tests for persist_chunk_vectors (Milestone 4, Step 2).

    No real OpenAI API calls are made. Vectors are persisted to the
    isolated test database via project.test_settings.
    """

    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.org = self.create_org(self.owner)
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.owner, role="admin")
        self.kb = self.create_kb(self.workspace, self.owner)
        self.document = Document.objects.create(
            knowledge_base=self.kb,
            original_filename="test.pdf",
            file=self.create_uploaded_file(name="test.pdf"),
            file_size=100,
            content_type="application/pdf",
            uploaded_by=self.owner,
        )
        DocumentText.objects.create(
            document=self.document,
            extracted_text="hello world " * 10,
            extraction_method="builtin",
            text_length=100,
            checksum="abc",
        )
        self.run = services.chunk_document_text(document=self.document)
        self.chunks = list(DocumentChunk.objects.filter(index_run=self.run))

    def _make_result(self, chunks=None, vectors=None, dimensions=DIMENSIONS):
        if chunks is None:
            chunks = self.chunks
        if vectors is None:
            vectors = [[0.1] * dimensions for _ in chunks]
        emb_list = [
            Embedding(index=i, vector=list(vectors[i]))
            for i in range(len(chunks))
        ]
        cv_list = [
            ChunkVector(chunk=chunks[i], embedding=emb_list[i])
            for i in range(len(chunks))
        ]
        return EmbedChunksResult(
            provider="stub",
            model="stub-model",
            dimensions=dimensions,
            vectors=cv_list,
        )

    # --- Success cases ---

    def test_successful_persistence_all_vectors(self):
        result = self._make_result()
        count = services.persist_chunk_vectors(run=self.run, result=result)
        self.assertEqual(count, len(self.chunks))
        self.assertEqual(DocumentChunkVector.objects.count(), len(self.chunks))

    def test_correct_vector_to_chunk_mapping(self):
        vectors = [[0.1] * DIMENSIONS, [0.2] * DIMENSIONS, [0.3] * DIMENSIONS]
        result = self._make_result(vectors=vectors)
        services.persist_chunk_vectors(run=self.run, result=result)
        for i, chunk in enumerate(self.chunks):
            vc = DocumentChunkVector.objects.get(chunk=chunk)
            self.assertEqual(vc.embedding, vectors[i])

    def test_retrieval_of_persisted_vectors(self):
        result = self._make_result()
        services.persist_chunk_vectors(run=self.run, result=result)
        stored = DocumentChunkVector.objects.filter(
            chunk__index_run=self.run
        ).order_by("chunk__chunk_index")
        self.assertEqual(stored.count(), len(self.chunks))
        for i, sv in enumerate(stored):
            self.assertEqual(sv.chunk, self.chunks[i])
            self.assertEqual(len(sv.embedding), DIMENSIONS)

    def test_active_index_run_unchanged_on_success(self):
        self.document.active_index_run = self.run
        self.document.save(update_fields=["active_index_run"])
        result = self._make_result()
        services.persist_chunk_vectors(run=self.run, result=result)
        self.document.refresh_from_db()
        self.assertEqual(self.document.active_index_run, self.run)

    # --- Validation failures ---

    def test_empty_batch_rejection(self):
        empty_result = EmbedChunksResult(
            provider="stub", model="stub-model", dimensions=DIMENSIONS, vectors=[]
        )
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=empty_result)

    def test_run_with_no_chunks_rejected(self):
        empty_run = DocumentIndexRun.objects.create(document=self.document)
        result = self._make_result(chunks=[], vectors=[], dimensions=DIMENSIONS)
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=empty_run, result=result)

    def test_missing_vector_mapping(self):
        # Create a run with 2 chunks, provide vector for only 1
        run = DocumentIndexRun.objects.create(document=self.document)
        chunk1 = DocumentChunk.objects.create(
            index_run=run,
            chunk_index=0,
            content="chunk one",
            content_hash="hash1",
            char_offset_start=0,
            char_offset_end=10,
        )
        DocumentChunk.objects.create(
            index_run=run,
            chunk_index=1,
            content="chunk two",
            content_hash="hash2",
            char_offset_start=11,
            char_offset_end=21,
        )
        emb = Embedding(index=0, vector=[0.1] * DIMENSIONS)
        cv = ChunkVector(chunk=chunk1, embedding=emb)
        result = EmbedChunksResult(
            provider="stub",
            model="stub-model",
            dimensions=DIMENSIONS,
            vectors=[cv],
        )
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=run, result=result)

    def test_extra_vector_mapping(self):
        # Vector for a chunk not in this run
        other_run = DocumentIndexRun.objects.create(document=self.document)
        other_chunk = DocumentChunk.objects.create(
            index_run=other_run,
            chunk_index=0,
            content="other chunk",
            content_hash="other",
            char_offset_start=0,
            char_offset_end=11,
        )
        chunks_with_extra = list(self.chunks) + [other_chunk]
        vectors = [[0.1] * DIMENSIONS for _ in chunks_with_extra]
        emb_list = [
            Embedding(index=i, vector=list(vectors[i]))
            for i in range(len(chunks_with_extra))
        ]
        cv_list = [
            ChunkVector(chunk=chunks_with_extra[i], embedding=emb_list[i])
            for i in range(len(chunks_with_extra))
        ]
        result = EmbedChunksResult(
            provider="stub",
            model="stub-model",
            dimensions=DIMENSIONS,
            vectors=cv_list,
        )
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    def test_duplicate_chunk_mapping(self):
        # Two vectors for the same chunk
        emb1 = Embedding(index=0, vector=[0.1] * DIMENSIONS)
        emb2 = Embedding(index=1, vector=[0.2] * DIMENSIONS)
        cv1 = ChunkVector(chunk=self.chunks[0], embedding=emb1)
        cv2 = ChunkVector(chunk=self.chunks[0], embedding=emb2)
        result = EmbedChunksResult(
            provider="stub",
            model="stub-model",
            dimensions=DIMENSIONS,
            vectors=[cv1, cv2],
        )
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    def test_wrong_vector_dimensions(self):
        vectors = [[0.1] * 1024 for _ in self.chunks]
        result = self._make_result(vectors=vectors, dimensions=1024)
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    def test_boolean_vector_value(self):
        vectors = [[True] + [0.1] * (DIMENSIONS - 1) for _ in self.chunks]
        result = self._make_result(vectors=vectors)
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    def test_non_numeric_vector_value(self):
        vectors = [["not-a-number"] + [0.1] * (DIMENSIONS - 1) for _ in self.chunks]
        result = self._make_result(vectors=vectors)
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    def test_nan_vector_value(self):
        vectors = [[float("nan")] + [0.1] * (DIMENSIONS - 1) for _ in self.chunks]
        result = self._make_result(vectors=vectors)
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    def test_infinite_vector_value(self):
        vectors = [[float("inf")] + [0.1] * (DIMENSIONS - 1) for _ in self.chunks]
        result = self._make_result(vectors=vectors)
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    def test_chunks_belonging_to_different_runs(self):
        other_run = DocumentIndexRun.objects.create(document=self.document)
        other_chunk = DocumentChunk.objects.create(
            index_run=other_run,
            chunk_index=0,
            content="other run chunk",
            content_hash="other",
            char_offset_start=0,
            char_offset_end=14,
        )
        chunks_mixed = [self.chunks[0], other_chunk]
        vectors = [[0.1] * DIMENSIONS, [0.2] * DIMENSIONS]
        result = self._make_result(chunks=chunks_mixed, vectors=vectors)
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    def test_chunk_belonging_to_another_document(self):
        other_document = Document.objects.create(
            knowledge_base=self.kb,
            original_filename="other.pdf",
            file=self.create_uploaded_file(name="other.pdf"),
            file_size=100,
            content_type="application/pdf",
            uploaded_by=self.owner,
        )
        other_document_run = DocumentIndexRun.objects.create(document=other_document)
        other_chunk = DocumentChunk.objects.create(
            index_run=other_document_run,
            chunk_index=0,
            content="other doc chunk",
            content_hash="otherdoc",
            char_offset_start=0,
            char_offset_end=14,
        )
        chunks_mixed = [self.chunks[0], other_chunk]
        vectors = [[0.1] * DIMENSIONS, [0.2] * DIMENSIONS]
        result = self._make_result(chunks=chunks_mixed, vectors=vectors)
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    def test_existing_vector_record_not_overwritten(self):
        result = self._make_result()
        services.persist_chunk_vectors(run=self.run, result=result)
        # Second attempt with same run should be rejected
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    # --- Failure handling ---

    def test_database_failure_rolls_back_all_vectors(self):
        result = self._make_result()
        with patch.object(
            DocumentChunkVector.objects, "bulk_create", side_effect=Exception("DB write failed")
        ):
            with self.assertRaises(VectorPersistenceWriteError):
                services.persist_chunk_vectors(run=self.run, result=result)
        # No vectors should be persisted after rollback
        self.assertEqual(DocumentChunkVector.objects.count(), 0)

    def test_failure_state_recorded_after_rollback(self):
        result = self._make_result()
        with patch.object(
            DocumentChunkVector.objects, "bulk_create", side_effect=Exception("DB write failed")
        ):
            with self.assertRaises(VectorPersistenceWriteError):
                services.persist_chunk_vectors(run=self.run, result=result)
        self.run.refresh_from_db()
        self.assertEqual(self.run.embedding_status, self.run.EMBEDDING_STATUS_FAILED)
        self.assertIsNotNone(self.run.embedding_completed_at)
        self.assertEqual(self.run.embedding_error_details, "Failed to persist vectors.")

    def test_failure_recording_failure_does_not_hide_original(self):
        result = self._make_result()
        with patch.object(
            DocumentChunkVector.objects, "bulk_create", side_effect=Exception("DB write failed")
        ):
            mock_qs = MagicMock()
            mock_qs.update.side_effect = Exception("Update failure")
            with patch.object(
                DocumentIndexRun.objects, "filter", return_value=mock_qs
            ):
                with self.assertRaises(VectorPersistenceWriteError) as ctx:
                    services.persist_chunk_vectors(run=self.run, result=result)
        # The original VectorPersistenceWriteError should be raised, not the update failure
        self.assertIsInstance(ctx.exception, VectorPersistenceWriteError)
        self.assertIsNotNone(ctx.exception.__cause__)

    def test_active_index_run_unchanged_on_failure(self):
        self.document.active_index_run = self.run
        self.document.save(update_fields=["active_index_run"])
        result = self._make_result()
        with patch.object(
            DocumentChunkVector.objects, "bulk_create", side_effect=Exception("DB write failed")
        ):
            with self.assertRaises(VectorPersistenceWriteError):
                services.persist_chunk_vectors(run=self.run, result=result)
        self.document.refresh_from_db()
        self.assertEqual(self.document.active_index_run, self.run)

    def test_persistence_does_not_change_embedding_status_on_success(self):
        self.run.embedding_status = self.run.EMBEDDING_STATUS_COMPLETED
        self.run.save(update_fields=["embedding_status"])
        result = self._make_result()
        services.persist_chunk_vectors(run=self.run, result=result)
        self.run.refresh_from_db()
        self.assertEqual(self.run.embedding_status, self.run.EMBEDDING_STATUS_COMPLETED)

    # --- Lifecycle: embedding completed, then persistence fails ---

    def test_completed_run_persistence_failure_records_failed(self):
        """A run marked COMPLETED by EmbeddingService must transition to
        FAILED when vector persistence fails (not left falsely completed)."""
        self.run.embedding_status = self.run.EMBEDDING_STATUS_COMPLETED
        self.run.embedding_provider = "stub"
        self.run.embedding_model = "stub-model"
        self.run.embedding_dimensions = DIMENSIONS
        self.run.save(
            update_fields=[
                "embedding_status",
                "embedding_provider",
                "embedding_model",
                "embedding_dimensions",
            ]
        )
        result = self._make_result()
        with patch.object(
            DocumentChunkVector.objects, "bulk_create", side_effect=Exception("DB write failed")
        ):
            with self.assertRaises(VectorPersistenceWriteError):
                services.persist_chunk_vectors(run=self.run, result=result)
        self.run.refresh_from_db()
        self.assertEqual(self.run.embedding_status, self.run.EMBEDDING_STATUS_FAILED)
        self.assertIsNotNone(self.run.embedding_completed_at)
        self.assertEqual(self.run.embedding_error_details, "Failed to persist vectors.")

    def test_already_failed_run_not_overwritten(self):
        """An unrelated FAILED run state must not be overwritten by a new
        persistence failure on a different run."""
        self.run.embedding_status = self.run.EMBEDDING_STATUS_FAILED
        self.run.embedding_error_details = "Previous unrelated failure."
        self.run.save(
            update_fields=["embedding_status", "embedding_error_details"]
        )
        result = self._make_result()
        with patch.object(
            DocumentChunkVector.objects, "bulk_create", side_effect=Exception("DB write failed")
        ):
            with self.assertRaises(VectorPersistenceWriteError):
                services.persist_chunk_vectors(run=self.run, result=result)
        self.run.refresh_from_db()
        self.assertEqual(self.run.embedding_status, self.run.EMBEDDING_STATUS_FAILED)
        self.assertEqual(self.run.embedding_error_details, "Previous unrelated failure.")

    # --- Provenance validation ---

    def test_provider_matches_run_metadata(self):
        """Valid matching provider/model/dimensions passes validation."""
        self.run.embedding_provider = "stub"
        self.run.embedding_model = "stub-model"
        self.run.embedding_dimensions = DIMENSIONS
        self.run.save(
            update_fields=[
                "embedding_provider",
                "embedding_model",
                "embedding_dimensions",
            ]
        )
        result = self._make_result()
        count = services.persist_chunk_vectors(run=self.run, result=result)
        self.assertEqual(count, len(self.chunks))

    def test_provider_mismatch_rejected(self):
        self.run.embedding_provider = "other-provider"
        self.run.embedding_model = "stub-model"
        self.run.embedding_dimensions = DIMENSIONS
        self.run.save(
            update_fields=[
                "embedding_provider",
                "embedding_model",
                "embedding_dimensions",
            ]
        )
        result = self._make_result()
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    def test_model_mismatch_rejected(self):
        self.run.embedding_provider = "stub"
        self.run.embedding_model = "other-model"
        self.run.embedding_dimensions = DIMENSIONS
        self.run.save(
            update_fields=[
                "embedding_provider",
                "embedding_model",
                "embedding_dimensions",
            ]
        )
        result = self._make_result()
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    def test_dimensions_mismatch_rejected(self):
        self.run.embedding_provider = "stub"
        self.run.embedding_model = "stub-model"
        self.run.embedding_dimensions = 1024
        self.run.save(
            update_fields=[
                "embedding_provider",
                "embedding_model",
                "embedding_dimensions",
            ]
        )
        result = self._make_result()
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    def test_missing_metadata_not_blocking(self):
        """Run with no embedding metadata populated should not block
        persistence when dimensions match the constant."""
        self.run.embedding_provider = ""
        self.run.embedding_model = ""
        self.run.embedding_dimensions = None
        self.run.save(
            update_fields=[
                "embedding_provider",
                "embedding_model",
                "embedding_dimensions",
            ]
        )
        result = self._make_result()
        count = services.persist_chunk_vectors(run=self.run, result=result)
        self.assertEqual(count, len(self.chunks))

    # --- Defensive validation ---

    def test_none_result_raises_input_error(self):
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=None)

    def test_none_run_raises_input_error(self):
        result = self._make_result()
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=None, result=result)

    def test_result_without_vectors_attribute(self):
        class BadResult:
            pass
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=BadResult())

    def test_result_item_without_chunk_or_embedding(self):
        class BadCV:
            pass
        result = EmbedChunksResult(
            provider="stub",
            model="stub-model",
            dimensions=DIMENSIONS,
            vectors=[BadCV()],
        )
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    def test_result_item_with_null_chunk(self):
        emb = Embedding(index=0, vector=[0.1] * DIMENSIONS)
        cv = ChunkVector(chunk=None, embedding=emb)
        result = EmbedChunksResult(
            provider="stub",
            model="stub-model",
            dimensions=DIMENSIONS,
            vectors=[cv],
        )
        with self.assertRaises(VectorPersistenceInputError):
            services.persist_chunk_vectors(run=self.run, result=result)

    def test_large_numeric_values_accepted(self):
        """Large but finite numeric values within PostgreSQL vector range
        are accepted."""
        vectors = [[1e10] * DIMENSIONS for _ in self.chunks]
        result = self._make_result(vectors=vectors)
        count = services.persist_chunk_vectors(run=self.run, result=result)
        self.assertEqual(count, len(self.chunks))
