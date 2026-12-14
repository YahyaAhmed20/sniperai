"""
Embedding orchestration service.

This service accepts existing :class:`~knowledge.models.DocumentChunk`
objects and a provider implementation, embeds them in batches, and returns a
structured in-memory result. Vectors are NOT persisted here.

Orchestration is kept separate from the provider implementation:
  - The provider owns the external API call and response validation.
  - This service owns batching, ordering, chunk-to-vector mapping,
    dimension validation, and DocumentIndexRun embedding metadata.

No database transaction is held open while making external API requests.
Run metadata is updated in short transactions before and after the API calls.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence

from django.conf import settings
from django.db import transaction
from django.utils import timezone

from knowledge.models import DocumentChunk, DocumentIndexRun
from knowledge.embeddings.exceptions import (
    EmbeddingAPIError,
    EmbeddingInputError,
    EmbeddingResponseError,
)
from knowledge.embeddings.providers import Embedding, EmbeddingProvider

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChunkVector:
    """One input chunk paired with its generated embedding vector."""

    chunk: DocumentChunk
    embedding: Embedding


@dataclass(frozen=True)
class EmbedChunksResult:
    """Structured in-memory result of embedding a collection of chunks.

    Vectors are held in memory only and are NOT persisted. Callers are
    responsible for later vector persistence.
    """

    provider: str
    model: str
    dimensions: int
    vectors: List[ChunkVector]


class EmbeddingService:
    """Orchestrate embedding of DocumentChunk objects through a provider.

    Parameters:
        provider: An :class:`~knowledge.embeddings.providers.EmbeddingProvider`
            implementation.
        batch_size: Maximum number of chunks per provider request. Defaults
            to the ``OPENAI_EMBEDDING_BATCH_SIZE`` setting and is capped at
            the provider's documented ``max_batch_size``.
    """

    def __init__(
        self,
        provider: EmbeddingProvider,
        batch_size: int | None = None,
    ) -> None:
        self.provider = provider
        self.batch_size = batch_size

    def embed_chunks(self, chunks: Iterable[DocumentChunk]) -> EmbedChunksResult:
        """Embed every chunk and return chunk-to-vector mapping.

        Parameters:
            chunks: Existing DocumentChunk objects (all sharing one
                DocumentIndexRun). Order is preserved in the result.

        Returns:
            An :class:`EmbedChunksResult` with vectors in the same order as
            the input chunks. Vectors are not persisted.

        Raises:
            EmbeddingInputError: If chunks are invalid (empty content, not
                sharing one run, or an unsaved run).
            EmbeddingResponseError: If the provider returns missing,
                duplicate, or malformed results.
            EmbeddingAPIError: If a provider batch fails. No partial success
                is returned.
        """
        chunk_list = list(chunks)

        if not chunk_list:
            return EmbedChunksResult(
                provider=self.provider.provider_id,
                model=self.provider.model_id,
                dimensions=self.provider.dimensions,
                vectors=[],
            )

        self._validate_chunks(chunk_list)
        run = chunk_list[0].index_run

        texts = [chunk.content for chunk in chunk_list]

        # Mark the run as embedding started. Short transaction; no API call.
        self._mark_run_started(run)

        try:
            vectors = self._embed_in_batches(chunk_list, texts)
        except Exception:
            # A failed batch must not silently produce a successful result.
            # Mark the run failed and propagate (short transaction; no API call).
            self._mark_run_failed(run)
            raise

        self._mark_run_completed(run)
        return EmbedChunksResult(
            provider=self.provider.provider_id,
            model=self.provider.model_id,
            dimensions=self.provider.dimensions,
            vectors=vectors,
        )

    # -- Validation -------------------------------------------------------

    def _validate_chunks(self, chunks: List[DocumentChunk]) -> None:
        # Every chunk must belong to a saved DocumentIndexRun, and all chunks
        # must share exactly one run. Mixed runs and chunks without a run are
        # rejected explicitly instead of raising AttributeError or silently
        # processing a partial set.
        run_ids = set()
        for chunk in chunks:
            run_id = getattr(chunk, "index_run_id", None)
            if run_id is None:
                raise EmbeddingInputError(
                    f"Chunk {getattr(chunk, 'chunk_index', '?')} is not associated "
                    "with a DocumentIndexRun."
                )
            run_ids.add(run_id)

        if len(run_ids) != 1:
            raise EmbeddingInputError("All chunks must belong to the same DocumentIndexRun.")

        run = chunks[0].index_run
        if not run.pk:
            raise EmbeddingInputError("DocumentIndexRun must be saved before embedding its chunks.")

        for chunk in chunks:
            if not chunk.content or not chunk.content.strip():
                raise EmbeddingInputError(
                    f"Chunk {chunk.chunk_index} has empty or whitespace-only content."
                )

    # -- Embedding result validation --------------------------------------

    def _validate_embedding(self, emb: Embedding, expected: int, batch_index: int) -> None:
        """Validate a single provider embedding result (provider-neutral).

        The service re-validates every embedding rather than trusting the
        provider, so a misbehaving or future provider cannot silently inject
        malformed vectors.
        """
        if not isinstance(emb, Embedding):
            raise EmbeddingResponseError(
                f"Provider returned a non-Embedding result at batch position {batch_index}."
            )
        if not isinstance(emb.index, int) or isinstance(emb.index, bool):
            raise EmbeddingResponseError(
                f"Embedding at batch position {batch_index} has a non-integer index."
            )
        if emb.index < 0 or emb.index >= expected:
            raise EmbeddingResponseError(
                f"Embedding index {emb.index} at batch position {batch_index} is out of range."
            )

        vector = emb.vector
        if not isinstance(vector, (list, tuple)):
            raise EmbeddingResponseError(
                f"Embedding at index {emb.index} does not contain a valid vector sequence."
            )
        if len(vector) != self.provider.dimensions:
            raise EmbeddingResponseError(
                f"Embedding at index {emb.index} has {len(vector)} dimensions; "
                f"expected {self.provider.dimensions}."
            )
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingResponseError(
                    f"Embedding at index {emb.index} contains a non-numeric value."
                )
            if math.isnan(value) or math.isinf(value):
                raise EmbeddingResponseError(
                    f"Embedding at index {emb.index} contains a non-finite value."
                )

    # -- Batching ---------------------------------------------------------

    def _embed_in_batches(
        self,
        chunks: List[DocumentChunk],
        texts: List[str],
    ) -> List[ChunkVector]:
        batch_size = self.batch_size or int(
            getattr(settings, "OPENAI_EMBEDDING_BATCH_SIZE", 100) or 100
        )
        batch_size = max(1, min(batch_size, self.provider.max_batch_size))

        vectors: List[ChunkVector] = []
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            batch_chunks = chunks[start : start + batch_size]

            # External API call: no database transaction is open here.
            embeddings = self.provider.embed_many(batch_texts)

            vectors.extend(self._map_batch(batch_chunks, embeddings))

        return vectors

    def _map_batch(
        self,
        chunks: List[DocumentChunk],
        embeddings: List[Embedding],
    ) -> List[ChunkVector]:
        expected = len(chunks)
        if len(embeddings) != expected:
            raise EmbeddingResponseError(
                f"Expected {expected} embeddings for batch, got {len(embeddings)}."
            )

        seen_indexes = set()
        for batch_index, emb in enumerate(embeddings):
            self._validate_embedding(emb, expected, batch_index)
            if emb.index in seen_indexes:
                raise EmbeddingResponseError(f"Duplicate embedding index {emb.index}.")
            seen_indexes.add(emb.index)

        missing = sorted(set(range(expected)) - seen_indexes)
        if missing:
            raise EmbeddingResponseError(
                f"Missing embedding response items at indexes: {missing}."
            )

        return [
            ChunkVector(chunk=chunks[emb.index], embedding=emb)
            for emb in sorted(embeddings, key=lambda e: e.index)
        ]

    # -- Run metadata transitions -----------------------------------------

    def _mark_run_started(self, run: DocumentIndexRun) -> None:
        with transaction.atomic():
            run.embedding_provider = self.provider.provider_id
            run.embedding_model = self.provider.model_id
            run.embedding_dimensions = self.provider.dimensions
            run.embedding_status = run.EMBEDDING_STATUS_STARTED
            run.embedding_started_at = timezone.now()
            run.embedding_completed_at = None
            run.embedding_error_details = ""
            run.save(
                update_fields=[
                    "embedding_provider",
                    "embedding_model",
                    "embedding_dimensions",
                    "embedding_status",
                    "embedding_started_at",
                    "embedding_completed_at",
                    "embedding_error_details",
                ]
            )

    def _mark_run_completed(self, run: DocumentIndexRun) -> None:
        with transaction.atomic():
            run.embedding_status = run.EMBEDDING_STATUS_COMPLETED
            run.embedding_completed_at = timezone.now()
            run.embedding_error_details = ""
            run.save(
                update_fields=[
                    "embedding_status",
                    "embedding_completed_at",
                    "embedding_error_details",
                ]
            )

    def _mark_run_failed(self, run: DocumentIndexRun) -> None:
        with transaction.atomic():
            run.embedding_status = run.EMBEDDING_STATUS_FAILED
            run.embedding_completed_at = timezone.now()
            run.embedding_error_details = "Embedding failed."
            run.save(
                update_fields=[
                    "embedding_status",
                    "embedding_completed_at",
                    "embedding_error_details",
                ]
            )
