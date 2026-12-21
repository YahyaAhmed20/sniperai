"""
Celery tasks for background document processing.

Tasks orchestrate the existing service-layer functions (extraction, chunking,
embedding, vector persistence, run activation) without duplicating processing
logic. All authorization and tenant isolation is enforced through the existing
service functions, plus a tenant-scoped document lookup in the task itself.
"""

from __future__ import annotations

import logging
import os

from celery import shared_task

from knowledge import services
from knowledge.embeddings.openai import OpenAIEmbeddingProvider
from knowledge.embeddings.service import EmbeddingService
from knowledge.models import (
    Document,
    DocumentChunkVector,
    DocumentIndexRun,
)

logger = logging.getLogger(__name__)


def _get_embedding_provider():
    """Instantiate the embedding provider for background indexing.

    Selects the provider via the ``EMBEDDING_PROVIDER`` environment variable
    (``openai`` default, ``gemini``).
    """
    provider_name = os.environ.get("EMBEDDING_PROVIDER", "openai")

    if provider_name == "gemini":
        from knowledge.embeddings.gemini import GeminiEmbeddingProvider

        return GeminiEmbeddingProvider()

    return OpenAIEmbeddingProvider()


@shared_task(bind=True, max_retries=3, default_retry_delay=60)
def process_document_task(self, document_id: int) -> dict:
    """Process a document in the background: extract, chunk, embed, activate.

    Pipeline:
      1. Tenant-isolated document lookup (active KB, workspace, organization).
      2. Extract text (``process_document_text``) — pending/failed → processing → completed/failed.
      3. Chunk text (``chunk_document_text``) — creates DocumentIndexRun.
         Idempotent: skips if a completed run with chunks already exists.
      4. Embed chunks and persist vectors (``persist_chunk_vectors``).
         Idempotent: skips if vectors already exist for the run.
      5. Activate the run (``activate_index_run``) — idempotent.

    All state transitions use conditional atomic updates in the service layer,
    so concurrent or duplicate task executions cannot create duplicate chunks,
    vectors, or index runs.

    Parameters:
        document_id: Primary key of the Document to process.

    Returns:
        A dict with the document id and final status.
    """
    # --- Step 1: Tenant-isolated document lookup ---
    # Only process documents whose KB, workspace, and organization are active.
    # This prevents a stale task from processing a document in a deactivated
    # tenant. User-level authorization is enforced at enqueue time (the view).
    try:
        document = (
            Document.objects.select_related(
                "knowledge_base",
                "knowledge_base__workspace",
                "knowledge_base__workspace__organization",
            )
            .get(
                id=document_id,
                knowledge_base__is_active=True,
                knowledge_base__workspace__is_active=True,
                knowledge_base__workspace__organization__is_active=True,
            )
        )
    except Document.DoesNotExist:
        logger.error("Document %s not found or tenant inactive; cannot process.", document_id)
        return {"document_id": document_id, "status": "not_found"}

    # --- Step 2: Extract text ---
    # process_document_text uses a conditional atomic update (pending/failed
    # → processing), so it is safe to call repeatedly. Already-completed
    # documents are returned unchanged.
    try:
        document = services.process_document_text(document=document)
    except Exception as exc:
        logger.exception("Document %s: extraction failed — %s", document_id, exc)
        try:
            self.retry(exc=exc)
        except self.MaxRetriesExceededError:
            logger.error("Document %s: max retries exceeded for extraction.", document_id)
        return {"document_id": document_id, "status": "failed"}

    if document.status != "completed":
        # Extraction failed or document already processed; nothing more to do.
        return {
            "document_id": document_id,
            "status": document.status,
            "error_message": document.error_message,
        }

    # --- Step 3: Chunk (idempotent) ---
    # Skip chunking if a completed run with chunks already exists. This
    # prevents duplicate runs/chunks when retrying after a downstream failure.
    existing_run = (
        DocumentIndexRun.objects.filter(
            document=document,
            status=DocumentIndexRun.STATUS_COMPLETED,
        )
        .prefetch_related("chunks")
        .first()
    )

    if existing_run is not None and existing_run.chunks.exists():
        run = existing_run
    else:
        try:
            run = services.chunk_document_text(document=document)
        except Exception as exc:
            logger.exception("Document %s: chunking failed — %s", document_id, exc)
            try:
                self.retry(exc=exc)
            except self.MaxRetriesExceededError:
                logger.error("Document %s: max retries exceeded for chunking.", document_id)
            return {"document_id": document_id, "status": "failed"}

    # --- Step 4: Embed and persist vectors (idempotent) ---
    # Skip embedding if vectors already exist for this run. persist_chunk_vectors
    # raises VectorPersistenceInputError if vectors already exist, so we check
    # first to make retries safe after a downstream (activation) failure.
    chunks = list(run.chunks.all().order_by("chunk_index"))
    vectors_exist = DocumentChunkVector.objects.filter(
        chunk__index_run=run
    ).exists()

    if chunks and not vectors_exist:
        try:
            provider = _get_embedding_provider()
            embedding_service = EmbeddingService(provider=provider)
            result = embedding_service.embed_chunks(chunks)
            services.persist_chunk_vectors(run=run, result=result)
        except Exception as exc:
            logger.exception(
                "Document %s: embedding/vector persistence failed — %s",
                document_id,
                exc,
            )
            try:
                self.retry(exc=exc)
            except self.MaxRetriesExceededError:
                logger.error(
                    "Document %s: max retries exceeded for embedding.", document_id
                )
            return {"document_id": document_id, "status": "failed"}

    # --- Step 5: Activate (idempotent) ---
    try:
        services.activate_index_run(run=run)
    except Exception as exc:
        # Activation failure does not mean chunks/vectors are missing — the
        # run is still valid, just not marked active. Log and return completed
        # with a warning so retries don't re-run earlier stages.
        logger.exception("Document %s: run activation failed — %s", document_id, exc)
        return {
            "document_id": document_id,
            "status": "completed",
            "warning": f"Run not activated: {exc}",
        }

    return {"document_id": document_id, "status": "completed"}
