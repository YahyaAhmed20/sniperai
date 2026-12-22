import hashlib
import logging
import math
import os
from dataclasses import dataclass
from typing import List

from django.core.exceptions import ValidationError, PermissionDenied
from django.db import IntegrityError, transaction
from django.db.models import F
from django.utils import timezone

from organizations.services import (
    can_access_workspace_content,
    can_write_workspace_content,
    workspace_content_queryset,
    workspace_management_queryset,
)

from .embeddings.exceptions import EmbeddingAPIError
from .embeddings.providers import Embedding
from .embeddings.service import EmbedChunksResult
from pgvector.django import CosineDistance
from .extraction import (
    EncryptedPDFError,
    InvalidFileError,
    PageLimitExceededError,
    TextSizeExceededError,
    UnsupportedFileTypeError,
    extract_document,
)
from .models import Document, DocumentText, DocumentChunk, DocumentChunkVector, DocumentIndexRun, KnowledgeBase
from .chunking import ChunkingConfig, DefaultTokenCounter, chunk_text

logger = logging.getLogger(__name__)

ALLOWED_DOCUMENT_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_DOCUMENT_SIZE = 10 * 1024 * 1024  # 10 MB


class MissingDocumentTextError(Exception):
    """Raised when a document has no DocumentText record."""


class EmptyDocumentTextError(Exception):
    """Raised when DocumentText.extracted_text is empty or whitespace-only."""


class ChunkingError(Exception):
    """Raised when chunking fails unexpectedly."""


def create_knowledge_base(*, actor, workspace, data):
    """Create a KnowledgeBase within the supplied workspace.

    Requires:
      - Active actor
      - Active workspace and organization
      - can_write_workspace_content(actor, workspace)
    """
    if not actor.is_active:
        raise ValidationError("User is not active and cannot create a knowledge base.")

    if not workspace.is_active:
        raise ValidationError(
            "Cannot create a knowledge base in an inactive workspace."
        )

    if not workspace.organization.is_active:
        raise ValidationError(
            "Cannot create a knowledge base in a workspace belonging to an inactive organization."
        )

    if not can_write_workspace_content(actor, workspace):
        raise PermissionDenied(
            "You do not have permission to create knowledge bases in this workspace."
        )

    name = (data.get("name") or "").strip()
    slug = (data.get("slug") or "").strip()
    description = (data.get("description") or "").strip()

    if not name:
        raise ValidationError("Name is required.")
    if not slug:
        raise ValidationError("Slug is required.")

    if KnowledgeBase.objects.filter(workspace=workspace, slug=slug).exists():
        raise ValidationError(
            "A knowledge base with this slug already exists in this workspace."
        )

    kb = KnowledgeBase.objects.create(
        workspace=workspace,
        name=name,
        slug=slug,
        description=description,
        created_by=actor,
    )
    return kb


def update_knowledge_base(*, actor, workspace, kb_slug, data):
    """Update a KnowledgeBase's name, slug, and description.

    Requires:
      - Active actor
      - Active workspace and organization
      - can_write_workspace_content(actor, workspace)
      - The KnowledgeBase exists in the workspace
    """
    if not actor.is_active:
        raise ValidationError("User is not active and cannot update a knowledge base.")

    if not workspace.is_active:
        raise ValidationError(
            "Cannot update a knowledge base in an inactive workspace."
        )

    if not workspace.organization.is_active:
        raise ValidationError(
            "Cannot update a knowledge base in a workspace belonging to an inactive organization."
        )

    if not can_write_workspace_content(actor, workspace):
        raise PermissionDenied(
            "You do not have permission to update knowledge bases in this workspace."
        )

    try:
        kb = KnowledgeBase.objects.get(workspace=workspace, slug=kb_slug)
    except KnowledgeBase.DoesNotExist:
        raise ValidationError("Knowledge base not found.")

    name = (data.get("name") or "").strip()
    slug = (data.get("slug") or "").strip()
    description = (data.get("description") or "").strip()

    if not name:
        raise ValidationError("Name is required.")
    if not slug:
        raise ValidationError("Slug is required.")

    if (
        KnowledgeBase.objects.filter(workspace=workspace, slug=slug)
        .exclude(pk=kb.pk)
        .exists()
    ):
        raise ValidationError(
            "A knowledge base with this slug already exists in this workspace."
        )

    kb.name = name
    kb.slug = slug
    kb.description = description
    kb.save()
    return kb


def delete_knowledge_base(*, actor, workspace, kb_slug):
    """Delete a KnowledgeBase and its related documents.

    Deletion cascades to the KnowledgeBase's documents (FK on_delete=CASCADE).

    Requires:
      - Active actor
      - Active workspace and organization
      - can_write_workspace_content(actor, workspace)
      - The KnowledgeBase exists in the workspace
    """
    if not actor.is_active:
        raise ValidationError("User is not active and cannot delete a knowledge base.")

    if not workspace.is_active:
        raise ValidationError(
            "Cannot delete a knowledge base in an inactive workspace."
        )

    if not workspace.organization.is_active:
        raise ValidationError(
            "Cannot delete a knowledge base in a workspace belonging to an inactive organization."
        )

    if not can_write_workspace_content(actor, workspace):
        raise PermissionDenied(
            "You do not have permission to delete knowledge bases in this workspace."
        )

    try:
        kb = KnowledgeBase.objects.get(workspace=workspace, slug=kb_slug)
    except KnowledgeBase.DoesNotExist:
        raise ValidationError("Knowledge base not found.")

    kb_name = kb.name
    kb.delete()
    return kb_name


def delete_document(*, actor, document_id):
    """Delete a Document and its stored file.

    Deletion cascades to DocumentText, DocumentIndexRun, DocumentChunk, and
    DocumentChunkVector via FK on_delete=CASCADE. The physical stored file
    is removed explicitly because Django does not auto-delete FileField
    storage on model deletion.

    Requires:
      - Active actor
      - Document exists and actor has content access (tenant isolation)
      - Active workspace and organization
      - can_write_workspace_content(actor, workspace)
    """
    if not actor.is_active:
        raise ValidationError("User is not active and cannot delete documents.")

    document = get_authorized_document(
        actor=actor, document_id=document_id, purpose="content"
    )
    workspace = document.knowledge_base.workspace

    if not workspace.is_active:
        raise ValidationError(
            "Cannot delete a document in an inactive workspace."
        )

    if not workspace.organization.is_active:
        raise ValidationError(
            "Cannot delete a document in a workspace belonging to an inactive organization."
        )

    if not can_write_workspace_content(actor, workspace):
        raise PermissionDenied(
            "You do not have permission to delete documents in this workspace."
        )

    # Remove the physical file from storage before deleting the model row.
    # Django does not auto-delete FileField storage on model deletion.
    if document.file and document.file.storage.exists(document.file.name):
        document.file.storage.delete(document.file.name)

    document_name = document.original_filename
    document.delete()
    return document_name


def retry_document_processing(*, actor, document_id):
    """Retry text extraction and indexing for a failed or pending Document.

    Delegates to ``process_document_text``, which only transitions documents
    with status ``pending`` or ``failed`` to ``processing``. Completed or
    already-processing documents are returned unchanged.

    Requires:
      - Active actor
      - Document exists and actor has content access (tenant isolation)
      - Active workspace and organization
      - can_write_workspace_content(actor, workspace)
    """
    if not actor.is_active:
        raise ValidationError(
            "User is not active and cannot retry document processing."
        )

    document = get_authorized_document(
        actor=actor, document_id=document_id, purpose="content"
    )
    workspace = document.knowledge_base.workspace

    if not workspace.is_active:
        raise ValidationError(
            "Cannot retry document processing in an inactive workspace."
        )

    if not workspace.organization.is_active:
        raise ValidationError(
            "Cannot retry document processing in a workspace belonging to an inactive organization."
        )

    if not can_write_workspace_content(actor, workspace):
        raise PermissionDenied(
            "You do not have permission to retry document processing in this workspace."
        )

    if document.status not in ("pending", "failed"):
        raise ValidationError(
            f"Document processing cannot be retried from status '{document.status}'."
        )

    return process_document_text(document=document)


def upload_document(*, actor, knowledge_base, uploaded_file):
    """Upload a document to a KnowledgeBase.

    Requires:
      - Active actor
      - Active KnowledgeBase, Workspace, and Organization
      - can_write_workspace_content(actor, workspace)

    Validates extension and size server-side. Calculates SHA-256
    incrementally without loading the entire file into memory.
    Cleans up the stored file if database persistence fails.
    """
    if not actor.is_active:
        raise ValidationError("User is not active and cannot upload documents.")

    if not knowledge_base.is_active:
        raise ValidationError("Cannot upload to an inactive knowledge base.")

    workspace = knowledge_base.workspace
    if not workspace.is_active:
        raise ValidationError("Cannot upload to an inactive workspace.")

    if not workspace.organization.is_active:
        raise ValidationError(
            "Cannot upload to a workspace belonging to an inactive organization."
        )

    if not can_write_workspace_content(actor, workspace):
        raise PermissionDenied(
            "You do not have permission to upload documents to this workspace."
        )

    # Validate extension independently of form / browser MIME type
    _, ext = os.path.splitext(uploaded_file.name)
    ext = ext.lower()
    if ext not in ALLOWED_DOCUMENT_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file extension '{ext}'. "
            f"Allowed extensions: {', '.join(sorted(ALLOWED_DOCUMENT_EXTENSIONS))}."
        )

    # Validate maximum size
    if uploaded_file.size > MAX_DOCUMENT_SIZE:
        raise ValidationError("File exceeds maximum size of 10 MB.")

    # Reject empty files
    if uploaded_file.size == 0:
        raise ValidationError("Empty files are not allowed.")

    # Calculate SHA-256 incrementally (chunked, no full read into memory)
    file_hash = hashlib.sha256()
    uploaded_file.seek(0)
    for chunk in uploaded_file.chunks():
        file_hash.update(chunk)
    uploaded_file.seek(0)

    file_hash_hex = file_hash.hexdigest()

    document = Document(
        knowledge_base=knowledge_base,
        original_filename=uploaded_file.name,
        file=uploaded_file,
        file_size=uploaded_file.size,
        content_type=getattr(uploaded_file, "content_type", "") or "",
        file_hash=file_hash_hex,
        status="pending",
        uploaded_by=actor,
    )

    try:
        with transaction.atomic():
            document.save()
    except Exception:
        # Clean up the stored file if database persistence fails
        if document.file and document.file.storage.exists(document.file.name):
            document.file.storage.delete(document.file.name)
        raise

    return document


_EXTRACTION_EXCEPTIONS = (
    InvalidFileError,
    EncryptedPDFError,
    PageLimitExceededError,
    TextSizeExceededError,
    UnsupportedFileTypeError,
)


def _safe_error_message(exc: Exception) -> str:
    """Return a user-safe error message without technical details."""
    if isinstance(exc, _EXTRACTION_EXCEPTIONS):
        return str(exc)
    return "Failed to extract text from the document."


def process_document_text(*, document: Document) -> Document:
    """Extract text from a document and persist it to DocumentText.

    State machine:
      pending/failed -> processing  (conditional atomic update)
      processing -> completed       (on successful extraction)
      processing -> failed          (on extraction error or unexpected failure)

    File read and extraction run OUTSIDE any DB transaction.
    Only the final state persist happens inside a short transaction.

    The original file is never modified or deleted.
    """
    # Conditional atomic claim: only pending or failed can move to processing
    claimed = Document.objects.filter(
        id=document.id,
        status__in=["pending", "failed"],
    ).update(status="processing")

    if not claimed:
        # Already processing or completed - avoid parallel work
        return Document.objects.get(id=document.id)

    document.refresh_from_db()

    # --- Extract text OUTSIDE any transaction (no DB locks during file I/O) ---
    error_message = ""
    extracted_text = ""
    extraction_method = ""
    text_length = 0
    checksum = ""

    try:
        document.file.open("rb")
        try:
            result = extract_document(document.file, document.original_filename)
        finally:
            document.file.close()

        extracted_text = result.extracted_text
        extraction_method = result.extraction_method
        text_length = result.text_length
        checksum = result.checksum
    except Exception as exc:
        # Log the full traceback internally for diagnostics. Only the
        # exception class name is included in the log message; str(exc) is
        # intentionally omitted because storage/retrieval exceptions (e.g.
        # requests.HTTPError) can embed signed Cloudinary URLs, which must
        # never be written to logs.
        logger.exception(
            "Document %s: document retrieval or extraction failed — %s",
            document.id,
            exc.__class__.__name__,
        )
        error_message = _safe_error_message(exc)

    # --- Persist results in a short transaction (no file I/O inside) ---
    try:
        with transaction.atomic():
            document.refresh_from_db()

            if document.status != "processing":
                return document

            now = timezone.now()

            if error_message:
                # Clear any stale DocumentText from a previous successful extraction
                # so a failed status never leaves misleading extracted text behind.
                DocumentText.objects.filter(document=document).delete()
                document.status = "failed"
                document.error_message = error_message
                document.processed_at = now
                document.save(
                    update_fields=["status", "error_message", "processed_at", "updated_at"]
                )
            else:
                DocumentText.objects.update_or_create(
                    document=document,
                    defaults={
                        "extracted_text": extracted_text,
                        "extracted_at": now,
                        "extraction_method": extraction_method,
                        "text_length": text_length,
                        "checksum": checksum,
                    },
                )
                document.status = "completed"
                document.error_message = ""
                document.processed_at = now
                document.save(
                    update_fields=["status", "error_message", "processed_at", "updated_at"]
                )
    except Exception as exc:
        # Unexpected failure during or after state persistence. The document may
        # be left in "processing" status. Attempt a conditional recovery to
        # "failed" only if the status is still "processing"; never overwrite a
        # document that reached "completed". Log everything; do not mask the
        # original error.
        logger.exception(
            "Unexpected error while persisting document %s extraction result: %s",
            document.id,
            exc,
        )
        try:
            _attempt_recovery_to_failed(
                document,
                "Failed to process the document due to an unexpected error.",
            )
        except Exception:
            # Recovery itself failed (e.g., database unavailable). Log but do
            # not mask the original error below.
            logger.exception(
                "Recovery failed for document %s; original error will be re-raised.",
                document.id,
            )
        raise

    return document


def _attempt_recovery_to_failed(document: Document, safe_message: str) -> None:
    """Best-effort transition from processing to failed.

    Only updates if the document is still in "processing" status. Never
    overwrites a document that reached "completed". Logs the recovery attempt
    and any recovery failure without masking the original error.
    """
    try:
        updated = Document.objects.filter(
            id=document.id,
            status="processing",
        ).update(
            status="failed",
            error_message=safe_message,
            processed_at=timezone.now(),
        )
        if updated:
            logger.info(
                "Document %s recovered from processing to failed after unexpected error.",
                document.id,
            )
    except Exception as recovery_exc:
        # Database unavailable or other persistence failure during recovery.
        # Log but do not mask the original error.
        logger.exception(
            "Failed to recover document %s from processing to failed: %s",
            document.id,
            recovery_exc,
        )


def get_authorized_document(*, actor, document_id, purpose="content"):
    """Return a Document the actor is authorized to reference.
    document by raw ID without tenant scoping.

    purpose:
      - "content": requires full content-access policy (org active + active
        OrganizationMembership + active WorkspaceMembership). Used for
        downloading or reading the actual file.
      - "management": requires workspace management access (org owner or org
        admin, or workspace admin with active OrganizationMembership). Used
        only for metadata/membership management, NEVER for file downloads.

    Raises ValidationError for unknown purpose values.
    Raises PermissionDenied for unauthorized access (does not leak existence).

    Strict rule: purpose="management" must never authorize file downloads.
    File downloads and content reads always require purpose="content".
    """
    if purpose not in ("content", "management"):
        raise ValidationError(f"Invalid purpose: {purpose!r}")

    if not actor.is_active:
        raise PermissionDenied("You do not have access to this document.")

    if purpose == "content":
        document = Document.objects.filter(
            id=document_id,
            knowledge_base__workspace__in=workspace_content_queryset(actor),
        ).first()
    else:
        document = Document.objects.filter(
            id=document_id,
            knowledge_base__workspace__in=workspace_management_queryset(actor),
        ).first()

    if document is None:
        raise PermissionDenied("You do not have access to this document.")

    return document


def chunk_document_text(*, document: Document) -> DocumentIndexRun:
    """Chunk a document's extracted text and persist chunks under a new run.

    Steps:
      1. Verify document is saved and has DocumentText.
      2. Verify extracted_text is non-empty.
      3. Create DocumentIndexRun with status='started'.
      4. Generate chunks via chunk_text() (pure, outside transaction).
      5. Save DocumentChunk rows inside a short transaction.
      6. Update chunk_count and set run status to 'completed'.
      7. On failure: set run status to 'failed', delete any partial chunks.

    Does NOT modify Document.active_index_run, Document.status, or DocumentText.
    Does NOT delete previous runs.

    Returns:
      The created DocumentIndexRun (status='completed' on success).

    Raises:
      MissingDocumentTextError: Document has no DocumentText record.
      EmptyDocumentTextError: extracted_text is empty or whitespace-only.
      ChunkingError: Chunking or persistence failed.
    """
    # Verify document is saved
    if not document.pk:
        raise ChunkingError("Document must be saved before chunking.")

    # Verify DocumentText exists
    try:
        text_record = DocumentText.objects.get(document=document)
    except DocumentText.DoesNotExist:
        raise MissingDocumentTextError(
            f"Document {document.id} has no extracted text. "
            "Run extract_document first."
        )

    extracted_text = text_record.extracted_text
    if not extracted_text or not extracted_text.strip():
        raise EmptyDocumentTextError(
            f"Document {document.id} has no extractable text to chunk."
        )

    # Create run
    run = DocumentIndexRun.objects.create(
        document=document,
        status=DocumentIndexRun.STATUS_STARTED,
        chunking_version="v1",
    )

    # Generate chunks OUTSIDE transaction (pure computation, no DB locks)
    try:
        chunk_results = chunk_text(
            extracted_text,
            token_counter=DefaultTokenCounter(),
            config=ChunkingConfig(),
        )
    except Exception as exc:
        # Log technical details for operators; do not expose to user
        logger.exception(
            "Unexpected error chunking document %s: %s",
            document.id,
            exc,
        )
        try:
            run.status = DocumentIndexRun.STATUS_FAILED
            run.completed_at = timezone.now()
            run.error_details = "Failed to chunk document text."
            run.save(update_fields=["status", "completed_at", "error_details"])
        except Exception:
            # If marking the run failed also fails, do not mask the original
            # chunking exception. Log and re-raise the original.
            logger.exception(
                "Failed to mark run %s as failed after chunking error.",
                run.id,
            )
        raise ChunkingError("Failed to chunk document text.") from exc

    if not chunk_results:
        # No chunks produced (should not happen for non-empty text, but handle)
        run.status = DocumentIndexRun.STATUS_COMPLETED
        run.completed_at = timezone.now()
        run.chunk_count = 0
        run.save(update_fields=["status", "completed_at", "chunk_count"])
        return run

    # Persist chunks inside a short transaction
    try:
        with transaction.atomic():
            chunk_objs = []
            for result in chunk_results:
                chunk_objs.append(
                    DocumentChunk(
                        index_run=run,
                        chunk_index=result.chunk_index,
                        content=result.content,
                        content_hash=result.content_hash,
                        char_offset_start=result.char_offset_start,
                        char_offset_end=result.char_offset_end,
                    )
                )
            DocumentChunk.objects.bulk_create(chunk_objs)

            run.chunk_count = len(chunk_results)
            run.status = DocumentIndexRun.STATUS_COMPLETED
            run.completed_at = timezone.now()
            run.save(
                update_fields=["chunk_count", "status", "completed_at"]
            )
    except Exception as exc:
        # Delete any partial chunks (cleanup). If cleanup fails, log but
        # do not prevent marking the run as failed.
        cleanup_error = None
        try:
            DocumentChunk.objects.filter(index_run=run).delete()
        except Exception as cleanup_exc:
            cleanup_error = cleanup_exc
            logger.exception(
                "Cleanup of partial chunks failed for document %s: %s",
                document.id,
                cleanup_exc,
            )

        # Mark run as failed regardless of cleanup outcome
        try:
            run.status = DocumentIndexRun.STATUS_FAILED
            run.completed_at = timezone.now()
            run.error_details = "Failed to persist document chunks."
            run.save(update_fields=["status", "completed_at", "error_details"])
        except Exception:
            # If marking the run failed also fails, do not mask the
            # original persistence exception. Log and re-raise original.
            logger.exception(
                "Failed to mark run %s as failed after persistence error.",
                run.id,
            )
        logger.exception(
            "Unexpected error persisting chunks for document %s: %s",
            document.id,
            exc,
        )
        raise ChunkingError("Failed to persist document chunks.") from exc

    return run


class VectorPersistenceError(Exception):
    """Base exception for vector persistence failures."""


class VectorPersistenceInputError(VectorPersistenceError):
    """Raised when vector persistence input validation fails."""


class VectorPersistenceWriteError(VectorPersistenceError):
    """Raised when vector persistence database write fails."""


class ActivationError(Exception):
    """Raised when index run activation fails validation."""


VECTOR_DIMENSIONS = 1536


def persist_chunk_vectors(
    *,
    run: DocumentIndexRun,
    result: EmbedChunksResult,
) -> int:
    """
    Persist embedding vectors for chunks in an index run.

    Validates the entire batch before any database write. All vectors are
    saved inside a single ``transaction.atomic()`` block using ``bulk_create``.
    On failure, the transaction rolls back completely and the run is marked
    as failed in a separate transaction.

    Parameters:
        run: The DocumentIndexRun whose chunks' vectors should be persisted.
        result: An EmbedChunksResult from EmbeddingService.embed_chunks().

    Returns:
        The number of vectors persisted.

    Raises:
        VectorPersistenceInputError: If validation fails (missing chunks,
            duplicate mappings, wrong dimensions, non-finite values, etc.).
        VectorPersistenceWriteError: If the database write fails.
    """
    # --- Defensive input validation (no AttributeError/TypeError leaks) ---
    if run is None:
        raise VectorPersistenceInputError(
            "DocumentIndexRun is required."
        )
    if result is None:
        raise VectorPersistenceInputError(
            "EmbedChunksResult is required."
        )

    # Validate run exists and is saved
    if not run.pk:
        raise VectorPersistenceInputError(
            "DocumentIndexRun must be saved before persisting vectors."
        )

    # Validate run belongs to a document
    if not run.document_id:
        raise VectorPersistenceInputError(
            "DocumentIndexRun must be associated with a document."
        )

    # --- Embedding provenance validation ---
    # When run metadata is populated, the result must match exactly.
    if run.embedding_provider:
        if result.provider != run.embedding_provider:
            raise VectorPersistenceInputError(
                f"Result provider ({result.provider!r}) does not match run "
                f"embedding provider ({run.embedding_provider!r})."
            )
    if run.embedding_model:
        if result.model != run.embedding_model:
            raise VectorPersistenceInputError(
                f"Result model ({result.model!r}) does not match run "
                f"embedding model ({run.embedding_model!r})."
            )
    if run.embedding_dimensions is not None:
        if result.dimensions != run.embedding_dimensions:
            raise VectorPersistenceInputError(
                f"Result dimensions ({result.dimensions}) do not match run "
                f"embedding dimensions ({run.embedding_dimensions})."
            )

    # Get all chunks for this run
    chunks = list(run.chunks.all())
    if not chunks:
        raise VectorPersistenceInputError(
            "DocumentIndexRun has no chunks to persist vectors for."
        )

    # Validate result is not empty
    try:
        vectors = list(result.vectors)
    except (TypeError, AttributeError):
        raise VectorPersistenceInputError(
            "EmbedChunksResult.vectors is not iterable."
        )
    if not vectors:
        raise VectorPersistenceInputError("No vectors to persist.")

    # Build chunk lookup by pk
    chunks_by_pk = {chunk.pk: chunk for chunk in chunks}

    # Validate every vector maps to a chunk in this run, no duplicates
    chunk_pks_seen = set()
    for cv in vectors:
        try:
            chunk = cv.chunk
            emb = cv.embedding
        except AttributeError:
            raise VectorPersistenceInputError(
                "Embedding result item is missing chunk or embedding."
            )
        if chunk is None or emb is None:
            raise VectorPersistenceInputError(
                "Embedding result item has a null chunk or embedding."
            )
        if chunk.pk not in chunks_by_pk:
            raise VectorPersistenceInputError(
                f"Chunk {chunk.pk} does not belong to index run {run.id}."
            )
        if chunk.pk in chunk_pks_seen:
            raise VectorPersistenceInputError(
                f"Duplicate chunk mapping for chunk {chunk.pk}."
            )
        chunk_pks_seen.add(chunk.pk)

    # Check for missing chunk mappings (every chunk must have a vector)
    missing_pks = set(chunks_by_pk.keys()) - chunk_pks_seen
    if missing_pks:
        raise VectorPersistenceInputError(
            f"Missing vector mappings for chunks: {sorted(missing_pks)}."
        )

    # Validate each embedding vector
    for cv in vectors:
        emb = cv.embedding
        if not isinstance(emb, Embedding):
            raise VectorPersistenceInputError(
                "Provider returned a non-Embedding result."
            )
        vector = emb.vector
        if not isinstance(vector, (list, tuple)):
            raise VectorPersistenceInputError(
                f"Embedding at index {emb.index} does not contain a valid "
                "vector sequence."
            )
        if len(vector) != VECTOR_DIMENSIONS:
            raise VectorPersistenceInputError(
                f"Embedding at index {emb.index} has {len(vector)} dimensions; "
                f"expected {VECTOR_DIMENSIONS}."
            )
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise VectorPersistenceInputError(
                    f"Embedding at index {emb.index} contains a non-numeric "
                    "value."
                )
            try:
                if math.isnan(value) or math.isinf(value):
                    raise VectorPersistenceInputError(
                        f"Embedding at index {emb.index} contains a non-finite "
                        "value."
                    )
            except TypeError:
                raise VectorPersistenceInputError(
                    f"Embedding at index {emb.index} contains a non-numeric "
                    "value."
                )

    # Check for existing vectors (duplicate persistence attempt)
    existing_count = DocumentChunkVector.objects.filter(
        chunk__in=chunks
    ).count()
    if existing_count > 0:
        raise VectorPersistenceInputError(
            "Vectors already exist for one or more chunks in this index run."
        )

    # Atomic persistence
    try:
        with transaction.atomic():
            vector_objs = [
                DocumentChunkVector(
                    chunk=cv.chunk,
                    embedding=list(cv.embedding.vector),
                )
                for cv in vectors
            ]
            DocumentChunkVector.objects.bulk_create(vector_objs)
    except IntegrityError as exc:
        # OneToOne constraint violation - duplicate persistence attempt
        logger.exception(
            "Duplicate vector persistence attempt for run %s", run.id
        )
        raise VectorPersistenceInputError(
            "Vectors already exist for one or more chunks in this index run."
        ) from exc
    except Exception as exc:
        # Rollback is automatic with transaction.atomic()
        # Mark run as failed in separate transaction. Do not overwrite an
        # already-FAILED status (unrelated prior failure). Any other status
        # (including COMPLETED from EmbeddingService) transitions to FAILED
        # because vector persistence did not succeed.
        try:
            DocumentIndexRun.objects.filter(
                id=run.id,
            ).exclude(
                embedding_status=run.EMBEDDING_STATUS_FAILED,
            ).update(
                embedding_status=run.EMBEDDING_STATUS_FAILED,
                embedding_completed_at=timezone.now(),
                embedding_error_details="Failed to persist vectors.",
            )
        except Exception:
            # If recording failure also fails, log without hiding the original
            logger.exception(
                "Failed to mark run %s as failed after vector persistence error.",
                run.id,
            )

        logger.exception(
            "Unexpected error persisting vectors for document %s: %s",
            run.document_id,
            exc,
        )
        raise VectorPersistenceWriteError("Failed to persist vectors.") from exc

    return len(vector_objs)


def activate_index_run(*, run: DocumentIndexRun) -> None:
    """
    Activate a DocumentIndexRun as the document's active_index_run.

    Validates all preconditions inside a single transaction.atomic() block.
    The DocumentIndexRun is re-fetched from the database by primary key so
    that any in-memory tampering of ``document_id`` cannot cause activation
    against the wrong document. The target document is locked with
    select_for_update() inside the same transaction, and active_index_run is
    updated within that transaction. On any failure, the transaction rolls
    back and active_index_run remains unchanged.

    Preconditions:
      - run is saved (has a primary key).
      - run is associated with a document (from the database record).
      - run.chunking status is DocumentIndexRun.STATUS_COMPLETED.
      - run.embedding_status is DocumentIndexRun.EMBEDDING_STATUS_COMPLETED.
      - run.embedding_dimensions equals VECTOR_DIMENSIONS (1536).
      - run has at least one DocumentChunk.
      - every DocumentChunk in the run has a DocumentChunkVector.
      - number of DocumentChunkVector records equals number of chunks.
      - run belongs to the locked document.

    On success, document.active_index_run is set to run and only that field
    is saved. Old runs, chunks, and vectors are never deleted.

    Raises:
        ActivationError: If any validation precondition fails.
    """
    if run is None:
        raise ActivationError("DocumentIndexRun is required.")
    if not run.pk:
        raise ActivationError("DocumentIndexRun must be saved before activation.")

    with transaction.atomic():
        # Re-fetch the run from the database so in-memory changes to
        # document_id (or any other field) cannot bypass validation.
        db_run = DocumentIndexRun.objects.select_for_update().get(pk=run.pk)

        if not db_run.document_id:
            raise ActivationError(
                "DocumentIndexRun must be associated with a document."
            )

        # Lock the target document inside the same transaction.
        document = Document.objects.select_for_update().get(
            pk=db_run.document_id
        )

        # Verify the run actually belongs to this document (DB relationship).
        if document.pk != db_run.document_id:
            raise ActivationError(
                f"DocumentIndexRun {db_run.id} does not belong to document "
                f"{document.id}."
            )

        # Chunking must be completed.
        if db_run.status != DocumentIndexRun.STATUS_COMPLETED:
            raise ActivationError(
                f"DocumentIndexRun {db_run.id} chunking status is "
                f"'{db_run.status}', expected "
                f"'{DocumentIndexRun.STATUS_COMPLETED}'."
            )

        # Embedding must be completed.
        if (
            db_run.embedding_status
            != DocumentIndexRun.EMBEDDING_STATUS_COMPLETED
        ):
            raise ActivationError(
                f"DocumentIndexRun {db_run.id} embedding status is "
                f"'{db_run.embedding_status}', expected "
                f"'{DocumentIndexRun.EMBEDDING_STATUS_COMPLETED}'."
            )

        # Dimensions must match.
        if db_run.embedding_dimensions != VECTOR_DIMENSIONS:
            raise ActivationError(
                f"DocumentIndexRun {db_run.id} embedding dimensions is "
                f"{db_run.embedding_dimensions}, expected {VECTOR_DIMENSIONS}."
            )

        # Run must not be empty.
        chunks = DocumentChunk.objects.filter(index_run=db_run)
        chunk_count = chunks.count()
        if chunk_count == 0:
            raise ActivationError(
                f"DocumentIndexRun {db_run.id} has no chunks to activate."
            )

        # Every chunk must have a vector record, and counts must match.
        vector_count = DocumentChunkVector.objects.filter(
            chunk__index_run=db_run
        ).count()
        if vector_count != chunk_count:
            raise ActivationError(
                f"DocumentIndexRun {db_run.id} has {chunk_count} chunks but "
                f"{vector_count} vector records."
            )

        # All checks passed — activate. Only active_index_run is saved.
        document.active_index_run = db_run
        document.save(update_fields=["active_index_run"])


# ----------------------------------------------------------------------
# Semantic Search
# ----------------------------------------------------------------------


class SemanticSearchError(Exception):
    """Raised when semantic search input validation fails."""


@dataclass(frozen=True)
class SemanticSearchResult:
    """A single semantic search result."""

    chunk: DocumentChunk
    document: Document
    distance: float
    similarity: float


MAX_SEARCH_LIMIT = 100


def semantic_search(
    *,
    query_text: str,
    knowledge_base: KnowledgeBase,
    actor,
    provider,
    limit: int = 10,
    threshold: float | None = None,
) -> List[SemanticSearchResult]:
    """
    Execute a semantic search over chunks in the given knowledge base.

    Search is restricted to vectors belonging to the document's active index
    run (Document.active_index_run). Inactive KnowledgeBase, Workspace, or
    Organization are excluded. Access is validated via the existing
    can_access_workspace_content() permission check — raw Organization or
    Workspace IDs are never trusted.

    Parameters:
        query_text: The user's natural-language query.
        knowledge_base: The KnowledgeBase to search within.
        actor: The user performing the search (for permission checks).
        provider: An EmbeddingProvider used to embed the query.
        limit: Maximum number of results (1..MAX_SEARCH_LIMIT).
        threshold: Optional minimum similarity (0..1). Results with similarity
            below this value are excluded.

    Returns:
        A list of SemanticSearchResult ordered by cosine distance ascending
        (most similar first).

    Raises:
        SemanticSearchError: If input validation fails.
        PermissionDenied: If the actor cannot access the workspace content.
        EmbeddingAPIError: If the embedding provider fails.
    """
    # --- Validate query text ---
    if not query_text or not query_text.strip():
        raise SemanticSearchError("Query text is required.")

    # --- Validate knowledge base and actor access ---
    if knowledge_base is None:
        raise SemanticSearchError("Knowledge base is required.")

    if not knowledge_base.is_active:
        raise SemanticSearchError("Knowledge base is not active.")

    workspace = knowledge_base.workspace
    if not workspace.is_active:
        raise SemanticSearchError("Workspace is not active.")

    if not workspace.organization.is_active:
        raise SemanticSearchError("Organization is not active.")

    if not can_access_workspace_content(actor, workspace):
        raise PermissionDenied("You do not have access to this workspace content.")

    # --- Validate limit ---
    if isinstance(limit, bool):
        raise SemanticSearchError("Limit must be an integer, not a boolean.")
    if not isinstance(limit, int):
        raise SemanticSearchError("Limit must be an integer.")
    if limit < 1:
        raise SemanticSearchError("Limit must be at least 1.")
    if limit > MAX_SEARCH_LIMIT:
        limit = MAX_SEARCH_LIMIT

    # --- Validate threshold ---
    if threshold is not None:
        if isinstance(threshold, bool):
            raise SemanticSearchError("Threshold must be a number, not a boolean.")
        if not isinstance(threshold, (int, float)):
            raise SemanticSearchError("Threshold must be a number.")
        threshold = float(threshold)
        if not (0.0 <= threshold <= 1.0):
            raise SemanticSearchError("Threshold must be between 0 and 1.")

    # --- Embed the query ---
    try:
        query_embedding = provider.embed_query(query_text)
    except EmbeddingAPIError:
        raise
    except Exception as exc:
        raise EmbeddingAPIError(
            "Embedding provider request failed.",
            provider=getattr(provider, "provider_id", None),
            status_code=None,
            error_category="provider_error",
        ) from exc

    # --- Validate query embedding ---
    if query_embedding is None:
        raise SemanticSearchError("Embedding provider returned no result.")
    if not hasattr(query_embedding, "vector"):
        raise SemanticSearchError("Embedding result has no vector attribute.")
    if not isinstance(query_embedding.vector, (list, tuple)):
        raise SemanticSearchError("Embedding provider returned an invalid vector.")
    if len(query_embedding.vector) != VECTOR_DIMENSIONS:
        raise SemanticSearchError(
            f"Query embedding has {len(query_embedding.vector)} dimensions; "
            f"expected {VECTOR_DIMENSIONS}."
        )
    for value in query_embedding.vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SemanticSearchError("Embedding contains a non-numeric value.")
        if math.isnan(value) or math.isinf(value):
            raise SemanticSearchError("Embedding contains a non-finite value.")

    # --- Execute search ---
    # Only vectors whose DocumentIndexRun is the document's active_index_run
    # are eligible. This excludes old/incomplete runs automatically.
    results_qs = (
        DocumentChunkVector.objects.filter(
            chunk__index_run__document__knowledge_base=knowledge_base,
            chunk__index_run__document__active_index_run=F(
                "chunk__index_run__id"
            ),
            chunk__index_run__status=DocumentIndexRun.STATUS_COMPLETED,
            chunk__index_run__embedding_status=DocumentIndexRun.EMBEDDING_STATUS_COMPLETED,
            chunk__index_run__embedding_dimensions=VECTOR_DIMENSIONS,
            chunk__index_run__document__status="completed",
            chunk__index_run__document__knowledge_base__workspace__is_active=True,
            chunk__index_run__document__knowledge_base__workspace__organization__is_active=True,
            chunk__index_run__document__knowledge_base__is_active=True,
        )
        .annotate(distance=CosineDistance("embedding", list(query_embedding.vector)))
    )

    # Apply threshold at the database level BEFORE limit, so results that
    # satisfy the threshold but appear beyond the first `limit` rows are
    # still considered for inclusion.
    if threshold is not None:
        results_qs = results_qs.filter(distance__lte=1.0 - threshold)

    results_qs = results_qs.order_by("distance")[:limit]

    results: List[SemanticSearchResult] = []
    for vec in results_qs:
        chunk = vec.chunk
        document = chunk.index_run.document
        distance = float(vec.distance)
        similarity = 1.0 - distance
        results.append(
            SemanticSearchResult(
                chunk=chunk,
                document=document,
                distance=distance,
                similarity=similarity,
            )
        )

    return results
