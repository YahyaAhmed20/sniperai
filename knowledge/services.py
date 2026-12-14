import hashlib
import logging
import os

from django.core.exceptions import ValidationError, PermissionDenied
from django.db import transaction
from django.utils import timezone

from organizations.services import (
    can_write_workspace_content,
    workspace_content_queryset,
    workspace_management_queryset,
)

from .extraction import (
    EncryptedPDFError,
    InvalidFileError,
    PageLimitExceededError,
    TextSizeExceededError,
    UnsupportedFileTypeError,
    extract_document,
)
from .models import Document, DocumentText, DocumentChunk, DocumentIndexRun, KnowledgeBase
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
