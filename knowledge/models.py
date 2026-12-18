import os
import uuid

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import models

from pgvector.django import HnswIndex, VectorField


ALLOWED_DOCUMENT_EXTENSIONS = {".pdf", ".txt", ".md"}


def document_storage_path(instance, filename):
    """
    Generate a storage path for uploaded documents.

    Never uses the original filename as the path. Instead, uses a UUID-based
    filename with an allowlisted extension extracted from the original file.
    The path is tenant-scoped through organization and workspace IDs.

    Raises ValidationError if the extension is not allowed, or if the
    document is not associated with a saved KnowledgeBase, Workspace, and
    Organization.
    """
    # Extract safe extension (lowercase)
    _, ext = os.path.splitext(filename)
    ext = ext.lower()

    if ext not in ALLOWED_DOCUMENT_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file extension '{ext}'. "
            f"Allowed extensions: {', '.join(sorted(ALLOWED_DOCUMENT_EXTENSIONS))}."
        )

    # Require a saved KnowledgeBase with a valid Workspace and Organization.
    if not instance.knowledge_base_id:
        raise ValidationError(
            "Document must be associated with a saved KnowledgeBase before upload."
        )

    kb = instance.knowledge_base
    if not kb.workspace_id:
        raise ValidationError(
            "KnowledgeBase must be associated with a saved Workspace."
        )
    if not kb.workspace.organization_id:
        raise ValidationError(
            "Workspace must be associated with a saved Organization."
        )

    # POSIX-style "/" separators (works on Windows and Linux).
    return "/".join(
        [
            "knowledge_base_docs",
            str(kb.workspace.organization_id),
            str(kb.workspace_id),
            str(kb.pk),
            f"{uuid.uuid4().hex}{ext}",
        ]
    )


class KnowledgeBase(models.Model):
    workspace = models.ForeignKey(
        "organizations.Workspace",
        on_delete=models.CASCADE,
        related_name="knowledge_bases",
    )
    name = models.CharField(max_length=255)
    slug = models.SlugField(max_length=255)
    description = models.TextField(blank=True)
    is_active = models.BooleanField(default=True)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.PROTECT,
        related_name="knowledge_bases_created",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name"]
        verbose_name = "knowledge base"
        verbose_name_plural = "knowledge bases"
        constraints = [
            models.UniqueConstraint(
                fields=["workspace", "slug"],
                name="unique_knowledge_base_slug_per_workspace",
            )
        ]

    def __str__(self):
        return f"{self.workspace.organization.slug} / {self.workspace.slug} / {self.name}"


class Document(models.Model):
    STATUS_CHOICES = [
        ("pending", "Pending"),
        ("processing", "Processing"),
        ("completed", "Completed"),
        ("failed", "Failed"),
    ]

    knowledge_base = models.ForeignKey(
        "KnowledgeBase",
        on_delete=models.CASCADE,
        related_name="documents",
    )
    original_filename = models.CharField(max_length=255)
    file = models.FileField(upload_to=document_storage_path)
    file_size = models.PositiveBigIntegerField()
    content_type = models.CharField(max_length=100, blank=True)
    file_hash = models.CharField(max_length=64, blank=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="pending")
    error_message = models.TextField(blank=True)
    processed_at = models.DateTimeField(null=True, blank=True)
    uploaded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.PROTECT,
        related_name="documents_uploaded",
    )
    active_index_run = models.ForeignKey(
        "DocumentIndexRun",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="active_for_document",
        help_text="The currently active indexing run for this document. "
        "Invariant: active_index_run.document_id must equal Document.id.",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "document"
        verbose_name_plural = "documents"

    def __str__(self):
        return f"{self.original_filename} ({self.status})"


class DocumentText(models.Model):
    document = models.OneToOneField(
        Document,
        on_delete=models.CASCADE,
        related_name="text_record",
    )
    extracted_text = models.TextField(blank=True, default="")
    extracted_at = models.DateTimeField(null=True, blank=True)
    extraction_method = models.CharField(max_length=50, blank=True, default="")
    text_length = models.PositiveBigIntegerField(default=0)
    checksum = models.CharField(max_length=64, blank=True, default="")

    class Meta:
        verbose_name = "document text"
        verbose_name_plural = "document texts"

    def __str__(self):
        return f"Text record for {self.document.original_filename}"


class DocumentIndexRun(models.Model):
    """Represents one independent indexing attempt for a document.

    A run groups all chunks produced during a single indexing pass. The
    active run for a document is identified via Document.active_index_run,
    not by a status field on this model.

    The run tracks two independent stages:

      * Chunking: tracked by ``status`` / ``started_at`` / ``completed_at`` /
        ``chunk_count`` / ``error_details``.
      * Embedding: tracked by ``embedding_status`` /
        ``embedding_started_at`` / ``embedding_completed_at`` plus the
        provider/model/dimensions that identify the embedding attempt.

    Chunking completion does NOT imply embedding completion; the two stages
    have separate status fields and transitions.
    """

    STATUS_STARTED = "started"
    STATUS_COMPLETED = "completed"
    STATUS_FAILED = "failed"

    STATUS_CHOICES = [
        (STATUS_STARTED, "Started"),
        (STATUS_COMPLETED, "Completed"),
        (STATUS_FAILED, "Failed"),
    ]

    # Embedding status values. Independent of the chunking status above.
    EMBEDDING_STATUS_PENDING = "pending"
    EMBEDDING_STATUS_STARTED = "started"
    EMBEDDING_STATUS_COMPLETED = "completed"
    EMBEDDING_STATUS_FAILED = "failed"

    EMBEDDING_STATUS_CHOICES = [
        (EMBEDDING_STATUS_PENDING, "Pending"),
        (EMBEDDING_STATUS_STARTED, "Started"),
        (EMBEDDING_STATUS_COMPLETED, "Completed"),
        (EMBEDDING_STATUS_FAILED, "Failed"),
    ]

    document = models.ForeignKey(
        "Document",
        on_delete=models.CASCADE,
        related_name="index_runs",
    )
    status = models.CharField(
        max_length=20,
        choices=STATUS_CHOICES,
        default=STATUS_STARTED,
    )
    chunking_version = models.CharField(max_length=64, default="v1")
    started_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    chunk_count = models.PositiveIntegerField(default=0)
    error_details = models.TextField(blank=True, default="")

    # --- Embedding attempt metadata ---
    embedding_provider = models.CharField(max_length=64, blank=True, default="")
    embedding_model = models.CharField(max_length=255, blank=True, default="")
    embedding_dimensions = models.PositiveIntegerField(null=True, blank=True)
    embedding_status = models.CharField(
        max_length=20,
        choices=EMBEDDING_STATUS_CHOICES,
        default=EMBEDDING_STATUS_PENDING,
        blank=True,
    )
    embedding_started_at = models.DateTimeField(null=True, blank=True)
    embedding_completed_at = models.DateTimeField(null=True, blank=True)
    embedding_error_details = models.TextField(blank=True, default="")

    class Meta:
        ordering = ["-started_at"]
        verbose_name = "document index run"
        verbose_name_plural = "document index runs"

    def __str__(self):
        return f"Index run {self.id} for {self.document.original_filename} ({self.status})"


class DocumentChunk(models.Model):
    """Represents one text chunk produced within a single indexing run.

    Every chunk belongs to exactly one DocumentIndexRun. The same chunk_index
    may exist in different runs (e.g. during reindexing), but not twice
    within the same run.
    """

    index_run = models.ForeignKey(
        DocumentIndexRun,
        on_delete=models.CASCADE,
        related_name="chunks",
    )
    chunk_index = models.PositiveIntegerField()
    content = models.TextField()
    content_hash = models.CharField(max_length=64)
    char_offset_start = models.PositiveBigIntegerField()
    char_offset_end = models.PositiveBigIntegerField()
    page_number = models.PositiveIntegerField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["index_run", "chunk_index"]
        verbose_name = "document chunk"
        verbose_name_plural = "document chunks"
        constraints = [
            models.UniqueConstraint(
                fields=["index_run", "chunk_index"],
                name="unique_chunk_index_per_run",
            )
        ]

    def __str__(self):
        return f"Chunk {self.chunk_index} in run {self.index_run_id}"


class DocumentChunkVector(models.Model):
    """One embedding vector for one DocumentChunk within a DocumentIndexRun.

    The vector is stored separately from DocumentChunk to keep indexing runs
    independent and to support reindexing without mutating existing chunks.
    DocumentIndexRun remains the single source of truth for
    embedding_provider / embedding_model / embedding_dimensions; this model
    stores only the vector for the current approved configuration
    (text-embedding-3-small, 1536 dimensions).
    """

    chunk = models.OneToOneField(
        DocumentChunk,
        on_delete=models.CASCADE,
        related_name="vector_record",
        help_text="The text chunk this embedding vector belongs to.",
    )
    embedding = VectorField(dimensions=1536)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = "document chunk vector"
        verbose_name_plural = "document chunk vectors"
        ordering = ["chunk__index_run", "chunk__chunk_index"]
        indexes = [
            HnswIndex(
                fields=["embedding"],
                name="kb_dcv_emb_cosine_hnsw",
                opclasses=["vector_cosine_ops"],
                m=16,
                ef_construction=64,
            ),
        ]

    def __str__(self):
        return f"Vector for chunk {self.chunk_id} (run {self.chunk.index_run_id})"
