from django.contrib import admin

from .models import Document, DocumentChunk, DocumentIndexRun, KnowledgeBase, DocumentText


@admin.register(KnowledgeBase)
class KnowledgeBaseAdmin(admin.ModelAdmin):
    list_display = ("name", "slug", "workspace", "is_active", "created_at")
    list_filter = ("is_active", "created_at", "workspace__organization")
    search_fields = ("name", "slug", "workspace__name", "workspace__slug")
    ordering = ("name",)


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = (
        "original_filename",
        "knowledge_base",
        "status",
        "file_size",
        "uploaded_by",
        "created_at",
    )
    list_filter = ("status", "content_type", "created_at", "knowledge_base__workspace__organization")
    search_fields = (
        "original_filename",
        "file_hash",
        "knowledge_base__name",
        "knowledge_base__slug",
        "uploaded_by__email",
    )
    ordering = ("-created_at",)
    readonly_fields = ("file_hash", "file_size", "content_type", "processed_at", "created_at", "updated_at")


@admin.register(DocumentText)
class DocumentTextAdmin(admin.ModelAdmin):
    list_display = ("document", "extraction_method", "text_length", "extracted_at")
    list_filter = ("extraction_method", "extracted_at")
    search_fields = ("document__original_filename", "document__knowledge_base__name", "checksum")
    readonly_fields = ("document", "extraction_method", "text_length", "extracted_at", "checksum", "extracted_text")
    ordering = ("-extracted_at",)


@admin.register(DocumentIndexRun)
class DocumentIndexRunAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "document",
        "status",
        "chunking_version",
        "chunk_count",
        "started_at",
        "completed_at",
    )
    list_filter = ("status", "chunking_version", "started_at")
    search_fields = ("document__original_filename", "error_details")
    ordering = ("-started_at",)
    readonly_fields = (
        "id",
        "document",
        "status",
        "chunking_version",
        "chunk_count",
        "started_at",
        "completed_at",
        "error_details",
        "embedding_provider",
        "embedding_model",
        "embedding_dimensions",
        "embedding_status",
        "embedding_started_at",
        "embedding_completed_at",
        "embedding_error_details",
    )

    def has_add_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False


@admin.register(DocumentChunk)
class DocumentChunkAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "index_run",
        "chunk_index",
        "content_hash",
        "char_offset_start",
        "char_offset_end",
        "page_number",
        "created_at",
    )
    list_filter = ("index_run__status", "page_number", "created_at")
    search_fields = ("content", "content_hash", "index_run__document__original_filename")
    ordering = ("index_run", "chunk_index")
    readonly_fields = (
        "id",
        "index_run",
        "chunk_index",
        "content",
        "content_hash",
        "char_offset_start",
        "char_offset_end",
        "page_number",
        "created_at",
    )

    def has_add_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False
