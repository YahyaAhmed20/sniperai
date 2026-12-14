from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import ValidationError
from django.http import FileResponse, Http404
from django.shortcuts import get_object_or_404, render, redirect
from django.urls import reverse

import logging

from organizations.services import (
    can_access_workspace_content,
    can_write_workspace_content,
    workspace_content_queryset,
)

from . import services
from .forms import DocumentUploadForm, KnowledgeBaseForm
from .models import Document, KnowledgeBase

logger = logging.getLogger(__name__)


@login_required
def knowledge_base_list(request, org_slug, workspace_slug):
    """List active KnowledgeBases in an authorized workspace.

    The workspace is resolved through the content-authorization queryset,
    so a client-supplied workspace ID is never trusted.
    The org_slug must match the workspace's organization slug.
    """
    workspace = get_object_or_404(
        workspace_content_queryset(request.user),
        slug=workspace_slug,
    )
    if workspace.organization.slug != org_slug:
        raise Http404()
    knowledge_bases = KnowledgeBase.objects.filter(
        workspace=workspace,
        is_active=True,
    ).order_by("name")
    return render(
        request,
        "knowledge/knowledge_base_list.html",
        {
            "workspace": workspace,
            "knowledge_bases": knowledge_bases,
        },
    )


@login_required
def knowledge_base_detail(request, org_slug, workspace_slug, kb_slug):
    """Show a KnowledgeBase and its documents within an authorized workspace.

    Document URLs and contents are not exposed.
    The org_slug must match the workspace's organization slug.
    """
    workspace = get_object_or_404(
        workspace_content_queryset(request.user),
        slug=workspace_slug,
    )
    if workspace.organization.slug != org_slug:
        raise Http404()
    knowledge_base = get_object_or_404(
        KnowledgeBase.objects.filter(workspace=workspace, is_active=True),
        slug=kb_slug,
    )
    documents = knowledge_base.documents.order_by("-created_at")
    return render(
        request,
        "knowledge/knowledge_base_detail.html",
        {
            "workspace": workspace,
            "knowledge_base": knowledge_base,
            "documents": documents,
            "can_write": can_write_workspace_content(request.user, workspace),
            "can_read": can_access_workspace_content(request.user, workspace),
        },
    )


@login_required
def document_upload(request, org_slug, workspace_slug, kb_slug):
    """Upload a document to an authorized KnowledgeBase.

    The KnowledgeBase is resolved through authorized workspace content
    access, so a client-supplied workspace or KB ID is never trusted.
    """
    workspace = get_object_or_404(
        workspace_content_queryset(request.user),
        slug=workspace_slug,
    )
    if workspace.organization.slug != org_slug:
        raise Http404()

    knowledge_base = get_object_or_404(
        KnowledgeBase.objects.filter(workspace=workspace, is_active=True),
        slug=kb_slug,
    )

    if not can_write_workspace_content(request.user, workspace):
        raise Http404()

    if not workspace.is_active:
        raise Http404()

    if not workspace.organization.is_active:
        raise Http404()

    if request.method == "POST":
        form = DocumentUploadForm(request.POST, request.FILES)
        if form.is_valid():
            try:
                doc = services.upload_document(
                    actor=request.user,
                    knowledge_base=knowledge_base,
                    uploaded_file=form.cleaned_data["file"],
                )

                # Process text extraction after the upload transaction is committed.
                # File I/O happens outside any DB transaction inside process_document_text.
                try:
                    doc = services.process_document_text(document=doc)
                    if doc.status == "completed":
                        messages.success(
                            request,
                            f"Document '{doc.original_filename}' uploaded and processed successfully.",
                        )
                    else:
                        messages.warning(
                            request,
                            f"Document '{doc.original_filename}' was uploaded, but text extraction failed: {doc.error_message}",
                        )
                except Exception as exc:
                    # Unexpected processing failure (e.g., database error during
                    # state persistence). Log for operators; show a safe message
                    # to the user. The document may be left in "processing"
                    # status and can be retried via process_document_text.
                    logger.exception(
                        "Unexpected error processing document %s: %s",
                        doc.original_filename,
                        exc,
                    )
                    messages.warning(
                        request,
                        f"Document '{doc.original_filename}' was uploaded, but text processing encountered an error.",
                    )

                return redirect(
                    reverse(
                        "knowledge:detail",
                        kwargs={
                            "org_slug": org_slug,
                            "workspace_slug": workspace_slug,
                            "kb_slug": kb_slug,
                        },
                    )
                )
            except ValidationError as exc:
                messages.error(request, str(exc))
    else:
        form = DocumentUploadForm()

    return render(
        request,
        "knowledge/document_upload.html",
        {
            "workspace": workspace,
            "knowledge_base": knowledge_base,
            "form": form,
        },
    )


@login_required
def document_download(request, org_slug, workspace_slug, kb_slug, document_id):
    """Download a document from an authorized KnowledgeBase.

    Resolves the document through get_authorized_document() with purpose="content".
    Never fetches a document by raw ID without authorization.
    Returns the file as an attachment using FileResponse.
    """
    # Resolve workspace first (enforces org_slug match and tenant isolation)
    workspace = get_object_or_404(
        workspace_content_queryset(request.user),
        slug=workspace_slug,
    )
    if workspace.organization.slug != org_slug:
        raise Http404()

    # Resolve KB (enforces active KB within authorized workspace)
    knowledge_base = get_object_or_404(
        KnowledgeBase.objects.filter(workspace=workspace, is_active=True),
        slug=kb_slug,
    )

    # Resolve document through authorized content access only
    document = services.get_authorized_document(
        actor=request.user,
        document_id=document_id,
        purpose="content",
    )

    # Verify document belongs to the KB in the URL (prevents URL tampering)
    if document.knowledge_base_id != knowledge_base.id:
        raise Http404()

    # Verify the physical file exists
    if not document.file or not document.file.storage.exists(document.file.name):
        raise Http404()

    # Return as attachment with safe filename (Django handles encoding)
    response = FileResponse(document.file.open("rb"), as_attachment=True, filename=document.original_filename)
    return response


@login_required
def knowledge_base_create(request, org_slug, workspace_slug):
    """Create a new KnowledgeBase in an authorized workspace.

    The workspace is resolved through the content-authorization queryset,
    so a client-supplied workspace ID is never trusted.
    The org_slug must match the workspace's organization slug.
    """
    workspace = get_object_or_404(
        workspace_content_queryset(request.user),
        slug=workspace_slug,
    )
    if workspace.organization.slug != org_slug:
        raise Http404()

    if not can_write_workspace_content(request.user, workspace):
        raise Http404()

    if not workspace.is_active:
        raise Http404()

    if not workspace.organization.is_active:
        raise Http404()

    if request.method == "POST":
        form = KnowledgeBaseForm(request.POST, workspace=workspace)
        if form.is_valid():
            try:
                kb = services.create_knowledge_base(
                    actor=request.user,
                    workspace=workspace,
                    data=form.cleaned_data,
                )
                messages.success(
                    request,
                    f"Knowledge Base '{kb.name}' was created successfully.",
                )
                return redirect(
                    reverse(
                        "knowledge:detail",
                        kwargs={
                            "org_slug": org_slug,
                            "workspace_slug": workspace_slug,
                            "kb_slug": kb.slug,
                        },
                    )
                )
            except ValidationError as exc:
                messages.error(request, str(exc))
    else:
        form = KnowledgeBaseForm(workspace=workspace)

    return render(
        request,
        "knowledge/knowledge_base_create.html",
        {
            "workspace": workspace,
            "form": form,
        },
    )
