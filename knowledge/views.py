from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import ValidationError
from django.http import FileResponse, Http404
from django.shortcuts import get_object_or_404, render, redirect
from django.urls import reverse
from django.views.decorators.http import require_POST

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
            "can_write": can_write_workspace_content(request.user, workspace),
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

                # Enqueue background processing instead of blocking the request.
                # The task handles extraction, chunking, embedding, and run
                # activation asynchronously. Document status transitions
                # (pending → processing → completed/failed) are managed by
                # the task and service layer.
                from .tasks import process_document_task

                process_document_task.delay(doc.id)

                messages.success(
                    request,
                    f"Document '{doc.original_filename}' uploaded and queued for processing.",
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
def document_detail(request, org_slug, workspace_slug, kb_slug, document_id):
    """Show a Document's details and indexing status.

    Resolves the workspace and KB through authorization checks, then resolves
    the document through get_authorized_document() so a client-supplied
    document ID is never trusted.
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

    document = services.get_authorized_document(
        actor=request.user,
        document_id=document_id,
        purpose="content",
    )

    # Verify document belongs to the KB in the URL (prevents URL tampering)
    if document.knowledge_base_id != knowledge_base.id:
        raise Http404()

    index_runs = document.index_runs.all()
    can_write = can_write_workspace_content(request.user, workspace)
    can_retry = can_write and document.status in ("failed", "pending")

    return render(
        request,
        "knowledge/document_detail.html",
        {
            "workspace": workspace,
            "knowledge_base": knowledge_base,
            "document": document,
            "index_runs": index_runs,
            "can_write": can_write,
            "can_retry": can_retry,
            "can_read": can_access_workspace_content(request.user, workspace),
        },
    )


@login_required
def document_delete(request, org_slug, workspace_slug, kb_slug, document_id):
    """Delete a Document and its stored file.

    GET renders a confirmation page (read-only, does not mutate).
    POST performs the deletion with CSRF protection.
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

    document = services.get_authorized_document(
        actor=request.user,
        document_id=document_id,
        purpose="content",
    )

    # Verify document belongs to the KB in the URL (prevents URL tampering)
    if document.knowledge_base_id != knowledge_base.id:
        raise Http404()

    if not can_write_workspace_content(request.user, workspace):
        raise Http404()

    if not workspace.is_active:
        raise Http404()

    if not workspace.organization.is_active:
        raise Http404()

    if request.method == "POST":
        try:
            doc_name = services.delete_document(
                actor=request.user,
                document_id=document_id,
            )
            messages.success(
                request,
                f"Document '{doc_name}' was deleted successfully.",
            )
        except ValidationError as exc:
            messages.error(request, str(exc))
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

    return render(
        request,
        "knowledge/document_delete.html",
        {
            "workspace": workspace,
            "knowledge_base": knowledge_base,
            "document": document,
        },
    )


@require_POST
@login_required
def document_retry(request, org_slug, workspace_slug, kb_slug, document_id):
    """Retry text extraction and indexing for a failed Document (POST only).

    Delegates to services.retry_document_processing, which only retries
    documents with status ``pending`` or ``failed``.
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

    document = services.get_authorized_document(
        actor=request.user,
        document_id=document_id,
        purpose="content",
    )

    # Verify document belongs to the KB in the URL (prevents URL tampering)
    if document.knowledge_base_id != knowledge_base.id:
        raise Http404()

    if not can_write_workspace_content(request.user, workspace):
        raise Http404()

    if not workspace.is_active:
        raise Http404()

    if not workspace.organization.is_active:
        raise Http404()

    try:
        services.retry_document_processing(
            actor=request.user,
            document_id=document_id,
        )
        messages.success(
            request,
            f"Document '{document.original_filename}' processing retried.",
        )
    except ValidationError as exc:
        messages.error(request, str(exc))

    return redirect(
        reverse(
            "knowledge:document_detail",
            kwargs={
                "org_slug": org_slug,
                "workspace_slug": workspace_slug,
                "kb_slug": kb_slug,
                "document_id": document_id,
            },
        )
    )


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


@login_required
def knowledge_base_update(request, org_slug, workspace_slug, kb_slug):
    """Update a KnowledgeBase's name, slug, and description.

    GET shows the pre-populated edit form; POST applies the update.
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
        form = KnowledgeBaseForm(request.POST, workspace=workspace)
        if form.is_valid():
            try:
                kb = services.update_knowledge_base(
                    actor=request.user,
                    workspace=workspace,
                    kb_slug=kb_slug,
                    data=form.cleaned_data,
                )
                messages.success(
                    request,
                    f"Knowledge Base '{kb.name}' was updated successfully.",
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
        form = KnowledgeBaseForm(
            workspace=workspace,
            initial={
                "name": knowledge_base.name,
                "slug": knowledge_base.slug,
                "description": knowledge_base.description,
            },
        )

    return render(
        request,
        "knowledge/knowledge_base_update.html",
        {
            "workspace": workspace,
            "knowledge_base": knowledge_base,
            "form": form,
        },
    )


@login_required
def knowledge_base_delete(request, org_slug, workspace_slug, kb_slug):
    """Delete a KnowledgeBase and its documents.

    GET renders a confirmation page (read-only, does not mutate).
    POST performs the deletion with CSRF protection.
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
        try:
            kb_name = services.delete_knowledge_base(
                actor=request.user,
                workspace=workspace,
                kb_slug=kb_slug,
            )
            messages.success(
                request,
                f"Knowledge Base '{kb_name}' was deleted successfully.",
            )
        except ValidationError as exc:
            messages.error(request, str(exc))
        return redirect(
            reverse(
                "knowledge:list",
                kwargs={
                    "org_slug": org_slug,
                    "workspace_slug": workspace_slug,
                },
            )
        )

    return render(
        request,
        "knowledge/knowledge_base_delete.html",
        {
            "workspace": workspace,
            "knowledge_base": knowledge_base,
        },
    )
