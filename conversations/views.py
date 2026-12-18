"""
JSON API views and chat interface for conversations.

Views are thin and delegate to the service layer. All authorization is
enforced at the service level. Responses are JSON for API endpoints and
HTML for the chat interface.
"""

from __future__ import annotations

import json
import logging

from django.contrib.auth.decorators import login_required
from django.core.exceptions import ValidationError, PermissionDenied
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.csrf import csrf_protect
from django.views.decorators.http import require_http_methods

from organizations.services import (
    can_access_workspace_content,
    can_write_workspace_content,
    workspace_content_queryset,
)
from knowledge.models import KnowledgeBase
from knowledge.embeddings.llm import GroqLLMProvider, OpenAILLMProvider

from . import services
from .models import Conversation

logger = logging.getLogger(__name__)


def _get_embedding_provider():
    """Instantiate the embedding provider for RAG.

    Selects the provider via the ``EMBEDDING_PROVIDER`` environment variable
    (``openai`` default, ``gemini``). In tests, this can be monkeypatched to
    return a fake provider.
    """
    import os

    provider_name = os.environ.get("EMBEDDING_PROVIDER", "openai")

    if provider_name == "gemini":
        from knowledge.embeddings.gemini import GeminiEmbeddingProvider

        return GeminiEmbeddingProvider()

    # Default: OpenAI embedding provider.
    from knowledge.embeddings.openai import OpenAIEmbeddingProvider

    return OpenAIEmbeddingProvider()


def _get_llm_provider():
    """Instantiate the LLM provider for answer generation.

    Selects the provider via the ``LLM_PROVIDER`` environment variable
    (``openai`` default, ``groq``). Requires the matching API key to be set;
    raises if missing.
    """
    import os

    provider_name = os.environ.get("LLM_PROVIDER", "openai")

    if provider_name == "groq":
        return GroqLLMProvider()

    # Default: OpenAI LLM provider.
    return OpenAILLMProvider()


def _resolve_workspace(request: HttpRequest, org_slug: str, workspace_slug: str):
    """Resolve and authorize a workspace from URL slugs.

    Never trusts raw workspace IDs — uses the content-authorization
    queryset and verifies the org_slug matches.
    Raises PermissionDenied (not 404) to avoid leaking whether another
    tenant's workspace exists.
    """
    workspace = workspace_content_queryset(request.user).filter(
        slug=workspace_slug
    ).first()
    if workspace is None:
        raise PermissionDenied("You do not have access to this workspace.")
    if workspace.organization.slug != org_slug:
        raise PermissionDenied(
            "Organization slug does not match workspace."
        )
    if not workspace.organization.is_active:
        raise PermissionDenied("Organization is not active.")
    if not workspace.is_active:
        raise PermissionDenied("Workspace is not active.")
    return workspace


def _resolve_knowledge_base(
    workspace, kb_slug: str
) -> KnowledgeBase:
    """Resolve and authorize a knowledge base within a workspace.

    Raises PermissionDenied (not 404) to avoid leaking KB existence.
    """
    kb = get_object_or_404(
        KnowledgeBase.objects.filter(workspace=workspace, is_active=True),
        slug=kb_slug,
    )
    return kb


def _resolve_conversation(
    request: HttpRequest,
    conversation_id: int,
    knowledge_base: KnowledgeBase = None,
) -> Conversation:
    """Resolve and authorize a conversation for the current user.

    Uses a tenant-scoped queryset — never trusts raw IDs.
    Optionally verifies the conversation belongs to the given knowledge base.
    """
    accessible_workspaces = workspace_content_queryset(request.user)
    filters = {
        "id": conversation_id,
        "workspace__in": accessible_workspaces,
    }
    if knowledge_base is not None:
        filters["knowledge_base_id"] = knowledge_base.id
    try:
        return Conversation.objects.select_related(
            "knowledge_base", "knowledge_base__workspace"
        ).get(**filters)
    except Conversation.DoesNotExist:
        raise PermissionDenied("You do not have access to this conversation.")


def _parse_json_body(request: HttpRequest) -> dict:
    """Parse a JSON request body safely.

    Rejects non-object bodies (lists, strings, numbers) with a clear
    ValidationError so views can return a safe 400 response.
    """
    try:
        parsed = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        raise ValidationError("Invalid JSON body.")
    except AttributeError:
        raise ValidationError("Invalid request body.")
    if not isinstance(parsed, dict):
        raise ValidationError("Request body must be a JSON object.")
    return parsed


def _json_error(message: str, status: int = 400) -> JsonResponse:
    """Return a safe JSON error response without internal details."""
    return JsonResponse({"error": message}, status=status)


def _json_success(data: dict, status: int = 200) -> JsonResponse:
    """Return a safe JSON success response."""
    return JsonResponse({"ok": True, **data}, status=status)


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------


@login_required
@csrf_protect
@require_http_methods(["GET", "POST"])
def conversation_list_create(
    request: HttpRequest,
    org_slug: str,
    workspace_slug: str,
    kb_slug: str,
) -> JsonResponse:
    """List conversations or create a new one.

    GET: Requires read access (can_access_workspace_content).
    POST: Requires write access (can_write_workspace_content).
    """
    workspace = _resolve_workspace(request, org_slug, workspace_slug)
    knowledge_base = _resolve_knowledge_base(workspace, kb_slug)

    if request.method == "GET":
        # GET requires read access only.
        if not can_access_workspace_content(request.user, workspace):
            return _json_error(
                "You do not have permission to access this workspace.", 403
            )
        conversations = services.list_conversations(
            actor=request.user,
            workspace=workspace,
            knowledge_base=knowledge_base,
        )
        data = [
            {
                "id": c.id,
                "title": c.title,
                "is_archived": c.is_archived,
                "created_at": c.created_at,
                "updated_at": c.updated_at,
                "message_count": c.message_count,
                "last_message_preview": c.last_message_preview,
            }
            for c in conversations
        ]
        return _json_success({"conversations": data})

    # POST: Create conversation — requires write access.
    if not can_write_workspace_content(request.user, workspace):
        return _json_error(
            "You do not have permission to create conversations in this workspace.", 403
        )

    try:
        body = _parse_json_body(request)
    except ValidationError as exc:
        return _json_error(str(exc))

    title = body.get("title")
    if title is not None:
        if not isinstance(title, str):
            return _json_error("Title must be a string.")
        title = title.strip()
        if not title:
            title = None
        elif len(title) > services.DEFAULT_TITLE_MAX:
            return _json_error(
                f"Title exceeds maximum length of {services.DEFAULT_TITLE_MAX} characters."
            )

    try:
        conversation = services.create_conversation(
            actor=request.user,
            workspace=workspace,
            knowledge_base=knowledge_base,
            title=title,
        )
    except PermissionDenied as exc:
        return _json_error(str(exc), 403)
    except ValidationError as exc:
        return _json_error(str(exc))

    return _json_success(
        {
            "conversation": {
                "id": conversation.id,
                "title": conversation.title,
                "knowledge_base_id": conversation.knowledge_base_id,
                "is_archived": conversation.is_archived,
                "created_at": conversation.created_at.isoformat(),
                "updated_at": conversation.updated_at.isoformat(),
            }
        },
        status=201,
    )


@login_required
@csrf_protect
@require_http_methods(["GET", "POST"])
def conversation_detail_send(
    request: HttpRequest,
    org_slug: str,
    workspace_slug: str,
    kb_slug: str,
    conversation_id: int,
) -> JsonResponse:
    """Get conversation detail or send a message.

    GET: Return conversation with all messages.
    POST: Send a user message and get an assistant response.
    """
    workspace = _resolve_workspace(request, org_slug, workspace_slug)
    knowledge_base = _resolve_knowledge_base(workspace, kb_slug)

    # Verify the conversation belongs to this knowledge base (KB isolation).
    conversation = _resolve_conversation(
        request, conversation_id, knowledge_base=knowledge_base
    )

    if request.method == "GET":
        # GET requires read access.
        if not can_access_workspace_content(request.user, workspace):
            return _json_error(
                "You do not have permission to access this workspace.", 403
            )
        detail = services.get_conversation_detail(
            actor=request.user,
            conversation_id=conversation.id,
            knowledge_base=knowledge_base,
        )
        return _json_success(
            {
                "conversation": {
                    "id": detail.id,
                    "title": detail.title,
                    "knowledge_base_id": detail.knowledge_base_id,
                    "knowledge_base_name": detail.knowledge_base_name,
                    "is_archived": detail.is_archived,
                    "created_at": detail.created_at,
                    "updated_at": detail.updated_at,
                    "messages": [
                        {
                            "id": m.id,
                            "role": m.role,
                            "content": m.content,
                            "created_at": m.created_at,
                        }
                        for m in detail.messages
                    ],
                }
            }
        )

    # POST: Send message — requires write access.
    if not can_write_workspace_content(request.user, workspace):
        return _json_error(
            "You do not have permission to send messages in this workspace.", 403
        )

    try:
        body = _parse_json_body(request)
    except ValidationError as exc:
        return _json_error(str(exc))

    content = body.get("content", "")
    if not isinstance(content, str) or not content.strip():
        return _json_error("Message content is required.")
    content = content.strip()
    max_len = services.MAX_MESSAGE_LENGTH
    if len(content) > max_len:
        return _json_error(
            f"Message exceeds maximum length of {max_len} characters."
        )

    # Reject client-supplied assistant role — only the system creates assistant messages.
    if body.get("role") == "assistant":
        return _json_error("Client-submitted assistant messages are not allowed.")

    try:
        embedding_provider = _get_embedding_provider()
        llm_provider = _get_llm_provider()
    except Exception as exc:
        logger.exception("Failed to initialize LLM providers")
        return _json_error("AI service is not configured.")

    try:
        result = services.send_message(
            conversation=conversation,
            actor=request.user,
            content=content,
            embedding_provider=embedding_provider,
            llm_provider=llm_provider,
        )
    except PermissionDenied as exc:
        return _json_error(str(exc), 403)
    except ValidationError as exc:
        return _json_error(str(exc))

    response_data = {
        "user_message": {
            "id": result.user_message.id,
            "role": result.user_message.role,
            "content": result.user_message.content,
            "created_at": result.user_message.created_at,
        },
        "answer": result.answer,
        "sources": result.sources,
        "has_context": result.has_context,
        "retrieval_metadata": result.retrieval_metadata,
    }
    if result.assistant_message:
        response_data["assistant_message"] = {
            "id": result.assistant_message.id,
            "role": result.assistant_message.role,
            "content": result.assistant_message.content,
            "created_at": result.assistant_message.created_at,
        }
    if result.rag_error:
        response_data["rag_error"] = result.rag_error

    return _json_success(response_data)


@login_required
@csrf_protect
@require_http_methods(["POST"])
def conversation_archive(
    request: HttpRequest,
    org_slug: str,
    workspace_slug: str,
    kb_slug: str,
    conversation_id: int,
) -> JsonResponse:
    """Archive a conversation."""
    workspace = _resolve_workspace(request, org_slug, workspace_slug)
    knowledge_base = _resolve_knowledge_base(workspace, kb_slug)

    # Verify the conversation belongs to this knowledge base (KB isolation).
    conversation = _resolve_conversation(
        request, conversation_id, knowledge_base=knowledge_base
    )

    if not can_write_workspace_content(request.user, workspace):
        return _json_error(
            "You do not have permission to archive conversations in this workspace.", 403
        )

    try:
        services.archive_conversation(
            conversation=conversation,
            actor=request.user,
            knowledge_base=knowledge_base,
        )
    except PermissionDenied as exc:
        return _json_error(str(exc), 403)
    except ValidationError as exc:
        return _json_error(str(exc))

    return _json_success({"archived": True})


@login_required
@csrf_protect
@require_http_methods(["POST"])
def conversation_delete(
    request: HttpRequest,
    org_slug: str,
    workspace_slug: str,
    kb_slug: str,
    conversation_id: int,
) -> JsonResponse:
    """Delete a conversation and all its messages."""
    workspace = _resolve_workspace(request, org_slug, workspace_slug)
    knowledge_base = _resolve_knowledge_base(workspace, kb_slug)

    conversation = _resolve_conversation(
        request, conversation_id, knowledge_base=knowledge_base
    )

    if not can_write_workspace_content(request.user, workspace):
        return _json_error(
            "You do not have permission to delete conversations in this workspace.", 403
        )

    try:
        services.delete_conversation(
            conversation=conversation,
            actor=request.user,
            knowledge_base=knowledge_base,
        )
    except PermissionDenied as exc:
        return _json_error(str(exc), 403)

    return _json_success({"deleted": True, "conversation_id": conversation.id})


# ---------------------------------------------------------------------------
# Chat Interface
# ---------------------------------------------------------------------------


@login_required
def chat_interface(
    request: HttpRequest,
    org_slug: str,
    workspace_slug: str,
    kb_slug: str,
) -> HttpResponse:
    """Render the chat interface for a knowledge base.

    The HTML template handles the conversation list and chat area via
    JavaScript calls to the JSON API endpoints.
    """
    workspace = _resolve_workspace(request, org_slug, workspace_slug)
    knowledge_base = _resolve_knowledge_base(workspace, kb_slug)

    if not can_access_workspace_content(request.user, workspace):
        return _json_error(
            "You do not have access to this workspace.", 403
        )

    conversations = services.list_conversations(
        actor=request.user,
        workspace=workspace,
        knowledge_base=knowledge_base,
    )

    return render(
        request,
        "conversations/chat.html",
        {
            "workspace": workspace,
            "knowledge_base": knowledge_base,
            "conversations": conversations,
            "can_write": can_write_workspace_content(
                request.user, workspace
            ),
        },
    )
