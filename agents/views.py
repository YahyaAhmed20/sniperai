"""
Agent API views.

Thin views that delegate to the agent service layer. All authorization is
enforced at the service level.
"""

from __future__ import annotations

import json
import logging

from django.contrib.auth.decorators import login_required
from django.core.exceptions import ValidationError, PermissionDenied
from django.http import HttpRequest, JsonResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.csrf import csrf_protect
from django.views.decorators.http import require_http_methods

from organizations.services import (
    can_access_workspace_content,
    can_write_workspace_content,
    workspace_content_queryset,
)
from knowledge.embeddings.llm import OpenAILLMProvider
from knowledge.embeddings.openai import OpenAIEmbeddingProvider
from knowledge.embeddings.service import EmbeddingService
from knowledge.models import KnowledgeBase

from . import services
from .models import AgentApproval, AgentExecution
from conversations.models import Conversation, Message

logger = logging.getLogger(__name__)


def _resolve_workspace(request: HttpRequest, org_slug: str, workspace_slug: str):
    workspace = workspace_content_queryset(request.user).filter(
        slug=workspace_slug
    ).first()
    if workspace is None:
        raise PermissionDenied("You do not have access to this workspace.")
    if workspace.organization.slug != org_slug:
        raise PermissionDenied("Organization slug does not match workspace.")
    if not workspace.organization.is_active:
        raise PermissionDenied("Organization is not active.")
    if not workspace.is_active:
        raise PermissionDenied("Workspace is not active.")
    return workspace


def _resolve_knowledge_base(workspace, kb_slug: str) -> KnowledgeBase:
    kb = get_object_or_404(
        KnowledgeBase.objects.filter(workspace=workspace, is_active=True),
        slug=kb_slug,
    )
    return kb


def _resolve_conversation(
    request: HttpRequest, conversation_id: int
) -> Conversation:
    accessible_workspaces = workspace_content_queryset(request.user)
    try:
        return Conversation.objects.select_related(
            "knowledge_base", "knowledge_base__workspace"
        ).get(
            id=conversation_id,
            workspace__in=accessible_workspaces,
        )
    except Conversation.DoesNotExist:
        raise PermissionDenied("You do not have access to this conversation.")


def _parse_json_body(request: HttpRequest) -> dict:
    try:
        return json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        raise ValidationError("Invalid JSON body.")
    except AttributeError:
        raise ValidationError("Invalid request body.")


def _json_error(message: str, status: int = 400) -> JsonResponse:
    return JsonResponse({"error": message}, status=status)


def _json_success(data: dict, status: int = 200) -> JsonResponse:
    return JsonResponse({"ok": True, **data}, status=status)


# ---------------------------------------------------------------------------
# Agent run endpoint
# ---------------------------------------------------------------------------


@login_required
@csrf_protect
@require_http_methods(["POST"])
def agent_run(
    request: HttpRequest,
    org_slug: str,
    workspace_slug: str,
    kb_slug: str,
    conversation_id: int,
) -> JsonResponse:
    """Run an agent on a conversation.

    Requires write access to the workspace.
    """
    workspace = _resolve_workspace(request, org_slug, workspace_slug)
    knowledge_base = _resolve_knowledge_base(workspace, kb_slug)
    conversation = _resolve_conversation(request, conversation_id)

    # KB scope enforcement
    if conversation.knowledge_base_id != knowledge_base.id:
        return _json_error(
            "Conversation does not belong to this knowledge base.", 403
        )

    if not can_write_workspace_content(request.user, workspace):
        return _json_error(
            "You do not have write permission for this workspace.", 403
        )

    try:
        body = _parse_json_body(request)
    except ValidationError as exc:
        return _json_error(str(exc))

    query_text = body.get("query", "")
    if not isinstance(query_text, str) or not query_text.strip():
        return _json_error("Query text is required.")

    try:
        embedding_provider = EmbeddingService(provider=OpenAIEmbeddingProvider())
        llm_provider = OpenAILLMProvider()
    except Exception as exc:
        logger.exception("Failed to initialize providers")
        return _json_error("AI service is not configured.")

    # Persist the user message immediately (kept even if the agent fails,
    # consistent with the normal RAG send_message path).
    user_message = Message.objects.create(
        conversation=conversation,
        role=Message.Role.USER,
        content=query_text,
    )

    try:
        result = services.run_agent(
            conversation=conversation,
            actor=request.user,
            query_text=query_text,
            embedding_provider=embedding_provider,
            llm_provider=llm_provider,
        )
    except PermissionDenied as exc:
        return _json_error(str(exc), 403)
    except ValidationError as exc:
        return _json_error(str(exc))
    except Exception as exc:
        logger.exception("Agent run failed")
        return _json_error("Agent execution failed.")

    # Persist the assistant message only on a successful completed run —
    # never fabricate an assistant message on failure.
    assistant_message = None
    if result.status == "completed" and result.final_answer:
        assistant_message = Message.objects.create(
            conversation=conversation,
            role=Message.Role.ASSISTANT,
            content=result.final_answer,
        )

    return _json_success(
        {
            "execution": {
                "id": result.execution_id,
                "status": result.status,
                "final_answer": result.final_answer,
                "error_category": result.error_category,
                "error_message": result.error_message,
                "iterations_used": result.iterations_used,
                "tool_calls_used": result.tool_calls_used,
            },
            "tool_calls": result.tool_calls,
            "user_message": {
                "id": user_message.id,
                "role": user_message.role,
                "content": user_message.content,
                "created_at": user_message.created_at.isoformat(),
            },
            "assistant_message": (
                {
                    "id": assistant_message.id,
                    "role": assistant_message.role,
                    "content": assistant_message.content,
                    "created_at": assistant_message.created_at.isoformat(),
                }
                if assistant_message
                else None
            ),
        }
    )


# ---------------------------------------------------------------------------
# Approval decide endpoint
# ---------------------------------------------------------------------------


@login_required
@csrf_protect
@require_http_methods(["POST"])
def approval_decide(
    request: HttpRequest,
    org_slug: str,
    workspace_slug: str,
    conversation_id: int,
    approval_id: int,
) -> JsonResponse:
    """Decide (approve/reject) a pending agent approval."""
    workspace = _resolve_workspace(request, org_slug, workspace_slug)
    _resolve_conversation(request, conversation_id)

    try:
        approval = AgentApproval.objects.select_related(
            "execution", "workspace", "conversation"
        ).get(
            id=approval_id,
            workspace=workspace,
        )
    except AgentApproval.DoesNotExist:
        raise PermissionDenied("Approval not found.")

    try:
        body = _parse_json_body(request)
    except ValidationError as exc:
        return _json_error(str(exc))

    decision = body.get("decision", "")
    if not isinstance(decision, str) or decision.lower() not in (
        "approved",
        "rejected",
    ):
        return _json_error('Decision must be "approved" or "rejected".')

    try:
        services.decide_approval(
            approval=approval,
            approving_user=request.user,
            decision=decision,
        )
    except PermissionDenied as exc:
        return _json_error(str(exc), 403)
    except services.ApprovalAlreadyDecidedError as exc:
        return _json_error(str(exc), 400)
    except services.ApprovalExpiredError as exc:
        return _json_error(str(exc), 400)
    except services.ApprovalUnauthorizedError as exc:
        return _json_error(str(exc), 403)
    except Exception as exc:
        logger.exception("Approval decision failed")
        return _json_error("Approval decision failed.")

    return _json_success(
        {
            "approval": {
                "id": approval.pk,
                "status": approval.status,
                "decided_at": (
                    approval.decided_at.isoformat()
                    if approval.decided_at
                    else None
                ),
            }
        }
    )


# ---------------------------------------------------------------------------
# Tool list endpoint
# ---------------------------------------------------------------------------


@login_required
@require_http_methods(["GET"])
def agent_tools(
    request: HttpRequest,
    org_slug: str,
    workspace_slug: str,
    kb_slug: str,
) -> JsonResponse:
    """List available agent tools (read-only, no side effects)."""
    workspace = _resolve_workspace(request, org_slug, workspace_slug)
    _resolve_knowledge_base(workspace, kb_slug)

    from . import tools as agent_tools

    tool_list = []
    for schema in agent_tools.list_tools():
        tool_list.append(
            {
                "name": schema.name,
                "description": schema.description,
                "arg_schema": schema.arg_schema,
                "required": schema.required,
                "max_output_size": schema.max_output_size,
            }
        )

    return _json_success({"tools": tool_list})
