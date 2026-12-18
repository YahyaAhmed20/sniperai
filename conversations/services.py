"""
Service layer for conversations.

All business logic lives here. Views are thin and delegate to these
functions. Every function enforces tenant isolation and authorization at
the service level — never trusting raw IDs from the client.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError, PermissionDenied
from django.db import models, transaction
from django.db.models import Count, Max, Prefetch
from django.utils import timezone

from knowledge.rag.exceptions import RAGInputError
from knowledge.rag.providers import LLMProvider, LLMResponse
from knowledge.embeddings.providers import EmbeddingProvider
from knowledge.rag.service import rag_answer, RAGResult
from knowledge.models import KnowledgeBase
from organizations.services import (
    can_access_workspace_content,
    can_write_workspace_content,
    workspace_content_queryset,
)
from .models import Conversation, Message

User = get_user_model()

MAX_MESSAGE_LENGTH = 4000
DEFAULT_TITLE_MAX = 200


@dataclass(frozen=True)
class ConversationSummary:
    """Lightweight representation of a conversation for list views."""

    id: int
    title: str
    is_archived: bool
    created_at: str
    updated_at: str
    message_count: int
    last_message_preview: str


@dataclass(frozen=True)
class MessageData:
    """Serialized message representation."""

    id: int
    role: str
    content: str
    created_at: str


@dataclass(frozen=True)
class ConversationDetail:
    """Full conversation detail including messages."""

    id: int
    title: str
    knowledge_base_id: int
    knowledge_base_name: str
    is_archived: bool
    created_at: str
    updated_at: str
    messages: List[MessageData]


@dataclass(frozen=True)
class SendMessageResult:
    """Result of sending a user message and getting an assistant response."""

    user_message: MessageData
    assistant_message: MessageData | None
    answer: str
    sources: list
    has_context: bool
    retrieval_metadata: dict
    rag_error: str | None


def _validate_actor(actor) -> None:
    """Validate that the actor is an active, authenticated user."""
    if actor is None or not actor.is_authenticated:
        raise PermissionDenied("Authentication required.")
    if not actor.is_active:
        raise PermissionDenied("User account is not active.")


def _get_authorized_workspace(*, actor, workspace) -> None:
    """Verify the actor can access content in the given workspace.

    Raises PermissionDenied if access is denied — does not leak whether
    the workspace exists or belongs to another tenant.
    """
    if not workspace.is_active:
        raise PermissionDenied("Workspace is not active.")
    if not workspace.organization.is_active:
        raise PermissionDenied("Organization is not active.")
    if not can_access_workspace_content(actor, workspace):
        raise PermissionDenied("You do not have access to this workspace.")


def _get_authorized_knowledge_base(*, actor, workspace, knowledge_base) -> None:
    """Verify the knowledge base is active and belongs to the workspace."""
    if not knowledge_base.is_active:
        raise PermissionDenied("Knowledge base is not active.")
    if knowledge_base.workspace_id != workspace.id:
        raise PermissionDenied(
            "Knowledge base does not belong to this workspace."
        )


def _get_authorized_conversation(
    *, actor, conversation_id, knowledge_base=None
) -> Conversation:
    """Return a conversation the actor is authorized to access.

    Uses a tenant-scoped queryset — never trusts raw IDs.
    Optionally verifies the conversation belongs to the given knowledge base.
    Raises PermissionDenied (not DoesNotExist) to avoid leaking existence.
    """
    _validate_actor(actor)
    accessible_workspaces = workspace_content_queryset(actor)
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


def create_conversation(
    *,
    actor,
    workspace,
    knowledge_base,
    title: str | None = None,
) -> Conversation:
    """Create a new conversation in an authorized workspace.

    Parameters:
        actor: The user creating the conversation.
        workspace: The workspace the conversation belongs to.
        knowledge_base: The knowledge base to search during this conversation.
        title: Optional explicit title. If not provided, a default title
            is generated from the first user message later.

    Returns:
        The created Conversation instance.

    Raises:
        PermissionDenied: If the actor lacks access to the workspace/KB.
        ValidationError: If input validation fails.
    """
    _validate_actor(actor)
    _get_authorized_workspace(actor=actor, workspace=workspace)
    _get_authorized_knowledge_base(
        actor=actor, workspace=workspace, knowledge_base=knowledge_base
    )

    if not can_write_workspace_content(actor, workspace):
        raise PermissionDenied(
            "You do not have permission to create conversations in this workspace."
        )

    if title is None or not title.strip():
        title = "New Conversation"
    else:
        title = title.strip()[:DEFAULT_TITLE_MAX]

    conversation = Conversation.objects.create(
        workspace=workspace,
        knowledge_base=knowledge_base,
        created_by=actor,
        title=title,
    )
    return conversation


def list_conversations(
    *,
    actor,
    workspace,
    knowledge_base,
) -> List[ConversationSummary]:
    """List accessible conversations for a workspace and knowledge base.

    Parameters:
        actor: The user requesting the list.
        workspace: The workspace to scope conversations to.
        knowledge_base: The knowledge base to scope conversations to.

    Returns:
        A list of ConversationSummary dataclasses.

    Raises:
        PermissionDenied: If the actor lacks workspace access.
    """
    _validate_actor(actor)
    _get_authorized_workspace(actor=actor, workspace=workspace)
    _get_authorized_knowledge_base(
        actor=actor, workspace=workspace, knowledge_base=knowledge_base
    )

    # Annotate message count and latest message content in a single query
    # to avoid N+1 serialization.
    conversations = (
        Conversation.objects.filter(
            workspace=workspace,
            knowledge_base=knowledge_base,
        )
        .annotate(message_count=Count("messages"))
        .prefetch_related(
            Prefetch(
                "messages",
                queryset=Message.objects.order_by("created_at", "id"),
                to_attr="_prefetched_messages",
            )
        )
        .order_by("-updated_at")
    )

    summaries: List[ConversationSummary] = []
    for conv in conversations:
        messages = getattr(conv, "_prefetched_messages", [])
        last_msg = messages[-1] if messages else None
        summaries.append(
            ConversationSummary(
                id=conv.id,
                title=conv.title,
                is_archived=conv.is_archived,
                created_at=conv.created_at.isoformat(),
                updated_at=conv.updated_at.isoformat(),
                message_count=conv.message_count,
                last_message_preview=(
                    last_msg.content[:100] if last_msg else ""
                ),
            )
        )
    return summaries


def get_conversation_detail(
    *,
    actor,
    conversation_id: int,
    knowledge_base=None,
) -> ConversationDetail:
    """Retrieve a conversation with all its messages.

    Parameters:
        actor: The user requesting the detail.
        conversation_id: The conversation ID.
        knowledge_base: Optional KnowledgeBase to scope the conversation to.

    Returns:
        A ConversationDetail dataclass.

    Raises:
        PermissionDenied: If the actor lacks access to the conversation
            or the conversation does not belong to the given knowledge base.
    """
    conversation = _get_authorized_conversation(
        actor=actor,
        conversation_id=conversation_id,
        knowledge_base=knowledge_base,
    )

    messages = [
        MessageData(
            id=m.id,
            role=m.role,
            content=m.content,
            created_at=m.created_at.isoformat(),
        )
        for m in conversation.messages.order_by("created_at", "id")
    ]

    return ConversationDetail(
        id=conversation.id,
        title=conversation.title,
        knowledge_base_id=conversation.knowledge_base_id,
        knowledge_base_name=conversation.knowledge_base.name,
        is_archived=conversation.is_archived,
        created_at=conversation.created_at.isoformat(),
        updated_at=conversation.updated_at.isoformat(),
        messages=messages,
    )


def send_message(
    *,
    conversation,
    actor,
    content: str,
    embedding_provider: EmbeddingProvider,
    llm_provider: LLMProvider,
    retrieval_limit: int = 10,
    context_token_budget: int = 4000,
    threshold: float | None = None,
) -> SendMessageResult:
    """Send a user message and obtain an assistant response via RAG.

    Flow:
      1. Validate actor access to the conversation.
      2. Validate message content.
      3. Persist the user message (committed immediately).
      4. Call rag_answer() OUTSIDE any DB transaction — no row locks held
         during the potentially slow LLM request.
      5. Persist the assistant response only if RAG succeeded.
      6. Update conversation timestamps and title if needed.
      7. Return a structured result.

    On RAG failure:
      - The user message is KEPT (not rolled back).
      - No assistant message is persisted (no fabricated response).
      - A safe error message is returned in rag_error.

    Parameters:
        conversation: The Conversation to send to.
        actor: The user sending the message.
        content: The user's message text.
        embedding_provider: Provider for embedding the query.
        llm_provider: Provider for generating the answer.
        retrieval_limit: Max chunks to retrieve.
        context_token_budget: Max tokens for context.
        threshold: Optional minimum similarity (0..1).

    Returns:
        A SendMessageResult dataclass.

    Raises:
        PermissionDenied: If the actor lacks access to the conversation.
        ValidationError: If message content is invalid.
    """
    # Re-fetch inside the function to ensure we have the latest state and
    # enforce KB scoping via the caller-passing knowledge_base below.
    conversation = _get_authorized_conversation(
        actor=actor, conversation_id=conversation.id
    )

    if conversation.is_archived:
        raise ValidationError("Cannot send messages to an archived conversation.")

    # --- Validate message content ---
    if not isinstance(content, str) or not content.strip():
        raise ValidationError("Message content is required.")
    content = content.strip()
    if len(content) > MAX_MESSAGE_LENGTH:
        raise ValidationError(
            f"Message exceeds maximum length of {MAX_MESSAGE_LENGTH} characters."
        )

    # --- Persist user message (committed immediately) ---
    user_message = Message.objects.create(
        conversation=conversation,
        role=Message.Role.USER,
        content=content,
    )

    # --- Call RAG pipeline OUTSIDE any DB transaction ---
    # We do NOT hold a DB transaction during the LLM request to avoid
    # locking database rows for an indeterminate period.
    rag_error = None
    assistant_message = None
    answer = ""
    sources = []
    has_context = False
    retrieval_metadata = {}

    try:
        rag_result = rag_answer(
            query_text=content,
            knowledge_base=conversation.knowledge_base,
            actor=actor,
            embedding_provider=embedding_provider,
            llm_provider=llm_provider,
            retrieval_limit=retrieval_limit,
            context_token_budget=context_token_budget,
            threshold=threshold,
        )
        answer = rag_result.answer
        sources = rag_result.sources
        has_context = rag_result.has_context
        retrieval_metadata = rag_result.retrieval_metadata

        # --- Persist assistant response only on success ---
        assistant_message = Message.objects.create(
            conversation=conversation,
            role=Message.Role.ASSISTANT,
            content=answer,
        )

    except RAGInputError as exc:
        rag_error = str(exc)
    except PermissionDenied:
        raise
    except Exception as exc:
        # Catch-all for any provider-level failure (LLMProviderError,
        # EmbeddingAPIError, etc.) — never leak internal details.
        rag_error = "Failed to generate a response. Please try again."

    # --- Update conversation timestamps/title ---
    try:
        with transaction.atomic():
            conv = Conversation.objects.select_for_update().get(pk=conversation.id)
            conv.updated_at = timezone.now()
            # Auto-generate title from first user message if still default
            if conv.title == "New Conversation":
                conv.title = content[:DEFAULT_TITLE_MAX]
            conv.save(update_fields=["updated_at", "title"])
    except Conversation.DoesNotExist:
        pass

    return SendMessageResult(
        user_message=MessageData(
            id=user_message.id,
            role=user_message.role,
            content=user_message.content,
            created_at=user_message.created_at.isoformat(),
        ),
        assistant_message=(
            MessageData(
                id=assistant_message.id,
                role=assistant_message.role,
                content=assistant_message.content,
                created_at=assistant_message.created_at.isoformat(),
            )
            if assistant_message
            else None
        ),
        answer=answer,
        sources=sources,
        has_context=has_context,
        retrieval_metadata=retrieval_metadata,
        rag_error=rag_error,
    )


def archive_conversation(
    *,
    conversation,
    actor,
    knowledge_base=None,
) -> Conversation:
    """Archive a conversation (soft delete).

    Parameters:
        conversation: The Conversation to archive.
        actor: The user performing the archive.
        knowledge_base: Optional KnowledgeBase to scope the conversation to.

    Returns:
        The updated Conversation instance.

    Raises:
        PermissionDenied: If the actor lacks access or KB mismatch.
        ValidationError: If already archived.
    """
    conversation = _get_authorized_conversation(
        actor=actor,
        conversation_id=conversation.id,
        knowledge_base=knowledge_base,
    )

    if conversation.is_archived:
        raise ValidationError("Conversation is already archived.")

    conversation.is_archived = True
    conversation.save(update_fields=["is_archived", "updated_at"])
    return conversation


def delete_conversation(
    *,
    conversation,
    actor,
    knowledge_base=None,
) -> bool:
    """Delete a conversation and all its messages.

    Parameters:
        conversation: The Conversation to delete.
        actor: The user requesting the deletion.
        knowledge_base: Optional KnowledgeBase to scope the conversation to.

    Returns:
        True if the conversation was deleted.

    Raises:
        PermissionDenied: If the actor lacks access or write permission.
    """
    conversation = _get_authorized_conversation(
        actor=actor,
        conversation_id=conversation.id,
        knowledge_base=knowledge_base,
    )

    if not can_write_workspace_content(actor, conversation.workspace):
        raise PermissionDenied(
            "You do not have permission to delete conversations in this workspace."
        )

    conversation.delete()  # CASCADE deletes related Message rows
    return True
