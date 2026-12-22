"""
Agent orchestration service.

Implements a bounded agent execution loop on top of the existing RAG
pipeline, conversation infrastructure, and tenant isolation.

Key design decisions:
- Retrieval is always scoped to the conversation's Knowledge Base.
- Tool execution is allowlisted; unknown tools and invalid arguments
  are rejected.
- No database transaction is held open during LLM/tool calls.
- Tool output is bounded; iteration and call limits are enforced.
- No side-effecting tools are implemented in this phase.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from django.core.exceptions import PermissionDenied, ValidationError
from django.db import transaction
from django.utils import timezone

from knowledge.embeddings.exceptions import EmbeddingAPIError
from knowledge.embeddings.providers import EmbeddingProvider
from knowledge.rag.providers import LLMProvider, LLMResponse
from knowledge.models import KnowledgeBase
from knowledge.services import SemanticSearchError, semantic_search

from . import tools
from .exceptions import (
    AgentError,
    AgentExecutionError,
    AgentInputError,
    AgentLimitError,
    ApprovalAlreadyDecidedError,
    ApprovalError,
    ApprovalExpiredError,
    ApprovalNotFoundError,
    ApprovalUnauthorizedError,
    ToolExecutionError,
    ToolInputError,
    ToolNotFoundError,
    ToolOutputLimitError,
)
from .models import AgentApproval, AgentExecution, ToolCallRecord
from conversations.models import Conversation, Message
from organizations.services import (
    can_access_workspace_content,
    can_write_workspace_content,
    workspace_content_queryset,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_ITERATIONS = 5
DEFAULT_MAX_TOOL_CALLS = 10
DEFAULT_MAX_OUTPUT_SIZE = 4000
DEFAULT_MAX_DURATION_SECONDS = 60
DEFAULT_MAX_RETRIEVED_CONTEXT_CHARS = 2000


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentRunResult:
    """Structured result of an agent run.

    Attributes:
        execution_id: The AgentExecution primary key.
        status: Final run status.
        final_answer: The agent's final answer text.
        tool_calls: List of tool call summaries.
        error_category: Safe error category (when status is FAILED).
        error_message: User-safe error message (when status is FAILED).
        iterations_used: Number of iterations performed.
        tool_calls_used: Number of tool calls made.
    """

    execution_id: int
    status: str
    final_answer: str
    tool_calls: List[Dict[str, Any]]
    error_category: str
    error_message: str
    iterations_used: int
    tool_calls_used: int


# ---------------------------------------------------------------------------
# Permission helpers
# ---------------------------------------------------------------------------


def _validate_actor(actor) -> None:
    if actor is None or not actor.is_authenticated:
        raise PermissionDenied("Authentication required.")
    if not actor.is_active:
        raise PermissionDenied("User account is not active.")


def _get_authorized_conversation(
    *, actor, conversation_id
) -> Conversation:
    """Return a conversation the actor can access for agent execution."""
    _validate_actor(actor)
    accessible_workspaces = workspace_content_queryset(actor)
    try:
        return Conversation.objects.select_related(
            "knowledge_base", "knowledge_base__workspace"
        ).get(
            id=conversation_id,
            workspace__in=accessible_workspaces,
        )
    except Conversation.DoesNotExist:
        raise PermissionDenied("You do not have access to this conversation.")


def _verify_write_access(actor, conversation: Conversation) -> None:
    """Verify the actor can write (send messages / run agents) in this workspace."""
    workspace = conversation.workspace
    if not workspace.is_active:
        raise PermissionDenied("Workspace is not active.")
    if not workspace.organization.is_active:
        raise PermissionDenied("Organization is not active.")
    if not can_write_workspace_content(actor, workspace):
        raise PermissionDenied(
            "You do not have write permission for this workspace."
        )


def _verify_kb_scope(
    conversation: Conversation, knowledge_base: KnowledgeBase
) -> None:
    """Verify the conversation belongs to the given knowledge base."""
    if conversation.knowledge_base_id != knowledge_base.id:
        raise PermissionDenied(
            "Conversation does not belong to this knowledge base."
        )


# ---------------------------------------------------------------------------
# Agent execution service
# ---------------------------------------------------------------------------


def run_agent(
    *,
    conversation,
    actor,
    query_text: str,
    embedding_provider: EmbeddingProvider,
    llm_provider: LLMProvider,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    max_duration_seconds: int = DEFAULT_MAX_DURATION_SECONDS,
) -> AgentRunResult:
    """Execute a bounded agent run.

    Flow:
      1. Validate actor, conversation, and write access.
      2. Validate query text and limits.
      3. Create AgentExecution record (PENDING).
      4. Loop: ask LLM -> validate tool call -> execute tool ->
         return result to LLM -> repeat until final answer or limit.
      5. Persist final answer and mark execution COMPLETED or FAILED.

    Raises:
        PermissionDenied: If access is denied.
        AgentInputError: If input validation fails.
    """
    conversation = _get_authorized_conversation(
        actor=actor, conversation_id=conversation.id
    )
    _verify_write_access(actor, conversation)

    knowledge_base = conversation.knowledge_base

    # --- Validate inputs ---
    if not isinstance(query_text, str) or not query_text.strip():
        raise ValidationError("Query text is required.")
    query_text = query_text.strip()

    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValidationError("max_iterations must be a positive integer.")
    if isinstance(max_tool_calls, bool) or not isinstance(max_tool_calls, int) or max_tool_calls < 1:
        raise ValidationError("max_tool_calls must be a positive integer.")
    if isinstance(max_duration_seconds, bool) or not isinstance(max_duration_seconds, int) or max_duration_seconds < 1:
        raise ValidationError("max_duration_seconds must be a positive integer.")

    # --- Create execution record ---
    execution = AgentExecution.objects.create(
        conversation=conversation,
        requesting_user=actor,
        workspace=conversation.workspace,
        knowledge_base=knowledge_base,
        query_text=query_text,
        status=AgentExecution.Status.RUNNING,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
    )

    start_time = time.time()
    iterations_used = 0
    tool_calls_used = 0
    tool_call_summaries: List[Dict[str, Any]] = []
    executed_signatures: set = set()
    final_answer = ""
    error_category = ""
    error_message = ""

    # --- Automatic knowledge base retrieval (before LLM loop) ---
    # Retrieval is performed by application orchestration, not dependent on
    # the LLM deciding to issue a tool call. The conversation's Knowledge
    # Base is used exclusively — never a model-supplied KB ID.
    retrieval_error = ""
    search_results: List = []
    try:
        search_results = semantic_search(
            query_text=query_text,
            knowledge_base=knowledge_base,
            actor=actor,
            provider=embedding_provider,
            limit=5,
        )
    except SemanticSearchError:
        logger.error(
            "Automatic knowledge base retrieval failed | failure_category=retrieval_failed | exception_class=SemanticSearchError",
        )
        retrieval_error = "retrieval_failed"
        search_results = []
    except PermissionDenied:
        logger.error(
            "Automatic knowledge base retrieval failed | failure_category=permission_denied | exception_class=PermissionDenied",
        )
        retrieval_error = "permission_denied"
        search_results = []
    except EmbeddingAPIError as exc:
        provider_name = (
            getattr(exc, "provider", None)
            or getattr(embedding_provider, "provider_id", None)
            or "unknown"
        )
        logger.error(
            "Automatic knowledge base retrieval failed | failure_category=retrieval_failed | exception_class=EmbeddingAPIError | provider=%s | status_code=%s | error_category=%s",
            provider_name,
            exc.status_code,
            exc.error_category,
        )
        retrieval_error = "retrieval_failed"
        search_results = []
    except Exception as exc:  # defensive — log class only, never message
        logger.error(
            "Automatic knowledge base retrieval failed | failure_category=retrieval_failed | exception_class=%s",
            type(exc).__name__,
        )
        retrieval_error = "retrieval_failed"
        search_results = []

    # Build bounded context string from retrieved chunks for the LLM.
    # Truncate at DEFAULT_MAX_RETRIEVED_CONTEXT_CHARS with an indicator so
    # the LLM knows context was cut, without silently losing data.
    context_parts = []
    context_chars = 0
    truncated = False
    for result in search_results:
        chunk_text = (
            f"Document: {result.document.original_filename}\n"
            f"Chunk {result.chunk.chunk_index}: {result.chunk.content}\n"
        )
        if context_chars + len(chunk_text) > DEFAULT_MAX_RETRIEVED_CONTEXT_CHARS:
            truncated = True
            break
        context_parts.append(chunk_text)
        context_chars += len(chunk_text)
    if truncated:
        context_parts.append(
            "... [context truncated to "
            f"{DEFAULT_MAX_RETRIEVED_CONTEXT_CHARS} characters]"
        )
    retrieved_context = "\n".join(context_parts) if context_parts else ""

    # Record automatic retrieval as a ToolCallRecord for audit purposes.
    # This is not counted against tool_calls_used (not LLM-initiated).
    # Wrapped in try/except so an unexpected database error cannot leave
    # the execution stuck in RUNNING state.
    retrieval_record_created = False
    try:
        ToolCallRecord.objects.create(
            execution=execution,
            tool_name="automatic_retrieval",
            arguments={"query": query_text, "limit": 5},
            status=(
                ToolCallRecord.Status.COMPLETED
                if retrieval_error == ""
                else ToolCallRecord.Status.FAILED
            ),
            result=(
                {
                    "chunks": [
                        {
                            "chunk_id": r.chunk.pk,
                            "document_id": r.document.pk,
                            "document_filename": r.document.original_filename,
                            "chunk_index": r.chunk.chunk_index,
                            "similarity": _finite_float(r.similarity),
                        }
                        for r in search_results
                    ],
                    "count": len(search_results),
                }
                if retrieval_error == ""
                else None
            ),
            error_category=retrieval_error,
        )
        retrieval_record_created = True
    except Exception:  # defensive — never leave execution stuck in RUNNING
        execution.status = AgentExecution.Status.FAILED
        error_category = "retrieval_record_failed"
        error_message = "Failed to record automatic retrieval."
        execution.completed_at = timezone.now()
        execution.save(
            update_fields=[
                "status",
                "iterations_used",
                "tool_calls_used",
                "completed_at",
                "final_answer",
                "error_category",
                "error_message",
            ]
        )
        return AgentRunResult(
            execution_id=execution.pk,
            status=execution.status,
            final_answer="",
            tool_calls=tool_call_summaries,
            error_category=error_category,
            error_message=error_message,
            iterations_used=iterations_used,
            tool_calls_used=tool_calls_used,
        )
    if retrieval_error:
        tool_call_summaries.append(
            {
                "tool_name": "automatic_retrieval",
                "status": "failed",
                "error": retrieval_error,
            }
        )
    else:
        tool_call_summaries.append(
            {
                "tool_name": "automatic_retrieval",
                "status": "completed",
                "result_summary": f"{len(search_results)} chunks retrieved.",
            }
        )

    try:
        # --- Agent loop ---
        while iterations_used < max_iterations:
            # Check duration limit
            elapsed = time.time() - start_time
            if elapsed >= max_duration_seconds:
                raise AgentLimitError(
                    "Maximum execution duration reached."
                )

            iterations_used += 1

            # Ask the LLM for the next step
            llm_response = _ask_llm(
                llm_provider=llm_provider,
                query_text=query_text,
                tool_call_summaries=tool_call_summaries,
                iteration=iterations_used,
                execution_id=execution.pk,
                retrieved_context=retrieved_context,
                retrieval_error=retrieval_error,
            )

            # Check if the LLM produced a final answer (no tool call)
            if _is_final_answer(llm_response.content):
                final_answer = llm_response.content.strip()
                break

            # Parse and validate tool call
            try:
                tool_name, tool_args = _parse_tool_call(
                    llm_response.content
                )
            except AgentInputError as exc:
                # LLM returned malformed tool call — treat as final answer
                # with an explanation, not a crash.
                final_answer = (
                    "I was unable to complete the requested action. "
                    + str(exc)
                )
                break

            # Validate tool is allowlisted
            try:
                schema = tools.get_tool(tool_name)
            except ToolNotFoundError as exc:
                tool_call_summaries.append(
                    {
                        "tool_name": tool_name,
                        "status": "rejected",
                        "error": "Unknown tool.",
                    }
                )
                continue

            # Reject repeated identical tool calls to prevent infinite loops.
            signature = (tool_name, json.dumps(tool_args, sort_keys=True))
            if signature in executed_signatures:
                tool_call_summaries.append(
                    {
                        "tool_name": tool_name,
                        "status": "rejected",
                        "error": "Repeated tool call not allowed.",
                    }
                )
                continue
            executed_signatures.add(signature)

            # Check tool call limit
            if tool_calls_used >= max_tool_calls:
                raise AgentLimitError(
                    "Maximum tool calls reached."
                )

            # Execute the tool
            tool_calls_used += 1
            tool_result = _execute_tool(
                schema=schema,
                arguments=tool_args,
                knowledge_base=knowledge_base,
                actor=actor,
                embedding_provider=embedding_provider,
            )

            # Record tool call
            record = ToolCallRecord.objects.create(
                execution=execution,
                tool_name=tool_name,
                arguments=tool_args,
                status=(
                    ToolCallRecord.Status.COMPLETED
                    if tool_result.ok
                    else ToolCallRecord.Status.FAILED
                ),
                result=tool_result.data if tool_result.ok else None,
                error_category=tool_result.error_category,
            )
            tool_call_summaries.append(
                {
                    "tool_name": tool_name,
                    "status": record.status,
                    "result_summary": (
                        str(tool_result.data)[:200]
                        if tool_result.ok
                        else tool_result.error_message
                    ),
                }
            )

            # Feed tool result back to LLM in next iteration
            # (The LLM response in the next loop will incorporate this.)

        # --- Finalize ---
        execution.iterations_used = iterations_used
        execution.tool_calls_used = tool_calls_used

        if final_answer:
            execution.status = AgentExecution.Status.COMPLETED
            execution.final_answer = final_answer
        elif iterations_used >= max_iterations:
            execution.status = AgentExecution.Status.FAILED
            error_category = "limit_reached"
            error_message = (
                "Maximum agent iterations reached without a final answer."
            )
        else:
            execution.status = AgentExecution.Status.FAILED
            error_category = "no_final_answer"
            error_message = "Agent did not produce a final answer."

    except AgentLimitError as exc:
        execution.status = AgentExecution.Status.FAILED
        error_category = "limit_reached"
        error_message = str(exc)
    except AgentExecutionError as exc:
        execution.status = AgentExecution.Status.FAILED
        error_category = "execution_failed"
        error_message = "Agent execution failed."
    except Exception as exc:  # defensive
        execution.status = AgentExecution.Status.FAILED
        error_category = "unexpected_error"
        error_message = "Agent execution failed."

    finally:
        execution.completed_at = timezone.now()
        execution.save(
            update_fields=[
                "status",
                "iterations_used",
                "tool_calls_used",
                "completed_at",
                "final_answer",
                "error_category",
            ]
        )

    return AgentRunResult(
        execution_id=execution.pk,
        status=execution.status,
        final_answer=final_answer,
        tool_calls=tool_call_summaries,
        error_category=error_category,
        error_message=error_message,
        iterations_used=iterations_used,
        tool_calls_used=tool_calls_used,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _ask_llm(
    *,
    llm_provider: LLMProvider,
    query_text: str,
    tool_call_summaries: List[Dict[str, Any]],
    iteration: int,
    execution_id: int | None = None,
    retrieved_context: str = "",
    retrieval_error: str = "",
) -> LLMResponse:
    """Ask the LLM provider for the next response or tool call."""
    system_prompt = _build_agent_system_prompt(
        retrieved_context=retrieved_context,
    )
    user_prompt = _build_agent_user_prompt(
        query_text=query_text,
        tool_call_summaries=tool_call_summaries,
        iteration=iteration,
        retrieval_error=retrieval_error,
    )
    try:
        return llm_provider.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
    except Exception as exc:
        # Log safe diagnostic information before wrapping, so operators can
        # identify provider failures from Railway logs without exposing secrets.
        # Never log str(exc) — it may contain API keys, headers, or URLs.
        status_code = getattr(exc, "status_code", None)
        logger.error(
            "LLM provider generate() failed | provider=%s | exception_class=%s | status_code=%s | execution_id=%s",
            llm_provider.provider_id,
            type(exc).__name__,
            status_code,
            execution_id,
        )
        raise AgentExecutionError(
            "LLM provider failed during agent run."
        ) from exc


def _build_agent_system_prompt(*, retrieved_context: str = "") -> str:
    """Build the agent system prompt.

    Includes retrieved knowledge base context when available, so the LLM can
    answer grounded questions without first issuing a tool call.
    """
    context_section = ""
    if retrieved_context.strip():
        context_section = (
            "\n\nKnowledge base context (retrieved automatically):\n"
            + retrieved_context.strip()
            + "\n\n"
        )

    return f"""You are a helpful AI assistant with access to read-only tools.

Available tools:
- search_knowledge_base: Search the knowledge base for relevant content.
  Arguments: {{"query": "string", "limit": integer 1-10, "threshold": number 0-1}}
- get_source_details: Get details for specific source chunks.
  Arguments: {{"chunk_ids": "comma-separated integers"}}{context_section}

Rules:
1. Only use the provided tools. Do not invent tools or sources.
2. All searches are scoped to the authorized knowledge base.
3. Answer using the knowledge base context when relevant. Do not ask the user
   to upload or provide documents that may already be indexed.
4. Never fabricate document contents or search results.
5. If the context does not contain enough information, say so clearly.
6. When you have enough information, provide a final answer without tool calls.
7. If a tool fails, explain the limitation to the user.
8. Never claim a tool executed when it did not.
9. Answer in the same language as the user's question.

To call a tool, respond with:
TOOL_CALL: {{"tool_name": "search_knowledge_base", "arguments": {{"query": "..."}}}}

To give a final answer, respond with plain text (no TOOL_CALL prefix).
"""


def _build_agent_user_prompt(
    *,
    query_text: str,
    tool_call_summaries: List[Dict[str, Any]],
    iteration: int,
    retrieval_error: str = "",
) -> str:
    parts = [
        f"User question: {query_text}",
        f"Iteration: {iteration}",
    ]
    if retrieval_error:
        parts.append("")
        parts.append(
            "Knowledge base retrieval failed: "
            "the system was unable to search indexed documents. "
            "Answer from your own knowledge without claiming "
            "document-based facts."
        )
    if tool_call_summaries:
        parts.append("")
        parts.append("Previous tool results:")
        for summary in tool_call_summaries:
            parts.append(
                f"- {summary['tool_name']}: {summary['status']}"
                + (
                    f" — {summary['result_summary']}"
                    if summary.get("result_summary")
                    else ""
                )
            )
    parts.append("")
    parts.append(
        "Respond with TOOL_CALL: {...} to use a tool, "
        "or plain text for a final answer."
    )
    return "\n".join(parts)


def _is_final_answer(content: str) -> bool:
    """Check if the LLM response is a final answer (no tool call)."""
    return not content.strip().startswith("TOOL_CALL:")


def _parse_tool_call(content: str) -> tuple[str, Dict[str, Any]]:
    """Parse a TOOL_CALL: {...} line from LLM response.

    Returns (tool_name, arguments).
    Raises AgentInputError if malformed.
    """
    import json

    line = content.strip()
    if not line.startswith("TOOL_CALL:"):
        raise AgentInputError("Not a tool call.")
    payload = line[len("TOOL_CALL:"):].strip()
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise AgentInputError(
            "Malformed tool call arguments."
        ) from exc
    if not isinstance(data, dict):
        raise AgentInputError("Tool call must be a JSON object.")
    if "tool_name" not in data:
        raise AgentInputError("Missing tool_name.")
    if "arguments" not in data:
        raise AgentInputError("Missing arguments.")
    if not isinstance(data["arguments"], dict):
        raise AgentInputError("Arguments must be an object.")
    return data["tool_name"], data["arguments"]


def _execute_tool(
    *,
    schema: tools.ToolSchema,
    arguments: Dict[str, Any],
    knowledge_base: KnowledgeBase,
    actor,
    embedding_provider: EmbeddingProvider,
) -> tools.ToolResult:
    """Execute a registered tool with validation and bounded output."""
    tool_name = schema.name

    if tool_name == "search_knowledge_base":
        return tools.search_knowledge_base(
            arguments=arguments,
            knowledge_base=knowledge_base,
            actor=actor,
            embedding_provider=embedding_provider,
        )
    if tool_name == "get_source_details":
        return tools.get_source_details(
            arguments=arguments,
            knowledge_base=knowledge_base,
            actor=actor,
        )

    return tools.ToolResult(
        tool_name=tool_name,
        ok=False,
        error_category="unknown_tool",
        error_message=f"Tool '{tool_name}' is not implemented.",
    )


# ---------------------------------------------------------------------------
# Approval lifecycle (foundation only — no side effects)
# ---------------------------------------------------------------------------


def create_approval(
    *,
    execution: AgentExecution,
    requesting_user,
    workspace,
    conversation,
    action_type: str,
    action_payload: Dict[str, Any],
    expires_in_seconds: int = 3600,
) -> AgentApproval:
    """Create a pending approval record.

    Does NOT execute any action. Demonstrates the approval lifecycle.
    """
    if not isinstance(action_type, str) or not action_type.strip():
        raise AgentInputError("action_type is required.")
    if not isinstance(action_payload, dict):
        raise AgentInputError("action_payload must be an object.")

    expires_at = timezone.now() + timezone.timedelta(
        seconds=expires_in_seconds
    )

    approval = AgentApproval.objects.create(
        execution=execution,
        requesting_user=requesting_user,
        workspace=workspace,
        conversation=conversation,
        action_type=action_type.strip(),
        action_payload=action_payload,
        status=AgentApproval.Status.PENDING,
        expires_at=expires_at,
    )
    return approval


def decide_approval(
    *,
    approval: AgentApproval,
    approving_user,
    decision: str,  # "approved" or "rejected"
) -> AgentApproval:
    """Decide a pending approval.

    Only the requesting user's workspace members with write access can decide.
    No action is executed — this phase only records the decision.
    """
    _validate_actor(approving_user)

    if approval.status != AgentApproval.Status.PENDING:
        raise ApprovalAlreadyDecidedError(
            f"Approval is already {approval.status}."
        )

    if approval.expires_at and approval.expires_at <= timezone.now():
        approval.status = AgentApproval.Status.EXPIRED
        approval.save(update_fields=["status"])
        raise ApprovalExpiredError("Approval has expired.")

    # Authorization: approving user must have write access to the workspace
    if not can_write_workspace_content(approving_user, approval.workspace):
        raise ApprovalUnauthorizedError(
            "You are not authorized to decide this approval."
        )

    # Replay protection: action_type and action_payload must match the
    # original request (they are immutable on the record).
    decision_lower = decision.lower()
    if decision_lower not in ("approved", "rejected"):
        raise AgentInputError(
            'Decision must be "approved" or "rejected".'
        )

    approval.status = (
        AgentApproval.Status.APPROVED
        if decision_lower == "approved"
        else AgentApproval.Status.REJECTED
    )
    approval.approving_user = approving_user
    approval.decided_at = timezone.now()
    approval.save(
        update_fields=[
            "status",
            "approving_user",
            "decided_at",
        ]
    )
    return approval


def get_approval(
    *, approval_id: int, actor
) -> AgentApproval:
    """Return an approval the actor can see (tenant-scoped)."""
    _validate_actor(actor)
    accessible_workspaces = workspace_content_queryset(actor)
    try:
        return AgentApproval.objects.select_related(
            "execution", "workspace", "conversation"
        ).get(
            id=approval_id,
            workspace__in=accessible_workspaces,
        )
    except AgentApproval.DoesNotExist:
        raise ApprovalNotFoundError("Approval not found.")
