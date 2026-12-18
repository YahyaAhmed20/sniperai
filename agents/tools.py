"""
Tool registry and read-only built-in tools for the agents system.

All tools are allowlisted. Each tool has a strict argument schema,
validation, bounded output, and safe error handling.

Tools never perform side-effecting operations (no filesystem, shell,
SQL, arbitrary URLs, or Python execution).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List

from django.core.exceptions import PermissionDenied, ValidationError
from django.db import models

from knowledge.services import (
    MAX_SEARCH_LIMIT,
    SemanticSearchError,
    semantic_search,
)

from knowledge.models import KnowledgeBase, DocumentChunk

from .exceptions import ToolInputError, ToolNotFoundError


# ---------------------------------------------------------------------------
# Tool result types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolResult:
    """A single tool execution result.

    Attributes:
        tool_name: The name of the tool that was executed.
        ok: Whether the tool completed successfully.
        data: The tool output data (when ok is True).
        error_category: A safe category string (when ok is False).
        error_message: A user-safe error message (when ok is False).
    """

    tool_name: str
    ok: bool
    data: Any = None
    error_category: str = ""
    error_message: str = ""


# ---------------------------------------------------------------------------
# Tool schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolSchema:
    """Strict schema for a tool.

    Attributes:
        name: Unique tool identifier.
        description: Human-readable description.
        arg_schema: JSON Schema-like dict describing allowed arguments.
        required: List of required argument names.
        max_output_size: Maximum bytes of output to return.
    """

    name: str
    description: str
    arg_schema: Dict[str, Any]
    required: List[str]
    max_output_size: int = 4000


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

_TOOL_REGISTRY: Dict[str, ToolSchema] = {}


def register_tool(schema: ToolSchema) -> None:
    """Register a tool in the allowlist."""
    _TOOL_REGISTRY[schema.name] = schema


def get_tool(name: str) -> ToolSchema:
    """Return the tool schema for a name, or raise ToolNotFoundError."""
    if name not in _TOOL_REGISTRY:
        raise ToolNotFoundError(f"Tool '{name}' is not registered.")
    return _TOOL_REGISTRY[name]


def list_tools() -> List[ToolSchema]:
    """Return all registered tools."""
    return list(_TOOL_REGISTRY.values())


# ---------------------------------------------------------------------------
# Built-in read-only tools
# ---------------------------------------------------------------------------


def _validate_arguments(
    schema: ToolSchema, arguments: Dict[str, Any]
) -> Dict[str, Any]:
    """Validate tool arguments against the schema.

    Returns the validated arguments dict.
    Raises ToolInputError on any validation failure.
    """
    # Check required arguments
    for field in schema.required:
        if field not in arguments:
            raise ToolInputError(f"Required argument '{field}' is missing.")
        if arguments[field] is None:
            raise ToolInputError(f"Required argument '{field}' cannot be null.")

    # Reject unknown arguments
    allowed = set(schema.arg_schema.keys())
    for key in arguments:
        if key not in allowed:
            raise ToolInputError(f"Unknown argument '{key}'.")

    # Type checks for known fields
    for key, spec in schema.arg_schema.items():
        if key not in arguments:
            continue
        value = arguments[key]
        expected_type = spec.get("type")
        if expected_type == "string" and not isinstance(value, str):
            raise ToolInputError(f"Argument '{key}' must be a string.")
        if expected_type == "integer" and not isinstance(value, int):
            raise ToolInputError(f"Argument '{key}' must be an integer.")
        if expected_type == "number" and not isinstance(value, (int, float)):
            raise ToolInputError(f"Argument '{key}' must be a number.")
        if expected_type == "boolean" and not isinstance(value, bool):
            raise ToolInputError(f"Argument '{key}' must be a boolean.")

    # Enum checks
    for key, spec in schema.arg_schema.items():
        if key not in arguments:
            continue
        enum_values = spec.get("enum")
        if enum_values is not None and arguments[key] not in enum_values:
            raise ToolInputError(
                f"Argument '{key}' must be one of {enum_values}."
            )

    # Minimum/maximum for integers
    for key, spec in schema.arg_schema.items():
        if key not in arguments:
            continue
        value = arguments[key]
        if isinstance(value, int) and not isinstance(value, bool):
            minimum = spec.get("minimum")
            maximum = spec.get("maximum")
            if minimum is not None and value < minimum:
                raise ToolInputError(
                    f"Argument '{key}' must be >= {minimum}."
                )
            if maximum is not None and value > maximum:
                raise ToolInputError(
                    f"Argument '{key}' must be <= {maximum}."
                )

    return arguments


def _truncate_output(data: Any, max_size: int) -> Any:
    """Truncate tool output to stay within max_size bytes.

    For dict/list outputs, drops items from the end until under the limit.
    For strings, truncates the string.
    """
    import json

    serialized = json.dumps(data, default=str)
    if len(serialized.encode("utf-8")) <= max_size:
        return data

    if isinstance(data, str):
        truncated = data[: max_size - 3] + "..."
        return truncated

    if isinstance(data, list):
        result = []
        for item in data:
            trial = result + [item]
            if len(json.dumps(trial, default=str).encode("utf-8")) > max_size:
                break
            result.append(item)
        if len(result) < len(data):
            result.append({"_truncated": True})
        return result

    if isinstance(data, dict):
        result = {}
        for k, v in data.items():
            trial = dict(result)
            trial[k] = v
            if len(json.dumps(trial, default=str).encode("utf-8")) > max_size:
                break
            result[k] = v
        if len(result) < len(data):
            result["_truncated"] = True
        return result

    return data


def _finite_float(value) -> float:
    """Coerce a numeric value to a finite float, defaulting non-finite to 0.0.

    Prevents NaN/Infinity (e.g. cosine distance against a zero vector) from
    being serialized into JSON fields, which PostgreSQL rejects.
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return 0.0
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return float(value)


# ---------------------------------------------------------------------------
# Tool: search_knowledge_base
# ---------------------------------------------------------------------------

SEARCH_KNOWLEDGE_BASE_SCHEMA = ToolSchema(
    name="search_knowledge_base",
    description=(
        "Search the conversation's knowledge base using semantic similarity. "
        "Always scoped to the authorized Knowledge Base; the model cannot "
        "specify an arbitrary KB."
    ),
    arg_schema={
        "query": {
            "type": "string",
            "description": "The natural-language search query.",
        },
        "limit": {
            "type": "integer",
            "description": "Maximum number of chunks to return (1-10).",
            "minimum": 1,
            "maximum": 10,
        },
        "threshold": {
            "type": "number",
            "description": "Optional minimum similarity (0-1).",
            "minimum": 0.0,
            "maximum": 1.0,
        },
    },
    required=["query"],
    max_output_size=4000,
)


def search_knowledge_base(
    *,
    arguments: Dict[str, Any],
    knowledge_base: KnowledgeBase,
    actor,
    embedding_provider,
) -> ToolResult:
    """Execute semantic search within the authorized knowledge base.

    The Knowledge Base is taken from the trusted conversation context,
    never from the model-supplied arguments.
    """
    schema = get_tool("search_knowledge_base")
    try:
        _validate_arguments(schema, arguments)
    except ToolInputError as exc:
        return ToolResult(
            tool_name="search_knowledge_base",
            ok=False,
            error_category="invalid_arguments",
            error_message=str(exc),
        )

    query = arguments["query"]
    if not query or not query.strip():
        return ToolResult(
            tool_name="search_knowledge_base",
            ok=False,
            error_category="invalid_arguments",
            error_message="Query must not be empty.",
        )

    limit = arguments.get("limit", 5)
    threshold = arguments.get("threshold")

    try:
        from knowledge.rag.service import rag_answer
        from knowledge.rag.providers import LLMProvider

        # We only need the retrieval part, not full RAG generation.
        # Use semantic_search directly.
        results = semantic_search(
            query_text=query,
            knowledge_base=knowledge_base,
            actor=actor,
            provider=embedding_provider,
            limit=limit,
            threshold=threshold,
        )
    except SemanticSearchError as exc:
        return ToolResult(
            tool_name="search_knowledge_base",
            ok=False,
            error_category="retrieval_failed",
            error_message="Search failed.",
        )
    except PermissionDenied:
        # The actor cannot access this knowledge base's workspace. Return
        # empty results instead of leaking existence or crashing the run.
        return ToolResult(
            tool_name="search_knowledge_base",
            ok=True,
            data={"chunks": [], "count": 0},
        )
    except Exception:  # defensive
        return ToolResult(
            tool_name="search_knowledge_base",
            ok=False,
            error_category="retrieval_failed",
            error_message="Search failed.",
        )

    # Build bounded output — only safe metadata, no raw content beyond chunk text.
    chunks = []
    for result in results:
        chunks.append(
            {
                "chunk_id": result.chunk.pk,
                "document_id": result.document.pk,
                "document_filename": result.document.original_filename,
                "chunk_index": result.chunk.chunk_index,
                "content": result.chunk.content,
                "similarity": _finite_float(result.similarity),
                "distance": _finite_float(result.distance),
            }
        )

    output = {"chunks": chunks, "count": len(chunks)}
    output = _truncate_output(output, schema.max_output_size)

    return ToolResult(
        tool_name="search_knowledge_base",
        ok=True,
        data=output,
    )


# ---------------------------------------------------------------------------
# Tool: get_source_details
# ---------------------------------------------------------------------------

GET_SOURCE_DETAILS_SCHEMA = ToolSchema(
    name="get_source_details",
    description=(
        "Retrieve bounded details for specific source chunks belonging to "
        "the authorized knowledge base. Returns chunk content and metadata."
    ),
    arg_schema={
        "chunk_ids": {
            "type": "string",
            "description": "Comma-separated chunk IDs to retrieve.",
        },
    },
    required=["chunk_ids"],
    max_output_size=4000,
)


def get_source_details(
    *,
    arguments: Dict[str, Any],
    knowledge_base: KnowledgeBase,
    actor,
) -> ToolResult:
    """Retrieve source chunk details scoped to the authorized KB."""
    schema = get_tool("get_source_details")
    try:
        _validate_arguments(schema, arguments)
    except ToolInputError as exc:
        return ToolResult(
            tool_name="get_source_details",
            ok=False,
            error_category="invalid_arguments",
            error_message=str(exc),
        )

    raw_ids = arguments["chunk_ids"]
    try:
        id_list = [
            int(x.strip()) for x in raw_ids.split(",") if x.strip()
        ]
    except ValueError:
        return ToolResult(
            tool_name="get_source_details",
            ok=False,
            error_category="invalid_arguments",
            error_message="chunk_ids must be comma-separated integers.",
        )

    if not id_list:
        return ToolResult(
            tool_name="get_source_details",
            ok=False,
            error_category="invalid_arguments",
            error_message="At least one chunk ID is required.",
        )

    if len(id_list) > 10:
        return ToolResult(
            tool_name="get_source_details",
            ok=False,
            error_category="invalid_arguments",
            error_message="Maximum 10 chunk IDs allowed.",
        )

    try:
        chunks = DocumentChunk.objects.filter(
            pk__in=id_list,
            index_run__document__knowledge_base=knowledge_base,
            index_run__document__active_index_run=models.F(
                "index_run__id"
            ),
            index_run__status="completed",
            index_run__embedding_status="completed",
        ).select_related("index_run__document")
    except Exception:  # defensive
        return ToolResult(
            tool_name="get_source_details",
            ok=False,
            error_category="retrieval_failed",
            error_message="Failed to retrieve sources.",
        )

    sources = []
    for chunk in chunks:
        sources.append(
            {
                "chunk_id": chunk.pk,
                "document_id": chunk.index_run.document.pk,
                "document_filename": chunk.index_run.document.original_filename,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "page_number": chunk.page_number,
            }
        )

    output = {"sources": sources, "count": len(sources)}
    output = _truncate_output(output, schema.max_output_size)

    return ToolResult(
        tool_name="get_source_details",
        ok=True,
        data=output,
    )


# ---------------------------------------------------------------------------
# Initialize registry
# ---------------------------------------------------------------------------

register_tool(SEARCH_KNOWLEDGE_BASE_SCHEMA)
register_tool(GET_SOURCE_DETAILS_SCHEMA)
