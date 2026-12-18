"""
Application-level exceptions for the agents system.

All exceptions are typed so views and services can return safe, structured
error responses without leaking internal details.
"""

from __future__ import annotations


class AgentError(Exception):
    """Base exception for all agent system failures."""


class AgentInputError(AgentError):
    """Raised when agent input validation fails."""


class AgentExecutionError(AgentError):
    """Raised when agent orchestration fails at runtime."""


class ToolNotFoundError(AgentError):
    """Raised when a requested tool is not in the allowlisted registry."""


class ToolInputError(AgentError):
    """Raised when tool arguments fail validation."""


class ToolExecutionError(AgentError):
    """Raised when a tool fails during execution."""


class ToolOutputLimitError(AgentError):
    """Raised when tool output exceeds the configured size limit."""


class AgentLimitError(AgentError):
    """Raised when agent iteration or call limits are exceeded."""


class ApprovalError(AgentError):
    """Base exception for approval lifecycle failures."""


class ApprovalNotFoundError(ApprovalError):
    """Raised when an approval record does not exist."""


class ApprovalAlreadyDecidedError(ApprovalError):
    """Raised when an approval has already been decided."""


class ApprovalExpiredError(ApprovalError):
    """Raised when an approval has expired."""


class ApprovalUnauthorizedError(ApprovalError):
    """Raised when the user is not authorized to decide an approval."""


class ApprovalReplayError(ApprovalError):
    """Raised when an approval replay attempt is detected."""
