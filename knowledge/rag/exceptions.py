"""
Application-level exceptions for the RAG pipeline.
"""

from __future__ import annotations


class RAGError(Exception):
    """Base exception for all RAG pipeline failures."""


class RAGInputError(RAGError):
    """Raised when RAG input validation fails."""


class RAGInsufficientContextError(RAGError):
    """Raised when no relevant context is retrieved for the query."""


class LLMProviderError(Exception):
    """Base exception for LLM provider failures."""


class LLMProviderConfigurationError(LLMProviderError):
    """Raised when LLM provider configuration is invalid (e.g. missing API key)."""


class LLMProviderAPIError(LLMProviderError):
    """Raised when the LLM provider API itself fails (wraps SDK errors)."""


class LLMProviderTimeoutError(LLMProviderAPIError):
    """Raised when a request to the LLM provider times out."""


class LLMResponseError(LLMProviderError):
    """Raised when the LLM provider returns a malformed or empty response."""
