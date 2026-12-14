"""Application-level exceptions for the embedding subsystem.

All exceptions are safe to surface to operators: they never contain API keys,
secrets, or complete document contents.
"""


class EmbeddingError(Exception):
    """Base exception for all embedding failures."""


class EmbeddingConfigurationError(EmbeddingError):
    """Raised when provider configuration is invalid (e.g. missing API key)."""


class EmbeddingInputError(EmbeddingError):
    """Raised when the caller supplies invalid input (e.g. empty text)."""


class EmbeddingResponseError(EmbeddingError):
    """Raised when the provider returns a malformed or incomplete response."""


class EmbeddingAPIError(EmbeddingError):
    """Raised when the provider API itself fails (wraps SDK errors)."""


class EmbeddingTimeoutError(EmbeddingAPIError):
    """Raised when a request to the provider times out."""
