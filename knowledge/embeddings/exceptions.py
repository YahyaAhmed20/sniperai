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
    """Raised when the provider API itself fails (wraps SDK errors).

    Safe to surface to operators: never contains API keys, secrets, or
    complete document contents. Carries optional safe diagnostic metadata:
    provider name, HTTP status code, and error category.
    """

    def __init__(
        self,
        message: str = "Embedding provider request failed.",
        *,
        provider: str | None = None,
        status_code: int | None = None,
        error_category: str | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.error_category = error_category


class EmbeddingTimeoutError(EmbeddingAPIError):
    """Raised when a request to the provider times out."""
