"""
OpenAI chat/completion LLM provider for the RAG pipeline.

Configuration:
  - API key: read from the ``OPENAI_API_KEY`` environment variable only.
  - Model / timeout / retries: read from Django settings with conservative defaults.

Security:
  - The API key is not retained as an instance attribute beyond client construction.
  - Complete document contents are never logged.
  - Raw provider errors are wrapped in safe typed application exceptions.
  - No sensitive exception details are logged.
"""

from __future__ import annotations

import logging
import math
import os

from django.conf import settings

from openai import OpenAI
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, RateLimitError

from knowledge.rag.exceptions import (
    LLMProviderAPIError,
    LLMProviderConfigurationError,
    LLMProviderTimeoutError,
    LLMResponseError,
)
from knowledge.rag.providers import LLMProvider, LLMResponse

logger = logging.getLogger(__name__)


class OpenAILLMProvider:
    """OpenAI chat completion provider for RAG answer generation.

    Uses a chat model with the OpenAI Python SDK. Retries are configured once
    on the SDK client (exponential backoff for retryable errors).
    """

    provider_id = "openai"

    def __init__(
        self,
        *,
        model: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key or not api_key.strip():
            raise LLMProviderConfigurationError(
                "OPENAI_API_KEY environment variable is required to use the "
                "OpenAI LLM provider."
            )

        # Validate model: must be a non-empty string.
        if model is None:
            model = getattr(settings, "OPENAI_CHAT_MODEL", "gpt-3.5-turbo")
        if not isinstance(model, str) or not model.strip():
            raise LLMProviderConfigurationError(
                "LLM model must be a non-empty string."
            )
        self.model_id = model.strip()

        # Validate timeout: finite positive number; reject bool, zero, negative,
        # NaN, and infinity. Do not use `timeout or default`.
        if timeout is None:
            timeout = getattr(settings, "OPENAI_CHAT_REQUEST_TIMEOUT", 30)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise LLMProviderConfigurationError(
                "LLM request timeout must be a number."
            )
        timeout = float(timeout)
        if math.isnan(timeout) or math.isinf(timeout):
            raise LLMProviderConfigurationError(
                "LLM request timeout must be finite."
            )
        if timeout <= 0:
            raise LLMProviderConfigurationError(
                "LLM request timeout must be positive."
            )
        request_timeout = timeout

        # Validate max_retries: non-negative integer; reject bool, float,
        # string, and negative values. Do not use `max_retries or default`.
        if max_retries is None:
            max_retries = getattr(settings, "OPENAI_CHAT_MAX_RETRIES", 3)
        if isinstance(max_retries, bool) or not isinstance(max_retries, int):
            raise LLMProviderConfigurationError(
                "LLM max retries must be an integer."
            )
        if max_retries < 0:
            raise LLMProviderConfigurationError(
                "LLM max retries must be non-negative."
            )

        self._client = OpenAI(
            api_key=api_key,
            timeout=request_timeout,
            max_retries=max_retries,
        )

    # -- Public API -----------------------------------------------------

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Generate a text response given system and user prompts."""
        try:
            response = self._client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
            )
        except APITimeoutError as exc:
            raise LLMProviderTimeoutError(
                "Request to the LLM provider timed out."
            ) from exc
        except APIConnectionError as exc:
            raise LLMProviderAPIError(
                "Unable to connect to the LLM provider."
            ) from exc
        except RateLimitError as exc:
            raise LLMProviderAPIError(
                "LLM provider rate limit exceeded."
            ) from exc
        except APIStatusError as exc:
            raise LLMProviderAPIError(
                "LLM provider returned an error."
            ) from exc
        except APIError as exc:
            raise LLMProviderAPIError(
                "LLM provider request failed."
            ) from exc
        except Exception:  # defensive: never expose SDK internals
            logger.error("Unexpected error calling LLM provider")
            raise LLMProviderAPIError("LLM provider request failed.") from None

        return self._validate_response(response)

    # -- Internals ------------------------------------------------------

    def _validate_response(self, response) -> LLMResponse:
        """Validate the SDK response and return a typed LLMResponse."""
        choices = getattr(response, "choices", None)
        if not isinstance(choices, list) or len(choices) == 0:
            raise LLMResponseError(
                "LLM provider response is missing choices."
            )

        choice = choices[0]
        message = getattr(choice, "message", None)
        if message is None:
            raise LLMResponseError(
                "LLM provider response choice is missing a message."
            )

        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError(
                "LLM provider returned an empty or non-string response."
            )

        model = getattr(response, "model", None)
        if not isinstance(model, str) or not model.strip():
            raise LLMResponseError(
                "LLM provider response is missing a model identifier."
            )

        return LLMResponse(
            content=content.strip(),
            model=model.strip(),
            provider_id=self.provider_id,
        )


class GroqLLMProvider:
    """Groq chat completion provider for RAG answer generation.

    Uses the OpenAI Python SDK with a custom base_url pointing at
    Groq's OpenAI-compatible API endpoint
    (https://api.groq.com/openai/v1).

    Configuration:
      - API key: read from the ``GROQ_API_KEY`` environment variable only.
      - Model / timeout / retries: read from Django settings.
    """

    provider_id = "groq"

    def __init__(
        self,
        *,
        model: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        api_key = os.environ.get("GROQ_API_KEY", "")
        if not api_key or not api_key.strip():
            raise LLMProviderConfigurationError(
                "GROQ_API_KEY environment variable is required to use the "
                "Groq LLM provider."
            )

        if model is None:
            model = getattr(settings, "GROQ_MODEL", "")
        if not isinstance(model, str) or not model.strip():
            raise LLMProviderConfigurationError(
                "Groq LLM model must be a non-empty string."
            )
        self.model_id = model.strip()

        if timeout is None:
            timeout = getattr(settings, "OPENAI_CHAT_REQUEST_TIMEOUT", 30)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise LLMProviderConfigurationError(
                "Groq LLM request timeout must be a number."
            )
        timeout = float(timeout)
        if math.isnan(timeout) or math.isinf(timeout):
            raise LLMProviderConfigurationError(
                "Groq LLM request timeout must be finite."
            )
        if timeout <= 0:
            raise LLMProviderConfigurationError(
                "Groq LLM request timeout must be positive."
            )
        request_timeout = timeout

        if max_retries is None:
            max_retries = getattr(settings, "OPENAI_CHAT_MAX_RETRIES", 3)
        if isinstance(max_retries, bool) or not isinstance(max_retries, int):
            raise LLMProviderConfigurationError(
                "Groq LLM max retries must be an integer."
            )
        if max_retries < 0:
            raise LLMProviderConfigurationError(
                "Groq LLM max retries must be non-negative."
            )

        base_url = getattr(settings, "GROQ_BASE_URL", "https://api.groq.com/openai/v1")

        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=request_timeout,
            max_retries=max_retries,
        )

    # -- Public API -----------------------------------------------------

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Generate a text response given system and user prompts."""
        try:
            response = self._client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
            )
        except APITimeoutError as exc:
            raise LLMProviderTimeoutError(
                "Request to the Groq LLM provider timed out."
            ) from exc
        except APIConnectionError as exc:
            raise LLMProviderAPIError(
                "Unable to connect to the Groq LLM provider."
            ) from exc
        except RateLimitError as exc:
            raise LLMProviderAPIError(
                "Groq LLM provider rate limit exceeded."
            ) from exc
        except APIStatusError as exc:
            raise LLMProviderAPIError(
                "Groq LLM provider returned an error."
            ) from exc
        except APIError as exc:
            raise LLMProviderAPIError(
                "Groq LLM provider request failed."
            ) from exc
        except Exception:  # defensive: never expose SDK internals
            logger.error("Unexpected error calling Groq LLM provider")
            raise LLMProviderAPIError("Groq LLM provider request failed.") from None

        return self._validate_response(response)

    # -- Internals ------------------------------------------------------

    def _validate_response(self, response) -> LLMResponse:
        """Validate the SDK response and return a typed LLMResponse."""
        choices = getattr(response, "choices", None)
        if not isinstance(choices, list) or len(choices) == 0:
            logger.error(
                "Groq LLM response validation failed | failure_category=missing_or_empty_choices | "
                "choices_is_list=%s | choices_count=%s | choices_type=%s",
                isinstance(choices, list),
                len(choices) if isinstance(choices, list) else None,
                type(choices).__name__,
            )
            raise LLMResponseError(
                "Groq LLM provider response is missing choices."
            )

        choice = choices[0]
        message = getattr(choice, "message", None)
        if message is None:
            logger.error(
                "Groq LLM response validation failed | failure_category=missing_message | "
                "choices_count=%s",
                len(choices),
            )
            raise LLMResponseError(
                "Groq LLM provider response choice is missing a message."
            )

        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            logger.error(
                "Groq LLM response validation failed | failure_category=empty_or_non_string_content | "
                "choices_count=%s | content_is_none=%s | content_type=%s | content_is_empty=%s | "
                "finish_reason=%s | tool_calls_count=%s | refusal_is_none=%s | response_model=%s",
                len(choices),
                content is None,
                type(content).__name__,
                (content is not None) and not content.strip(),
                getattr(choice, "finish_reason", None),
                len(getattr(message, "tool_calls", []) or []),
                getattr(message, "refusal", None) is None,
                getattr(response, "model", None),
            )
            raise LLMResponseError(
                "Groq LLM provider returned an empty or non-string response."
            )

        model = getattr(response, "model", None)
        if not isinstance(model, str) or not model.strip():
            logger.error(
                "Groq LLM response validation failed | failure_category=missing_or_non_string_model | "
                "model_is_none=%s | model_type=%s",
                model is None,
                type(model).__name__,
            )
            raise LLMResponseError(
                "Groq LLM provider response is missing a model identifier."
            )

        return LLMResponse(
            content=content.strip(),
            model=model.strip(),
            provider_id=self.provider_id,
        )
