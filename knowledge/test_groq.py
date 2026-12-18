"""
Isolated unit tests for the Groq LLM provider.

No real API calls are made. The OpenAI SDK client is mocked everywhere.
These tests do not access the database.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import unittest

from knowledge.embeddings.llm import GroqLLMProvider
from knowledge.rag.exceptions import (
    LLMProviderAPIError,
    LLMProviderConfigurationError,
    LLMProviderTimeoutError,
    LLMResponseError,
)
from knowledge.rag.providers import LLMResponse

from django.conf import settings

FAKE_API_KEY = "gsk_test1234567890abcdef"
FAKE_MODEL = "llama-3.1-8b-instant"


def _make_choice(content):
    """Build a fake OpenAI-compatible chat completion choice."""
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message)
    return choice


def _make_response(choices, model=FAKE_MODEL):
    """Build a fake OpenAI-compatible chat completion response."""
    return SimpleNamespace(choices=choices, model=model)


class TestGroqProviderIdentity(unittest.TestCase):
    def test_provider_identity(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": FAKE_API_KEY}):
            with patch.object(settings, "GROQ_MODEL", FAKE_MODEL):
                with patch("knowledge.embeddings.llm.OpenAI") as mock_openai:
                    mock_client = MagicMock()
                    mock_openai.return_value = mock_client
                    provider = GroqLLMProvider()
        self.assertEqual(provider.provider_id, "groq")
        self.assertEqual(provider.model_id, FAKE_MODEL)

    def test_client_configured_with_groq_base_url(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": FAKE_API_KEY}):
            with patch.object(settings, "GROQ_MODEL", FAKE_MODEL):
                with patch("knowledge.embeddings.llm.OpenAI") as mock_openai:
                    mock_client = MagicMock()
                    mock_openai.return_value = mock_client
                    GroqLLMProvider(model="llama-3.1-70b-versatile")
                    _, kwargs = mock_openai.call_args
                    self.assertEqual(
                        kwargs["base_url"], "https://api.groq.com/openai/v1"
                    )
                    self.assertEqual(kwargs["api_key"], FAKE_API_KEY)


class TestGroqProviderConfiguration(unittest.TestCase):
    def test_missing_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMProviderConfigurationError):
                GroqLLMProvider()

    def test_empty_api_key(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "   "}):
            with self.assertRaises(LLMProviderConfigurationError):
                GroqLLMProvider()

    def test_missing_model(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.llm.OpenAI"):
                with patch.object(
                    GroqLLMProvider, "__init__", return_value=None
                ):
                    pass
                # Directly test that empty model raises
                with patch("knowledge.embeddings.llm.OpenAI") as mock_openai:
                    mock_openai.return_value = MagicMock()
                    with self.assertRaises(LLMProviderConfigurationError):
                        GroqLLMProvider(model="   ")


class TestGroqProviderGenerate(unittest.TestCase):
    def test_generate_success(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.llm.OpenAI") as mock_openai:
                mock_client = MagicMock()
                mock_openai.return_value = mock_client
                provider = GroqLLMProvider(model=FAKE_MODEL)

                mock_client.chat.completions.create.return_value = _make_response(
                    [_make_choice("The capital of France is Paris.")]
                )
                response = provider.generate(
                    system_prompt="You are helpful.",
                    user_prompt="What is the capital of France?",
                )

        self.assertIsInstance(response, LLMResponse)
        self.assertEqual(response.content, "The capital of France is Paris.")
        self.assertEqual(response.model, FAKE_MODEL)
        self.assertEqual(response.provider_id, "groq")

        mock_client.chat.completions.create.assert_called_once()
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(call_kwargs["model"], FAKE_MODEL)
        self.assertEqual(call_kwargs["temperature"], 0)
        self.assertEqual(len(call_kwargs["messages"]), 2)
        self.assertEqual(call_kwargs["messages"][0]["role"], "system")
        self.assertEqual(call_kwargs["messages"][1]["role"], "user")

    def test_generate_empty_content_raises(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.llm.OpenAI") as mock_openai:
                mock_client = MagicMock()
                mock_openai.return_value = mock_client
                provider = GroqLLMProvider(model=FAKE_MODEL)

                mock_client.chat.completions.create.return_value = _make_response(
                    [_make_choice("")]
                )
                with self.assertRaises(LLMResponseError):
                    provider.generate(
                        system_prompt="sys", user_prompt="user"
                    )

    def test_generate_timeout_raises(self):
        from openai import APITimeoutError

        with patch.dict(os.environ, {"GROQ_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.llm.OpenAI") as mock_openai:
                mock_client = MagicMock()
                mock_openai.return_value = mock_client
                provider = GroqLLMProvider(model=FAKE_MODEL)

                mock_client.chat.completions.create.side_effect = APITimeoutError(
                    request=MagicMock()
                )
                with self.assertRaises(LLMProviderTimeoutError):
                    provider.generate(system_prompt="sys", user_prompt="user")

    def test_generate_api_error_raises(self):
        from openai import APIConnectionError

        with patch.dict(os.environ, {"GROQ_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.llm.OpenAI") as mock_openai:
                mock_client = MagicMock()
                mock_openai.return_value = mock_client
                provider = GroqLLMProvider(model=FAKE_MODEL)

                mock_client.chat.completions.create.side_effect = APIConnectionError(
                    request=MagicMock()
                )
                with self.assertRaises(LLMProviderAPIError):
                    provider.generate(system_prompt="sys", user_prompt="user")

    def test_generate_rate_limit_raises(self):
        from openai import RateLimitError

        with patch.dict(os.environ, {"GROQ_API_KEY": FAKE_API_KEY}):
            with patch("knowledge.embeddings.llm.OpenAI") as mock_openai:
                mock_client = MagicMock()
                mock_openai.return_value = mock_client
                provider = GroqLLMProvider(model=FAKE_MODEL)

                mock_client.chat.completions.create.side_effect = RateLimitError(
                    "rl", response=MagicMock(), body=MagicMock()
                )
                with self.assertRaises(LLMProviderAPIError):
                    provider.generate(system_prompt="sys", user_prompt="user")


if __name__ == "__main__":
    unittest.main()
