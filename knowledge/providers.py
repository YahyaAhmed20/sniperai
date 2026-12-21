"""
Provider selection utilities for embedding and LLM providers.

Reads EMBEDDING_PROVIDER and LLM_PROVIDER environment variables to select
the appropriate provider implementation, consistent across all chat paths
(normal RAG chat and Agent Mode).
"""

from __future__ import annotations

import os

from knowledge.embeddings.gemini import GeminiEmbeddingProvider
from knowledge.embeddings.llm import GroqLLMProvider, OpenAILLMProvider
from knowledge.embeddings.openai import OpenAIEmbeddingProvider


def get_embedding_provider():
    """Select embedding provider via EMBEDDING_PROVIDER env var.

    ``gemini`` selects GeminiEmbeddingProvider; anything else (default
    ``openai``) selects OpenAIEmbeddingProvider.
    """
    provider_name = os.environ.get("EMBEDDING_PROVIDER", "openai")
    if provider_name == "gemini":
        return GeminiEmbeddingProvider()
    return OpenAIEmbeddingProvider()


def get_llm_provider():
    """Select LLM provider via LLM_PROVIDER env var.

    ``groq`` selects GroqLLMProvider; anything else (default ``openai``)
    selects OpenAILLMProvider.
    """
    provider_name = os.environ.get("LLM_PROVIDER", "openai")
    if provider_name == "groq":
        return GroqLLMProvider()
    return OpenAILLMProvider()
