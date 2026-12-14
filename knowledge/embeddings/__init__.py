"""Embeddings provider abstractions and OpenAI implementation.

This package keeps the embedding orchestration provider-neutral so another
provider can be added later without rewriting the embedding service. The
provider interface does not depend on Django ORM models.
"""
