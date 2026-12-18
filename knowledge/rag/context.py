"""
Context building for the RAG pipeline.

Constructs a bounded context from retrieved semantic search results,
respecting a configurable token budget.

The token budget is enforced against the exact serialized context text
(including document labels, chunk labels, separators, and metadata) that
will be sent to the LLM. ``ContextBundle.total_tokens`` always equals the
token estimate of ``context_bundle.context_text``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from knowledge.chunking import DefaultTokenCounter, TokenCounter
from knowledge.models import Document, DocumentChunk


@dataclass(frozen=True)
class ContextChunk:
    """A single chunk included in the built context.

    Attributes:
        chunk: The DocumentChunk instance.
        document: The parent Document instance.
        similarity: Cosine similarity (1 - distance).
        distance: Cosine distance from semantic search.
        token_count: Estimated token count of the chunk's serialized block
            (including its document label and content).
    """

    chunk: DocumentChunk
    document: Document
    similarity: float
    distance: float
    token_count: int

    @property
    def chunk_id(self) -> int:
        return self.chunk.pk

    @property
    def chunk_index(self) -> int:
        return self.chunk.chunk_index

    @property
    def document_id(self) -> int:
        return self.document.pk

    @property
    def filename(self) -> str:
        return self.document.original_filename

    @property
    def page_number(self) -> Optional[int]:
        return self.chunk.page_number


@dataclass(frozen=True)
class ContextBundle:
    """A bounded context assembled from retrieved chunks.

    Attributes:
        chunks: Ordered list of ContextChunk instances (relevance order).
        total_tokens: Estimated token count of ``context_text`` exactly as
            serialized, including labels, separators, and metadata.
        source_documents: Set of document IDs referenced.
    """

    chunks: list
    total_tokens: int
    source_documents: frozenset

    @property
    def context_text(self) -> str:
        """The concatenated context text with source markers."""
        parts = []
        for chunk in self.chunks:
            parts.append(
                f"[Document {chunk.document_id}: '{chunk.filename}', "
                f"chunk {chunk.chunk_index}]\n{chunk.chunk.content}"
            )
        return "\n\n---\n\n".join(parts)


class ContextBuilder:
    """Builds a bounded context from semantic search results.

    Respects a configurable token budget, preserves chunk order by relevance,
    avoids duplicates, and never exceeds the budget. Oversized chunks (whose
    serialized block alone exceeds the budget) are skipped.
    """

    def __init__(self, token_counter: TokenCounter | None = None) -> None:
        self._token_counter = token_counter or DefaultTokenCounter()

    @staticmethod
    def _validate_token_budget(token_budget) -> int:
        if isinstance(token_budget, bool):
            raise ValueError("Token budget must be an integer, not a boolean.")
        if not isinstance(token_budget, int):
            raise ValueError("Token budget must be an integer.")
        if token_budget < 1:
            raise ValueError("Token budget must be at least 1.")
        return token_budget

    def _serialized_block_tokens(self, chunk: DocumentChunk, document: Document) -> int:
        block = (
            f"[Document {document.pk}: '{document.original_filename}', "
            f"chunk {chunk.chunk_index}]\n{chunk.content}"
        )
        return self._token_counter.count(block)

    def build(
        self,
        results: list,
        token_budget,
    ) -> ContextBundle:
        """Build a context bundle from search results within the token budget.

        Parameters:
            results: Semantic search results ordered by relevance.
            token_budget: Maximum estimated tokens for the serialized context.

        Returns:
            A :class:`ContextBundle` containing selected chunks.

        Raises:
            ValueError: If token_budget is invalid.
        """
        budget = self._validate_token_budget(token_budget)

        seen_chunk_ids = set()
        selected_blocks = []

        for result in results:
            chunk_id = result.chunk.pk
            if chunk_id in seen_chunk_ids:
                continue

            # Build candidate serialized text if we add this block, then count
            # tokens on the full text (supports non-additive token counters).
            candidate_blocks = selected_blocks + [(result, None)]
            candidate_parts = []
            for res, _ in candidate_blocks:
                candidate_parts.append(
                    f"[Document {res.document.pk}: '{res.document.original_filename}', "
                    f"chunk {res.chunk.chunk_index}]\n{res.chunk.content}"
                )
            candidate_context_text = "\n\n---\n\n".join(candidate_parts)
            proposed_total = self._token_counter.count(candidate_context_text)

            if proposed_total > budget:
                continue

            block_tokens = self._serialized_block_tokens(
                result.chunk, result.document
            )
            selected_blocks.append((result, block_tokens))
            seen_chunk_ids.add(chunk_id)

        selected_chunks = [
            ContextChunk(
                chunk=result.chunk,
                document=result.document,
                similarity=result.similarity,
                distance=result.distance,
                token_count=block_tokens,
            )
            for result, block_tokens in selected_blocks
        ]

        source_docs = frozenset(c.document_id for c in selected_chunks)

        # Build the bundle first, then derive total_tokens from the exact
        # serialized context_text so they are always consistent.
        bundle = ContextBundle(
            chunks=selected_chunks,
            total_tokens=0,
            source_documents=source_docs,
        )
        total_tokens = self._token_counter.count(bundle.context_text)

        return ContextBundle(
            chunks=selected_chunks,
            total_tokens=total_tokens,
            source_documents=source_docs,
        )
