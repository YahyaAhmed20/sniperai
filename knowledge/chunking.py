"""
Pure text chunking module.

This module provides a dependency-free, deterministic text chunking algorithm
that splits extracted text into overlapping chunks with precise character
offsets. It is independent of Django ORM and can be unit-tested in isolation.

Token counting uses a pluggable TokenCounter interface. The default
implementation uses a character-based heuristic (ceil(len(text) / 4)) which is
NOT a real tokenizer for any specific embedding model. It is a placeholder
that works with any language (Arabic, English, Unicode) without external
dependencies. Replace with a model-specific tokenizer (e.g. tiktoken,
transformers.AutoTokenizer) when the embedding provider is selected.

The estimated_token_count of every ChunkResult is computed as
token_counter.count(chunk.content) on the final chunk slice — never as a sum
of per-word counts. This guarantees consistency between the reported count
and the actual chunk content.

Whitespace-only separators (spaces, tabs, newlines) between words are
preserved inside chunk content because chunks are sliced from the original
source text. Non-whitespace text is never silently lost.

No external packages are required. No database access is performed.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Optional, Protocol


class ChunkingConfigError(ValueError):
    """Raised when chunking configuration is invalid."""


class TokenCounter(Protocol):
    """Abstract interface for counting tokens in text.

    Implementations can be swapped later (e.g. for tiktoken or
    transformers.AutoTokenizer) without changing the chunking logic.
    """

    def count(self, text: str) -> int:
        """Return estimated token count for the given text."""
        raise NotImplementedError


class DefaultTokenCounter:
    """Deterministic character-based token counter.

    Estimates tokens as ceil(len(text) / 4). This is NOT a real tokenizer
    for any specific embedding model. Accuracy is approximate and varies by
    language; it is a placeholder that works with any language (Arabic,
    English, Unicode) without external dependencies.
    """

    CHARS_PER_TOKEN = 4

    def count(self, text: str) -> int:
        if not text:
            return 0
        # Ceiling division: ceil(len / CHARS_PER_TOKEN)
        return -(-len(text) // self.CHARS_PER_TOKEN)


@dataclass(frozen=True)
class ChunkResult:
    """Result of chunking a single text segment.

    Attributes:
        content: The chunk text, exactly equal to
            source_text[char_offset_start:char_offset_end].
        chunk_index: Zero-based index within the chunking run.
        char_offset_start: Inclusive start offset in the source text.
        char_offset_end: Exclusive end offset in the source text.
        content_hash: SHA-256 hex digest of content encoded as UTF-8.
        estimated_token_count: token_counter.count(content) on the final
            slice — model-agnostic estimate, not a real tokenizer count.
    """

    content: str
    chunk_index: int
    char_offset_start: int
    char_offset_end: int
    content_hash: str
    estimated_token_count: int


@dataclass(frozen=True)
class ChunkingConfig:
    """Configuration for the chunking algorithm."""

    target_tokens: int = 512
    max_tokens: int = 768
    overlap_tokens: int = 100
    chunking_version: str = "v1"

    def __post_init__(self):
        _validate_config(self)


def _validate_config(config: ChunkingConfig) -> None:
    """Validate chunking configuration parameters.

    Raises:
        ChunkingConfigError: If any parameter is invalid.
    """
    if config.target_tokens <= 0:
        raise ChunkingConfigError("target_tokens must be > 0")
    if config.max_tokens < config.target_tokens:
        raise ChunkingConfigError("max_tokens must be >= target_tokens")
    if config.overlap_tokens < 0:
        raise ChunkingConfigError("overlap_tokens must be >= 0")
    if config.overlap_tokens >= config.max_tokens:
        raise ChunkingConfigError("overlap_tokens must be < max_tokens")


def _hash_content(content: str) -> str:
    """SHA-256 hex digest of content encoded as UTF-8."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _split_words(text: str) -> list[tuple[int, int, str]]:
    """Split text into whitespace-separated words with absolute character offsets.

    Uses \\S+ to match any non-whitespace sequence, preserving Arabic and
    Unicode characters without splitting them in the middle.

    Returns list of (start_offset, end_offset, content).
    """
    words: list[tuple[int, int, str]] = []
    for m in re.finditer(r"\S+", text):
        words.append((m.start(), m.end(), m.group()))
    return words


def _is_sentence_terminator(word_content: str) -> bool:
    """Check if word ends with sentence-terminating punctuation (. ! ? ؟)."""
    return bool(word_content) and word_content[-1] in ".!?؟"


def _is_paragraph_break(text: str, word_end: int) -> bool:
    """Check if word is followed by paragraph break (\\n\\n or more)."""
    remaining = text[word_end:]
    return remaining.startswith("\n\n") or remaining.startswith("\r\n\r\n")


def _is_end_of_heading_line(text: str, word_end: int) -> bool:
    """Check if the current word is the last word on a Markdown heading line.

    A heading line starts with # (1-7) and ends at a newline. If we just
    finished a heading line, ending the chunk here would leave the heading
    isolated. We prefer to keep the heading with its following paragraph
    when it fits within max_tokens.
    """
    if word_end >= len(text):
        return False
    # The current word must end at a newline (end of line)
    if text[word_end] not in "\n\r":
        return False
    # Walk backwards from word_end to find line start
    line_start = word_end
    while line_start > 0 and text[line_start - 1] not in "\n\r":
        line_start -= 1
    line_prefix = text[line_start:word_end].rstrip()
    stripped = line_prefix.lstrip()
    return stripped.startswith("#") and len(stripped) <= 7


def _current_word_end(text: str, word_end: int) -> int:
    """Find the end of the current word (excluding trailing whitespace)."""
    end = word_end
    while end < len(text) and text[end] not in " \t\n\r":
        end += 1
    return end


def _is_natural_boundary(text: str, word_end: int, word_content: str) -> bool:
    """Check if it is acceptable to end a chunk after this word.

    Priority:
      1. End of heading line (avoid isolating heading; keep with paragraph)
      2. Sentence terminator (word ends with . ! ? ؟)
      3. Paragraph break (text after word starts with \\n\\n)
    """
    # If we just ended a heading line, do NOT end the chunk here if the
    # following paragraph can fit (handled by caller via max_tokens check).
    # We still return True so the caller can decide, but the caller should
    # prefer continuing when a heading just ended.
    if _is_end_of_heading_line(text, word_end):
        return False  # Never end right after a heading line
    if _is_sentence_terminator(word_content):
        return True
    if _is_paragraph_break(text, word_end):
        return True
    return False


def _get_chunk_words(
    text: str, chunk: ChunkResult
) -> list[tuple[int, int, str]]:
    """Extract words from a chunk's content with their absolute offsets."""
    chunk_text = text[chunk.char_offset_start : chunk.char_offset_end]
    words: list[tuple[int, int, str]] = []
    base = chunk.char_offset_start
    for m in re.finditer(r"\S+", chunk_text):
        words.append((base + m.start(), base + m.end(), m.group()))
    return words


def _count_overlap_substring(
    text: str, overlap_words: list[tuple[int, int, str]], token_counter: TokenCounter
) -> int:
    """Count tokens of the complete overlap substring, not sum of words."""
    if not overlap_words:
        return 0
    overlap_start = overlap_words[0][0]
    overlap_end = overlap_words[-1][1]
    return token_counter.count(text[overlap_start:overlap_end])


def chunk_text(
    text: str,
    token_counter: Optional[TokenCounter] = None,
    config: Optional[ChunkingConfig] = None,
) -> list[ChunkResult]:
    """Split text into overlapping chunks with precise character offsets.

    Algorithm:
      1. Validate configuration.
      2. Split text into whitespace-separated words with offsets.
      3. For each chunk:
         a. Select overlap from previous chunk, but limit it so that at
            least one new word can fit within max_tokens.
            Overlap token count is measured against the complete overlap
            substring, not a sum of per-word counts.
         b. Add new words until max_tokens would be exceeded.
            Candidate chunk size is measured against the complete candidate
            source slice.
         c. Try to end at target_tokens if at a natural boundary.
            Never exceed max_tokens to reach a boundary.
      4. Build chunk from original text slice
         (source_text[start:end] == content).
      5. estimated_token_count = token_counter.count(chunk.content).

    Guarantees:
      - source_text[start:end] == content for every chunk
      - No empty chunks
      - Deterministic output for same inputs
      - Progress guaranteed (at least one NEW word advanced per chunk;
        overlap words never count as progress)
      - max_tokens is a hard limit (exception: single indivisible word
        that alone exceeds max_tokens)
      - overlap_tokens uses same TokenCounter as chunk sizing
      - No word is split in the middle
      - Arabic and Unicode characters preserved intact

    Parameters:
      text: Source text to chunk.
      token_counter: TokenCounter implementation. Defaults to
          DefaultTokenCounter.
      config: ChunkingConfig. Defaults to ChunkingConfig().

    Returns:
      List of ChunkResult sorted by chunk_index. Empty list for empty or
      whitespace-only text.
    """
    if config is None:
        config = ChunkingConfig()
    if token_counter is None:
        token_counter = DefaultTokenCounter()

    _validate_config(config)

    if not text or not text.strip():
        return []

    words = _split_words(text)
    if not words:
        return []

    chunks: list[ChunkResult] = []
    chunk_index = 0
    word_idx = 0

    while word_idx < len(words):
        chunk_words: list[tuple[int, int, str]] = []
        overlap_selected: list[tuple[int, int, str]] = []

        # --- Step 1: Select overlap from previous chunk ---
        # Limit overlap so that at least one new word can fit within max_tokens.
        # Overlap token count is measured against the COMPLETE overlap
        # substring (including whitespace between overlap words), not a sum
        # of per-word counts, to guarantee consistency.
        if chunk_index > 0 and config.overlap_tokens > 0 and chunks:
            prev_words = _get_chunk_words(text, chunks[-1])
            next_word_cost = (
                token_counter.count(words[word_idx][2])
                if word_idx < len(words)
                else 0
            )
            # We must leave room for at least one new word:
            # overlap_tokens + next_word_cost <= max_tokens
            max_overlap_affordable = config.max_tokens - next_word_cost
            actual_overlap_limit = min(config.overlap_tokens, max_overlap_affordable)

            overlap_selected: list[tuple[int, int, str]] = []
            for w in reversed(prev_words):
                trial_selected = [w] + overlap_selected
                trial_start = trial_selected[0][0]
                trial_end = trial_selected[-1][1]
                trial_tokens = token_counter.count(text[trial_start:trial_end])
                if trial_tokens > actual_overlap_limit:
                    break
                overlap_selected = trial_selected

        chunk_words.extend(overlap_selected)

        # Remember word index before adding new words (for progress check)
        new_word_start_idx = word_idx

        # --- Step 2: Add new words until max_tokens would be exceeded ---
        while word_idx < len(words):
            w_start, w_end, w_content = words[word_idx]

            # Candidate chunk: all current chunk_words + this new word
            candidate_start = chunk_words[0][0] if chunk_words else w_start
            candidate_tokens = token_counter.count(text[candidate_start:w_end])

            if candidate_tokens > config.max_tokens and chunk_words:
                break

            chunk_words.append((w_start, w_end, w_content))
            word_idx += 1

            # Check if we reached target_tokens at a natural boundary
            current_tokens = token_counter.count(
                text[chunk_words[0][0] : chunk_words[-1][1]]
            )
            if current_tokens >= config.target_tokens:
                if _is_natural_boundary(text, w_end, w_content):
                    break

        # --- Progress guarantee: advance at least one NEW word ---
        # Overlap words never count as progress.
        if word_idx == new_word_start_idx:
            # No new word was added. This happens when overlap took all
            # the budget and the next new word cannot fit.
            # Per spec: if one new word alone exceeds max_tokens, allow it
            # as the documented exception.
            if word_idx < len(words):
                w_start, w_end, w_content = words[word_idx]
                chunk_words = [(w_start, w_end, w_content)]
                word_idx += 1

        # --- Step 3: Build chunk from original text slice ---
        chunk_start = chunk_words[0][0]
        chunk_end = chunk_words[-1][1]
        chunk_content = text[chunk_start:chunk_end]
        estimated_tokens = token_counter.count(chunk_content)

        chunks.append(
            ChunkResult(
                content=chunk_content,
                chunk_index=chunk_index,
                char_offset_start=chunk_start,
                char_offset_end=chunk_end,
                content_hash=_hash_content(chunk_content),
                estimated_token_count=estimated_tokens,
            )
        )
        chunk_index += 1

    return chunks
