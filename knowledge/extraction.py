"""
Document text extraction engine for PDF, TXT, and Markdown files.

This module provides a dedicated, independently testable text extraction
service. It is separate from views, models, and upload services so that
extraction logic can be unit-tested in isolation and later adapted to run
asynchronously (e.g., via Celery) without rewriting the extraction logic.

Extraction results:
  - extracted_text: The raw text content extracted from the file.
  - extraction_method: Identifier of the extractor used ("pypdf", "builtin").
  - text_length: Character count of the extracted text.
  - checksum: SHA-256 hex digest of the UTF-8 encoded extracted text.

Error handling:
  - All extraction errors raise dedicated exceptions with user-safe messages.
  - Technical details (tracebacks, local file paths, stack traces) are never
    included in exception messages exposed to callers.
  - The original uploaded file is never modified or deleted.

Security limitations:
  - Page-count and text-size limits protect against trivially large inputs
    but do NOT fully protect against PDF parser CPU or memory exhaustion
    (e.g., decompression bombs, deeply nested objects). pypdf performs its
    own parsing; callers should enforce timeouts at the service layer when
    processing untrusted PDFs in production.
"""

from dataclasses import dataclass
from hashlib import sha256
import io
import os

import pypdf

# --- Limits (explicit constants for central adjustment) ---

MAX_PAGES = 500
MAX_TEXT_SIZE = 500_000  # characters

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}

# Page separator used when joining text from multiple pages.
PAGE_SEPARATOR = "\n"

# --- Exceptions ---


class ExtractionError(Exception):
    """Base exception for all extraction failures."""


class UnsupportedFileTypeError(ExtractionError):
    """Raised when the file extension is not in the allowlist."""


class InvalidFileError(ExtractionError):
    """Raised when a file cannot be read or parsed (malformed, corrupt)."""


class EncryptedPDFError(ExtractionError):
    """Raised when a PDF is encrypted and cannot be opened without a password."""


class PageLimitExceededError(ExtractionError):
    """Raised when a PDF has more pages than MAX_PAGES."""


class TextSizeExceededError(ExtractionError):
    """Raised when extracted text exceeds MAX_TEXT_SIZE characters."""


# --- Result contract ---


@dataclass(frozen=True)
class ExtractionResult:
    """Immutable result of a text extraction operation."""

    extracted_text: str
    extraction_method: str
    text_length: int
    checksum: str


# --- Helpers ---


def _checksum(text: str) -> str:
    """Return SHA-256 hex digest of the UTF-8 encoded text."""
    return sha256(text.encode("utf-8")).hexdigest()


def _enforce_text_size(text: str, method: str) -> None:
    """Raise TextSizeExceededError if text exceeds MAX_TEXT_SIZE."""
    if len(text) > MAX_TEXT_SIZE:
        raise TextSizeExceededError(
            f"Extracted text ({len(text)} characters) exceeds the maximum "
            f"allowed size ({MAX_TEXT_SIZE} characters). "
            "Reduce the document size or split it into smaller parts."
        )


def _extension_of(filename: str) -> str:
    """Return the lowercase file extension including the leading dot."""
    _, ext = os.path.splitext(filename)
    return ext.lower()


# --- Extractors ---


def extract_pdf(file_obj) -> str:
    """Extract text from a PDF file-like object using pypdf.PdfReader.

    Reads page by page, enforces page-count and text-size limits,
    and rejects encrypted PDFs.

    Raises:
        EncryptedPDFError: If the PDF is encrypted.
        PageLimitExceededError: If the PDF has more than MAX_PAGES pages.
        InvalidFileError: If the PDF is malformed or cannot be parsed,
            or if a page extraction fails.
        TextSizeExceededError: If extracted text exceeds MAX_TEXT_SIZE.
    """
    try:
        reader = pypdf.PdfReader(file_obj)
    except pypdf.errors.PdfReadError as exc:
        raise InvalidFileError(
            "The PDF file is malformed or cannot be parsed."
        ) from exc
    except Exception as exc:  # pragma: no cover - defensive catch-all
        raise InvalidFileError(
            "The PDF file could not be opened."
        ) from exc

    try:
        is_encrypted = reader.is_encrypted
    except Exception as exc:
        raise InvalidFileError(
            "The PDF file structure could not be read."
        ) from exc

    if is_encrypted:
        raise EncryptedPDFError(
            "The PDF file is encrypted and cannot be processed without a password."
        )

    try:
        pages = reader.pages
        page_count = len(pages)
    except Exception as exc:
        raise InvalidFileError(
            "The PDF page structure could not be read."
        ) from exc

    if page_count > MAX_PAGES:
        raise PageLimitExceededError(
            f"The PDF has {page_count} pages, which exceeds the "
            f"maximum of {MAX_PAGES} pages allowed."
        )

    parts: list[str] = []
    cumulative_length = 0
    separator_len = len(PAGE_SEPARATOR)

    for page in pages:
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:
            raise InvalidFileError(
                "A page in the PDF could not be extracted."
            ) from exc

        # Track cumulative size including page separators.
        if parts:
            cumulative_length += separator_len + len(page_text)
        else:
            cumulative_length += len(page_text)

        if cumulative_length > MAX_TEXT_SIZE:
            raise TextSizeExceededError(
                f"Extracted text exceeds the maximum of {MAX_TEXT_SIZE} characters."
            )

        parts.append(page_text)

    return PAGE_SEPARATOR.join(parts)


# --- Public API ---


def extract_document(file_obj, filename: str) -> ExtractionResult:
    """Extract text from an uploaded file object.

    Parameters:
        file_obj: A file-like object supporting .read() and .seek() (e.g.,
                  Django's UploadedFile or a storage file handle).
        filename: The original filename, used only to determine the extension
                  and select the extractor. The browser-supplied MIME type is
                  NOT trusted.

    Returns:
        ExtractionResult with extracted_text, extraction_method, text_length,
        and checksum.

    Raises:
        UnsupportedFileTypeError: If the extension is not .pdf, .txt, or .md.
        EncryptedPDFError: If the PDF is encrypted.
        PageLimitExceededError: If the PDF has more than MAX_PAGES pages.
        TextSizeExceededError: If extracted text exceeds MAX_TEXT_SIZE.
        InvalidFileError: If the file cannot be read or parsed.
    """
    ext = _extension_of(filename)

    if ext not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file extension '{ext}'. "
            f"Allowed extensions: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )

    # Reset the file object to the beginning before reading.
    try:
        file_obj.seek(0)
        content = file_obj.read()
    except Exception as exc:
        raise InvalidFileError(
            "The file could not be read."
        ) from exc

    if not isinstance(content, bytes):
        raise InvalidFileError(
            "The file object did not return bytes when read."
        )

    if ext == ".pdf":
        # pypdf can read from a BytesIO stream directly; no temporary file
        # is needed.
        pdf_stream = io.BytesIO(content)
        try:
            text = extract_pdf(pdf_stream)
        finally:
            pdf_stream.close()

        _enforce_text_size(text, "pypdf")
        return ExtractionResult(
            extracted_text=text,
            extraction_method="pypdf",
            text_length=len(text),
            checksum=_checksum(text),
        )

    # TXT or Markdown: decode from the bytes we already read.
    try:
        text = content.decode("utf-8-sig", errors="replace")
    except Exception as exc:
        raise InvalidFileError(
            "The file could not be decoded as text."
        ) from exc

    _enforce_text_size(text, "builtin")
    return ExtractionResult(
        extracted_text=text,
        extraction_method="builtin",
        text_length=len(text),
        checksum=_checksum(text),
    )
