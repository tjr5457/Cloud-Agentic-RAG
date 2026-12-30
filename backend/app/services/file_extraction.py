"""Text extraction for uploaded knowledge-base documents."""

from __future__ import annotations

import codecs
import io
import logging
import re
import zipfile
from pathlib import Path
from typing import List, Tuple
from xml.etree import ElementTree

from pypdf import PdfReader

from app.core.exceptions import IngestionError

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".doc", ".docx", ".txt", ".md", ".pdf"})
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_EXTRACTED_TEXT_CHARS = 1_000_000
MAX_DOCX_ENTRIES = 2_000
MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_DOCX_XML_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_PDF_PAGES = 500

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_LEGACY_UTF16_RUN = re.compile(rb"(?:[\x09\x0a\x0d\x20-\x7e]\x00){4,}")
_LEGACY_ASCII_RUN = re.compile(rb"[\x09\x0a\x0d\x20-\x7e]{6,}")


def sanitize_filename(filename: str) -> str:
    """Return a safe base filename without path components."""
    raw = (filename or "").replace("\\", "/").strip()
    name = Path(raw).name.strip() or "upload.txt"
    return name[:255]


def _text_limit_error(filename: str) -> IngestionError:
    return IngestionError(
        f"Extracted text from '{filename}' exceeds the "
        f"{MAX_EXTRACTED_TEXT_CHARS:,} character limit."
    )


def _ensure_text_limit(text: str, filename: str) -> None:
    if len(text) > MAX_EXTRACTED_TEXT_CHARS:
        raise _text_limit_error(filename)


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):g} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:g} KB"
    return f"{num_bytes} bytes"


def extract_text_from_file(filename: str, data: bytes) -> str:
    """Extract readable text from a supported upload, raising IngestionError."""
    safe_name = sanitize_filename(filename)
    suffix = Path(safe_name).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise IngestionError(
            f"Unsupported file type '{suffix or 'unknown'}' for '{safe_name}'. "
            f"Supported types: {supported}."
        )
    if not data:
        raise IngestionError(f"Uploaded file '{safe_name}' is empty.")
    if len(data) > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
        raise IngestionError(f"Uploaded file '{safe_name}' exceeds the {max_mb} MB limit.")

    if suffix in {".txt", ".md"}:
        text = _decode_plain_text(data)
    elif suffix == ".pdf":
        text = _extract_pdf(data, safe_name)
    elif suffix == ".docx":
        text = _extract_docx(data, safe_name)
    else:  # .doc
        # Some ".doc" files are actually OOXML packages; handle those first.
        if data[:2] == b"PK":
            text = _extract_docx(data, safe_name)
        else:
            text = _extract_legacy_doc(data, safe_name)

    _ensure_text_limit(text, safe_name)
    cleaned = _clean_text(text)
    _ensure_text_limit(cleaned, safe_name)
    if len(cleaned) < 10:
        raise IngestionError(
            f"Could not extract enough readable text from '{safe_name}'. "
            "If this is a scanned PDF or legacy .doc, save it as .docx or a text-based PDF."
        )
    return cleaned


def _decode_plain_text(data: bytes) -> str:
    if data.startswith(codecs.BOM_UTF8):
        return data.decode("utf-8-sig", errors="replace")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            return data.decode("cp1252")
        except UnicodeDecodeError:
            return data.decode("latin-1", errors="replace")


def _extract_pdf(data: bytes, filename: str) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise IngestionError(
                    f"PDF '{filename}' is password-protected and cannot be read."
                ) from exc
        if len(reader.pages) > MAX_PDF_PAGES:
            raise IngestionError(
                f"PDF '{filename}' exceeds the {MAX_PDF_PAGES}-page limit."
            )
        pages: List[str] = []
        total_chars = 0
        for page in reader.pages:
            try:
                page_text = page.extract_text() or ""
            except Exception as exc:  # pragma: no cover - malformed page content
                logger.warning("Failed to extract a page from PDF '%s': %s", filename, exc)
                page_text = ""
            if not page_text.strip():
                continue
            if total_chars + len(page_text) > MAX_EXTRACTED_TEXT_CHARS:
                raise _text_limit_error(filename)
            pages.append(page_text)
            total_chars += len(page_text)
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError(f"Failed to read PDF '{filename}': {exc}") from exc

    if not pages:
        raise IngestionError(
            f"No extractable text found in PDF '{filename}'. Scanned/image PDFs need OCR."
        )
    return "\n\n".join(pages)


def _collect_docx_element(element: ElementTree.Element, filename: str) -> str:
    parts: List[str] = []
    total_chars = 0

    def append_text(value: str) -> None:
        nonlocal total_chars
        if not value:
            return
        total_chars += len(value)
        if total_chars > MAX_EXTRACTED_TEXT_CHARS:
            raise _text_limit_error(filename)
        parts.append(value)

    stack: List[Tuple[str, object]] = [("node", element)]
    while stack:
        kind, payload = stack.pop()
        if kind == "literal":
            append_text(str(payload))
            continue

        node = payload
        children = list(node)  # type: ignore[arg-type]
        for child in reversed(children):
            tag = child.tag
            if tag == f"{_W_NS}t":
                stack.append(("literal", child.text or ""))
            elif tag == f"{_W_NS}tab":
                stack.append(("literal", "\t"))
            elif tag in {f"{_W_NS}br", f"{_W_NS}cr"}:
                stack.append(("literal", "\n"))
            elif tag == f"{_W_NS}p":
                stack.append(("literal", "\n"))
                stack.append(("node", child))
            elif tag == f"{_W_NS}tc":
                stack.append(("literal", "\t"))
                stack.append(("node", child))
            elif tag == f"{_W_NS}tr":
                stack.append(("literal", "\n"))
                stack.append(("node", child))
            else:
                stack.append(("node", child))
    return "".join(parts)


def _extract_docx(data: bytes, filename: str) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_DOCX_ENTRIES:
                raise IngestionError(
                    f"DOCX '{filename}' contains too many archive entries "
                    f"(limit: {MAX_DOCX_ENTRIES})."
                )
            total_uncompressed = sum(max(0, entry.file_size) for entry in entries)
            if total_uncompressed > MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES:
                raise IngestionError(
                    f"DOCX '{filename}' exceeds the "
                    f"{_format_size(MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES)} "
                    "uncompressed archive limit."
                )
            entry = archive.getinfo("word/document.xml")
            if entry.file_size > MAX_DOCX_XML_BYTES:
                raise IngestionError(
                    f"DOCX '{filename}' document XML exceeds the "
                    f"{_format_size(MAX_DOCX_XML_BYTES)} decompression limit."
                )
            with archive.open(entry) as document_xml:
                xml_bytes = document_xml.read(MAX_DOCX_XML_BYTES + 1)
            if len(xml_bytes) > MAX_DOCX_XML_BYTES:
                raise IngestionError(
                    f"DOCX '{filename}' document XML exceeds the "
                    f"{_format_size(MAX_DOCX_XML_BYTES)} decompression limit."
                )
    except IngestionError:
        raise
    except (
        zipfile.BadZipFile,
        KeyError,
        RuntimeError,
        OSError,
        NotImplementedError,
    ) as exc:
        raise IngestionError(
            f"'{filename}' is not a valid DOCX document. "
            "If it is a legacy .doc file, save it as .docx or PDF."
        ) from exc

    try:
        root = ElementTree.fromstring(xml_bytes)
    except ElementTree.ParseError as exc:
        raise IngestionError(f"Failed to parse DOCX document '{filename}': {exc}") from exc

    body = root.find(f"{_W_NS}body")
    target = body if body is not None else root
    return _collect_docx_element(target, filename)


def _extract_legacy_doc(data: bytes, filename: str) -> str:
    """Best-effort text extraction for legacy binary .doc files.

    Word 97-2003 stores text in UTF-16LE/cp1252 runs inside an OLE container.
    This does not parse the piece table, but it recovers readable runs for
    ordinary text documents without requiring native Office tooling.
    """
    chunks: List[str] = []
    seen = set()
    total_chars = 0

    def append_unique(text: str, min_length: int) -> None:
        nonlocal total_chars
        if len(text) < min_length or text in seen:
            return
        total_chars += len(text) + 1
        if total_chars > MAX_EXTRACTED_TEXT_CHARS:
            raise _text_limit_error(filename)
        seen.add(text)
        chunks.append(text)

    for match in _LEGACY_UTF16_RUN.finditer(data):
        append_unique(
            match.group(0).decode("utf-16-le", errors="ignore").strip(), 4
        )

    for match in _LEGACY_ASCII_RUN.finditer(data):
        append_unique(
            match.group(0).decode("latin-1", errors="ignore").strip(), 6
        )

    combined = "\n".join(chunks).strip()
    if len(combined) < 10:
        raise IngestionError(
            f"Could not extract readable text from legacy .doc file '{filename}'. "
            "Please save it as .docx or PDF and upload again."
        )
    return combined


def _clean_text(text: str) -> str:
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+\n", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()
