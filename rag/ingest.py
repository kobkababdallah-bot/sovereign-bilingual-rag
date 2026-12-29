"""Document ingestion (PDF via pypdf + plain text) with Arabic quality checks and chunking."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

from rag.arabic import (
    detect_language,
    inspect_arabic_extraction,
    normalize_arabic_for_search,
    repair_arabic_pdf_text,
    strip_regulatory_boilerplate,
)
from rag.models import Chunk, ExtractionQualityReport, PageExtraction

_SUPPORTED_TEXT_EXTS = {".txt", ".md"}
_SUPPORTED_PDF_EXTS = {".pdf"}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 checksum for corpus provenance tracking."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def extract_document_pages(path: Path) -> tuple[list[PageExtraction], list[ExtractionQualityReport]]:
    """Extract pages from a PDF or UTF-8 text/markdown document with Arabic quality checks."""
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    suffix = path.suffix.lower()
    pages: list[PageExtraction] = []
    reports: list[ExtractionQualityReport] = []

    if suffix in _SUPPORTED_PDF_EXTS:
        reader = PdfReader(str(path))
        for idx, pdf_page in enumerate(reader.pages, start=1):
            raw_text = pdf_page.extract_text() or ""
            repaired_text, _ = repair_arabic_pdf_text(raw_text)
            quality = inspect_arabic_extraction(repaired_text, page=idx)
            pages.append(
                PageExtraction(
                    page=idx,
                    text=repaired_text,
                    language=quality.language,
                    quality=quality,
                )
            )
            reports.append(quality)
    elif suffix in _SUPPORTED_TEXT_EXTS:
        raw_text = path.read_text(encoding="utf-8")
        raw_pages = [p.strip() for p in raw_text.split("\f")] if "\f" in raw_text else [raw_text.strip()]
        for idx, page_text in enumerate(raw_pages, start=1):
            quality = inspect_arabic_extraction(page_text, page=idx)
            pages.append(
                PageExtraction(
                    page=idx,
                    text=page_text,
                    language=quality.language,
                    quality=quality,
                )
            )
            reports.append(quality)
    else:
        raise ValueError(f"Unsupported file extension '{suffix}' for {path}")

    return pages, reports


def _split_text_deterministic(text: str, chunk_size: int = 450, overlap: int = 80) -> list[str]:
    """Split text deterministically by paragraphs/words while keeping chunk lengths bounded."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: list[str] = []
    buffer = ""

    def flush_long_text(long_text: str) -> None:
        words = long_text.split()
        current: list[str] = []
        current_len = 0
        for word in words:
            added_len = len(word) + (1 if current else 0)
            if current and current_len + added_len > chunk_size:
                chunk_str = " ".join(current)
                chunks.append(chunk_str)
                # Build overlap tail by characters from trailing words
                overlap_words: list[str] = []
                overlap_len = 0
                for prev in reversed(current):
                    next_len = len(prev) + (1 if overlap_words else 0)
                    if overlap_len + next_len > overlap:
                        break
                    overlap_words.append(prev)
                    overlap_len += next_len
                overlap_words.reverse()
                current = overlap_words + [word]
                current_len = sum(len(w) for w in current) + max(0, len(current) - 1)
            else:
                current.append(word)
                current_len += added_len
        if current:
            chunks.append(" ".join(current))

    for para in paragraphs:
        if len(para) > chunk_size:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            flush_long_text(para)
            continue

        candidate = f"{buffer}\n\n{para}" if buffer else para
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            if buffer:
                chunks.append(buffer)
            buffer = para

    if buffer:
        chunks.append(buffer)

    return chunks


_SECTION_HEADER_RE = re.compile(
    r"^(?:Article\s+\d+|Section\s+\d+|Chapter\s+\d+|Part\s+\d+|Domain\s+\d+|Subdomain\s+[\d\-]+|"
    r"المادة\s+(?:الأولى|الثانية|الثالثة|الرابعة|الخامسة|السادسة|السابعة|الثامنة|التاسعة|العاشرة|\d+)|"
    r"الفصل\s+\S+|الباب\s+\S+|المكون\s+\S+|\d+(?:\.\d+|\-\d+)+\s+\S+)",
    re.IGNORECASE,
)


def _detect_section_heading(text: str, fallback: str = "") -> str:
    """Detect a leading legal article / control / section heading if present."""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _SECTION_HEADER_RE.match(stripped):
            return stripped[:120]
        break
    return fallback


def ingest_document(
    path: Path,
    doc_id: str | None = None,
    chunk_size: int = 450,
    overlap: int = 80,
) -> tuple[list[Chunk], list[ExtractionQualityReport]]:
    """Extract, run Arabic quality checks, and chunk a document with deterministic metadata."""
    resolved_doc_id = doc_id or re.sub(r"[^a-zA-Z0-9_-]+", "_", path.stem).strip("_").lower()
    file_hash = sha256_file(path)
    pages, reports = extract_document_pages(path)

    chunks: list[Chunk] = []
    current_section = ""
    for page_item in pages:
        if not page_item.text:
            continue
        pieces = _split_text_deterministic(page_item.text, chunk_size=chunk_size, overlap=overlap)
        for idx, piece in enumerate(pieces, start=1):
            current_section = _detect_section_heading(piece, fallback=current_section)
            chunk_id = f"{resolved_doc_id}::p{page_item.page}::c{idx}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=resolved_doc_id,
                    page=page_item.page,
                    language=detect_language(piece),
                    source_path=str(path),
                    text=piece,
                    normalized_text=normalize_arabic_for_search(strip_regulatory_boilerplate(piece)),
                    section=current_section,
                    doc_sha256=file_hash,
                )
            )
    return chunks, reports
