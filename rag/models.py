"""Core domain data structures for the sovereign bilingual RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ExtractionQualityReport:
    """Quality diagnostics for a single extracted document page."""

    page: int
    language: str
    char_count: int
    arabic_ratio: float
    presentation_form_count: int
    replacement_char_count: int
    isolated_letter_ratio: float
    reversed_token_hits: int
    passed: bool
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class PageExtraction:
    """Raw extracted text for a single document page plus quality diagnostics."""

    page: int
    text: str
    language: str
    quality: ExtractionQualityReport


@dataclass(frozen=True)
class Chunk:
    """Deterministic text chunk carrying provenance and search-normalized text."""

    chunk_id: str
    doc_id: str
    page: int
    language: str
    source_path: str
    text: str
    normalized_text: str
    section: str = ""
    doc_sha256: str = ""


@dataclass(frozen=True)
class RetrievedItem:
    """Retrieved chunk with dense, keyword, and fused RRF scoring telemetry."""

    chunk: Chunk
    score: float
    dense_score: float = 0.0
    keyword_score: float = 0.0
    dense_rank: int | None = None
    keyword_rank: int | None = None


@dataclass(frozen=True)
class CitationRecord:
    """Validated structured citation tied strictly to a retrieved chunk."""

    chunk_id: str
    doc_id: str
    page: int
    language: str
    quote: str


@dataclass(frozen=True)
class GuardrailDecision:
    """Result of input/output injection and PII inspection."""

    blocked: bool
    reason: str | None = None
    injection_detected: bool = False
    pii_types: tuple[str, ...] = ()
    sanitized_text: str = ""


@dataclass(frozen=True)
class RagResult:
    """End-to-end grounded RAG response."""

    answer: str
    refused: bool
    refusal_reason: str | None
    language: str
    citations: tuple[CitationRecord, ...] = ()
    retrieved: tuple[RetrievedItem, ...] = ()
    injection_blocked: bool = False
    pii_redacted_types: tuple[str, ...] = ()
    invalid_citation_ids_dropped: tuple[str, ...] = ()
    retrieval_mode: str = "hybrid"
    metadata: dict[str, object] = field(default_factory=dict)
