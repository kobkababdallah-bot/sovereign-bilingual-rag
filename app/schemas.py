"""Pydantic v2 request and response schemas for the FastAPI service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    store_backend: str
    embedder: str
    generator_backend: str
    indexed_chunks: int


class ExtractionQualitySchema(BaseModel):
    page: int
    language: str
    char_count: int
    arabic_ratio: float
    presentation_form_count: int
    replacement_char_count: int
    isolated_letter_ratio: float
    reversed_token_hits: int
    passed: bool
    warnings: list[str]


class IngestRequest(BaseModel):
    path: str = Field(..., min_length=1, description="Local path to a .pdf, .txt, or .md document")
    doc_id: str | None = Field(default=None, description="Optional stable document identifier")
    chunk_size: int = Field(default=450, ge=100, le=2000)
    overlap: int = Field(default=80, ge=0, le=500)


class IngestResponse(BaseModel):
    doc_id: str
    chunks_indexed: int
    total_indexed_chunks: int
    extraction_reports: list[ExtractionQualitySchema]


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=128)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "dense", "keyword"] = "hybrid"


class CitationSchema(BaseModel):
    chunk_id: str
    doc_id: str
    page: int
    language: str
    quote: str


class RetrievedItemSchema(BaseModel):
    chunk_id: str
    doc_id: str
    page: int
    language: str
    score: float
    dense_score: float
    keyword_score: float
    dense_rank: int | None = None
    keyword_rank: int | None = None


class ChatResponse(BaseModel):
    answer: str
    refused: bool
    refusal_reason: str | None = None
    language: str
    session_id: str = "default"
    citations: list[CitationSchema]
    retrieved: list[RetrievedItemSchema]
    injection_blocked: bool
    pii_redacted_types: list[str]
    invalid_citation_ids_dropped: list[str]
    retrieval_mode: str
    needs_human_review: bool = False
    hitl_reason: str | None = None
    generator_backend: str = "extractive"
    route_trace: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
