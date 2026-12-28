from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException

from app.schemas import (
    ChatRequest,
    ChatResponse,
    CitationSchema,
    ExtractionQualitySchema,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    RetrievedItemSchema,
)
from rag.embeddings import LocalHashEmbedder
from rag.pipeline import SovereignRAGPipeline
from rag.store import InMemoryHybridStore, PgVectorStore


def _build_default_pipeline() -> SovereignRAGPipeline:
    embedder = LocalHashEmbedder(dim=384)
    dsn = os.getenv("DATABASE_URL")
    if dsn:
        store = PgVectorStore(dsn=dsn, embedding_dim=embedder.dim)
        store.ensure_schema()
        return SovereignRAGPipeline(store=store, embedder=embedder)
    return SovereignRAGPipeline(store=InMemoryHybridStore(), embedder=embedder)


def create_app(pipeline: SovereignRAGPipeline | None = None) -> FastAPI:
    """Create configured FastAPI app with an injected or default local RAG pipeline."""
    rag_pipeline = pipeline or _build_default_pipeline()
    app = FastAPI(
        title="Sovereign Bilingual RAG API",
        version="0.1.0",
        description="Local-first Arabic/English hybrid RAG service with structured citations, refusal gate, and guardrails.",
    )
    app.state.pipeline = rag_pipeline

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        pipe: SovereignRAGPipeline = app.state.pipeline
        return HealthResponse(
            status="ok",
            store_backend=type(pipe.store).__name__,
            embedder=pipe.embedder.name,
            indexed_chunks=pipe.store.count(),
        )

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(payload: IngestRequest) -> IngestResponse:
        pipe: SovereignRAGPipeline = app.state.pipeline
        file_path = Path(payload.path)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail=f"File not found: {payload.path}")
        if payload.overlap >= payload.chunk_size:
            raise HTTPException(status_code=400, detail="overlap must be smaller than chunk_size")
        try:
            chunks_indexed, reports = pipe.ingest_path(
                path=file_path,
                doc_id=payload.doc_id,
                chunk_size=payload.chunk_size,
                overlap=payload.overlap,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resolved_id = payload.doc_id or file_path.stem.lower()
        return IngestResponse(
            doc_id=resolved_id,
            chunks_indexed=chunks_indexed,
            total_indexed_chunks=pipe.store.count(),
            extraction_reports=[
                ExtractionQualitySchema(
                    page=r.page,
                    language=r.language,
                    char_count=r.char_count,
                    arabic_ratio=r.arabic_ratio,
                    presentation_form_count=r.presentation_form_count,
                    replacement_char_count=r.replacement_char_count,
                    isolated_letter_ratio=r.isolated_letter_ratio,
                    reversed_token_hits=r.reversed_token_hits,
                    passed=r.passed,
                    warnings=list(r.warnings),
                )
                for r in reports
            ],
        )

    @app.post("/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest) -> ChatResponse:
        pipe: SovereignRAGPipeline = app.state.pipeline
        result = pipe.answer(query=payload.query, top_k=payload.top_k, mode=payload.mode)
        return ChatResponse(
            answer=result.answer,
            refused=result.refused,
            refusal_reason=result.refusal_reason,
            language=result.language,
            citations=[
                CitationSchema(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    page=c.page,
                    language=c.language,
                    quote=c.quote,
                )
                for c in result.citations
            ],
            retrieved=[
                RetrievedItemSchema(
                    chunk_id=r.chunk.chunk_id,
                    doc_id=r.chunk.doc_id,
                    page=r.chunk.page,
                    language=r.chunk.language,
                    score=round(r.score, 6),
                    dense_score=round(r.dense_score, 6),
                    keyword_score=round(r.keyword_score, 6),
                    dense_rank=r.dense_rank,
                    keyword_rank=r.keyword_rank,
                )
                for r in result.retrieved
            ],
            injection_blocked=result.injection_blocked,
            pii_redacted_types=list(result.pii_redacted_types),
            invalid_citation_ids_dropped=list(result.invalid_citation_ids_dropped),
            retrieval_mode=result.retrieval_mode,
        )

    return app


app = create_app()
