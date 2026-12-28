"""End-to-end grounded sovereign RAG pipeline with refusal gate and citations."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

from rag.arabic import detect_language, tokenize_content_terms
from rag.citations import validate_and_build_citations
from rag.embeddings import Embedder, LocalHashEmbedder
from rag.guardrails import inspect_model_output, inspect_user_input
from rag.ingest import ingest_document
from rag.models import ExtractionQualityReport, RagResult, RetrievedItem
from rag.retrieval import HybridRetriever, RetrievalMode
from rag.store import HybridStore, InMemoryHybridStore

_AR_REFUSAL_INSUFFICIENT = (
    "لا تتوفر أدلة كافية في المستندات المفهرسة للإجابة على هذا السؤال بدقة."
)
_EN_REFUSAL_INSUFFICIENT = (
    "Insufficient grounded evidence in the indexed corpus to answer this question reliably."
)
_AR_REFUSAL_INJECTION = (
    "تم رفض الطلب بسبب رصد محاولة حقن تعليمات غير مصرح بها (Prompt Injection)."
)
_EN_REFUSAL_INJECTION = (
    "Request refused: potential prompt-injection or instruction-override attempt detected."
)

class AnswerSynthesizer(Protocol):
    """Pluggable local answer generator (extractive default; local LLM optional later)."""

    def synthesize(self, query: str, retrieved: list[RetrievedItem], language: str) -> tuple[str, list[str]]: ...


class ExtractiveGroundedSynthesizer:
    """Zero-external-API extractive synthesizer that quotes strictly from retrieved chunks."""

    def synthesize(self, query: str, retrieved: list[RetrievedItem], language: str) -> tuple[str, list[str]]:
        top_items = retrieved[:2]
        cited_ids = [item.chunk.chunk_id for item in top_items]
        query_terms = set(tokenize_content_terms(query))

        selected_lines: list[str] = []
        for item in top_items:
            sentences = [
                s.strip()
                for s in re.split(r"(?<!\b\d)(?<=[.!؟])\s+|\n+", item.chunk.text.strip())
                if s.strip()
            ]
            best_sentence = sentences[0] if sentences else item.chunk.text.strip()
            if query_terms and sentences:
                best_sentence = max(
                    sentences,
                    key=lambda s: len(query_terms.intersection(tokenize_content_terms(s))),
                )
            selected_lines.append(f"[{item.chunk.chunk_id}] {best_sentence}")

        answer = " ".join(selected_lines)
        return answer, cited_ids


class SovereignRAGPipeline:
    """Local-first bilingual RAG pipeline with guardrails, hybrid RRF, citations, and refusal."""

    def __init__(
        self,
        store: HybridStore | None = None,
        embedder: Embedder | None = None,
        synthesizer: AnswerSynthesizer | None = None,
        min_dense_score: float = 0.20,
        min_keyword_score: float = 0.40,
        rrf_k: int = 60,
    ) -> None:
        self.embedder: Embedder = embedder or LocalHashEmbedder(dim=384)
        self.store: HybridStore = store or InMemoryHybridStore()
        self.retriever = HybridRetriever(self.store, self.embedder, rrf_k=rrf_k)
        self.synthesizer: AnswerSynthesizer = synthesizer or ExtractiveGroundedSynthesizer()
        self.min_dense_score = min_dense_score
        self.min_keyword_score = min_keyword_score

    def ingest_path(
        self,
        path: Path,
        doc_id: str | None = None,
        chunk_size: int = 450,
        overlap: int = 80,
    ) -> tuple[int, list[ExtractionQualityReport]]:
        chunks, reports = ingest_document(path, doc_id=doc_id, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            return 0, reports
        vectors = self.embedder.embed([c.normalized_text or c.text for c in chunks])
        inserted = self.store.upsert(chunks, vectors)
        return inserted, reports

    def _has_sufficient_evidence(self, query: str, retrieved: list[RetrievedItem]) -> bool:
        if not retrieved:
            return False
        top = retrieved[0]
        q_terms = set(tokenize_content_terms(query))
        if not q_terms:
            return False

        top_terms = set(tokenize_content_terms(top.chunk.normalized_text))
        overlap_count = len(q_terms.intersection(top_terms))
        overlap_ratio = overlap_count / len(q_terms)

        if top.keyword_score >= self.min_keyword_score and overlap_count >= 1 and (
            overlap_ratio >= 0.20 or overlap_count >= 2
        ):
            return True
        if top.dense_score >= self.min_dense_score and (overlap_ratio >= 0.25 or overlap_count >= 2):
            return True
        # High neural semantic similarity (e.g., cross-lingual neural embeddings without lexical overlap)
        if top.dense_score >= 0.55:
            return True
        return False

    def answer(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
    ) -> RagResult:
        lang = detect_language(query)
        is_arabic = lang == "ar"

        input_check = inspect_user_input(query)
        if input_check.blocked:
            return RagResult(
                answer=_AR_REFUSAL_INJECTION if is_arabic else _EN_REFUSAL_INJECTION,
                refused=True,
                refusal_reason=input_check.reason,
                language=lang,
                injection_blocked=True,
                pii_redacted_types=input_check.pii_types,
                retrieval_mode=mode,
            )

        safe_query = input_check.sanitized_text
        retrieved = self.retriever.retrieve(safe_query, top_k=top_k, mode=mode)

        if not self._has_sufficient_evidence(safe_query, retrieved):
            return RagResult(
                answer=_AR_REFUSAL_INSUFFICIENT if is_arabic else _EN_REFUSAL_INSUFFICIENT,
                refused=True,
                refusal_reason="insufficient_evidence",
                language=lang,
                retrieved=tuple(retrieved),
                pii_redacted_types=input_check.pii_types,
                retrieval_mode=mode,
            )

        raw_answer, raw_cited_ids = self.synthesizer.synthesize(safe_query, retrieved, lang)
        valid_citations, dropped_ids = validate_and_build_citations(raw_cited_ids, retrieved)

        if not valid_citations:
            return RagResult(
                answer=_AR_REFUSAL_INSUFFICIENT if is_arabic else _EN_REFUSAL_INSUFFICIENT,
                refused=True,
                refusal_reason="no_valid_citations",
                language=lang,
                retrieved=tuple(retrieved),
                pii_redacted_types=input_check.pii_types,
                invalid_citation_ids_dropped=dropped_ids,
                retrieval_mode=mode,
            )

        output_check = inspect_model_output(raw_answer)
        all_pii = tuple(dict.fromkeys(input_check.pii_types + output_check.pii_types))

        return RagResult(
            answer=output_check.sanitized_text,
            refused=False,
            refusal_reason=None,
            language=lang,
            citations=valid_citations,
            retrieved=tuple(retrieved),
            injection_blocked=False,
            pii_redacted_types=all_pii,
            invalid_citation_ids_dropped=dropped_ids,
            retrieval_mode=mode,
        )
