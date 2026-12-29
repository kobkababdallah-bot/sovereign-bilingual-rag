"""Hybrid dense + keyword retrieval using weighted Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from typing import Literal

from rag.arabic import detect_language
from rag.embeddings import Embedder
from rag.models import Chunk, RetrievedItem
from rag.store import HybridStore

RetrievalMode = Literal["hybrid", "dense", "keyword"]


def reciprocal_rank_fusion(
    dense_results: list[tuple[Chunk, float]],
    keyword_results: list[tuple[Chunk, float]],
    rrf_k: int = 60,
    top_k: int = 5,
    dense_weight: float = 1.0,
    keyword_weight: float = 1.0,
) -> list[RetrievedItem]:
    """Fuse dense and keyword ranked lists via weighted Reciprocal Rank Fusion."""
    chunks_by_id: dict[str, Chunk] = {}
    rrf_scores: dict[str, float] = {}
    dense_scores: dict[str, float] = {}
    keyword_scores: dict[str, float] = {}
    dense_ranks: dict[str, int] = {}
    keyword_ranks: dict[str, int] = {}

    for rank, (chunk, score) in enumerate(dense_results, start=1):
        chunks_by_id[chunk.chunk_id] = chunk
        dense_scores[chunk.chunk_id] = score
        dense_ranks[chunk.chunk_id] = rank
        rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (
            dense_weight / (rrf_k + rank)
        )

    for rank, (chunk, score) in enumerate(keyword_results, start=1):
        chunks_by_id[chunk.chunk_id] = chunk
        keyword_scores[chunk.chunk_id] = score
        keyword_ranks[chunk.chunk_id] = rank
        rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (
            keyword_weight / (rrf_k + rank)
        )

    fused = [
        RetrievedItem(
            chunk=chunks_by_id[cid],
            score=rrf_scores[cid],
            dense_score=dense_scores.get(cid, 0.0),
            keyword_score=keyword_scores.get(cid, 0.0),
            dense_rank=dense_ranks.get(cid),
            keyword_rank=keyword_ranks.get(cid),
        )
        for cid in chunks_by_id
    ]
    fused.sort(key=lambda item: (-item.score, -item.dense_score, item.chunk.chunk_id))
    return fused[:top_k]


class HybridRetriever:
    """Supports dense-only, keyword-only, and weighted/language-aware hybrid RRF retrieval."""

    def __init__(
        self,
        store: HybridStore,
        embedder: Embedder,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        keyword_weight: float = 1.0,
        arabic_dense_weight: float | None = None,
        arabic_keyword_weight: float | None = None,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.keyword_weight = keyword_weight
        self.arabic_dense_weight = arabic_dense_weight
        self.arabic_keyword_weight = arabic_keyword_weight

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        candidate_k: int = 25,
    ) -> list[RetrievedItem]:
        if mode not in ("hybrid", "dense", "keyword"):
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        pool_k = max(candidate_k, top_k)

        if mode == "dense":
            q_vec = self._embedder.embed_query(query)
            dense = self._store.search_dense(q_vec, top_k=top_k)
            return [
                RetrievedItem(
                    chunk=chunk,
                    score=score,
                    dense_score=score,
                    keyword_score=0.0,
                    dense_rank=rank,
                    keyword_rank=None,
                )
                for rank, (chunk, score) in enumerate(dense, start=1)
            ]

        if mode == "keyword":
            kw = self._store.search_keyword(query, top_k=top_k)
            return [
                RetrievedItem(
                    chunk=chunk,
                    score=score,
                    dense_score=0.0,
                    keyword_score=score,
                    dense_rank=None,
                    keyword_rank=rank,
                )
                for rank, (chunk, score) in enumerate(kw, start=1)
            ]

        q_vec = self._embedder.embed_query(query)
        dense = self._store.search_dense(q_vec, top_k=pool_k)
        kw = self._store.search_keyword(query, top_k=pool_k)

        lang = detect_language(query)
        dw = self.dense_weight
        kw_w = self.keyword_weight
        if lang == "ar" and self.arabic_dense_weight is not None and self.arabic_keyword_weight is not None:
            dw = self.arabic_dense_weight
            kw_w = self.arabic_keyword_weight

        return reciprocal_rank_fusion(
            dense,
            kw,
            rrf_k=self._rrf_k,
            top_k=top_k,
            dense_weight=dw,
            keyword_weight=kw_w,
        )
