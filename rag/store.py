"""Hybrid vector + keyword stores: InMemoryHybridStore and PostgreSQL pgvector adapter."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Protocol

from rag.arabic import tokenize_content_terms, tokenize_for_search
from rag.embeddings import cosine_similarity
from rag.models import Chunk


class HybridStore(Protocol):
    """Storage interface supporting both dense cosine and keyword search."""

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int: ...

    def count(self) -> int: ...

    def search_dense(self, query_embedding: list[float], top_k: int = 10) -> list[tuple[Chunk, float]]: ...

    def search_keyword(self, query_text: str, top_k: int = 10) -> list[tuple[Chunk, float]]: ...


class InMemoryHybridStore:
    """Pure-Python hybrid store using unit-vector cosine similarity and BM25 keyword scoring."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._chunks: dict[str, Chunk] = {}
        self._embeddings: dict[str, list[float]] = {}
        self._doc_tokens: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have identical lengths")
        for chunk, vec in zip(chunks, embeddings):
            self._chunks[chunk.chunk_id] = chunk
            self._embeddings[chunk.chunk_id] = vec
            tokens = tokenize_content_terms(chunk.normalized_text or chunk.text) or tokenize_for_search(
                chunk.normalized_text or chunk.text
            )
            self._doc_tokens[chunk.chunk_id] = Counter(tokens)
            self._doc_lengths[chunk.chunk_id] = len(tokens)
        return len(chunks)

    def count(self) -> int:
        return len(self._chunks)

    def save(self, path: Path, embedder_name: str = "") -> None:
        """Persist chunks and unit-norm vectors to disk for fast local startup."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embedder_name": embedder_name,
            "count": len(self._chunks),
            "items": [
                {
                    "chunk": {
                        "chunk_id": ch.chunk_id,
                        "doc_id": ch.doc_id,
                        "page": ch.page,
                        "language": ch.language,
                        "source_path": ch.source_path,
                        "text": ch.text,
                        "normalized_text": ch.normalized_text,
                        "section": ch.section,
                        "doc_sha256": ch.doc_sha256,
                    },
                    "embedding": self._embeddings[cid],
                }
                for cid, ch in self._chunks.items()
            ],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> tuple["InMemoryHybridStore", str]:
        """Load persisted chunks and vectors from disk."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        store = cls()
        chunks: list[Chunk] = []
        vectors: list[list[float]] = []
        for entry in payload["items"]:
            c = entry["chunk"]
            chunks.append(
                Chunk(
                    chunk_id=c["chunk_id"],
                    doc_id=c["doc_id"],
                    page=int(c["page"]),
                    language=c["language"],
                    source_path=c["source_path"],
                    text=c["text"],
                    normalized_text=c["normalized_text"],
                    section=c.get("section", ""),
                    doc_sha256=c.get("doc_sha256", ""),
                )
            )
            vectors.append([float(v) for v in entry["embedding"]])
        store.upsert(chunks, vectors)
        return store, str(payload.get("embedder_name", ""))

    def search_dense(self, query_embedding: list[float], top_k: int = 10) -> list[tuple[Chunk, float]]:
        if not self._chunks:
            return []
        scored: list[tuple[Chunk, float]] = []
        for chunk_id, chunk in self._chunks.items():
            sim = cosine_similarity(query_embedding, self._embeddings[chunk_id])
            scored.append((chunk, sim))
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[:top_k]

    def search_keyword(self, query_text: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        if not self._chunks:
            return []
        query_terms = tokenize_content_terms(query_text)
        if not query_terms:
            return []

        n_docs = len(self._chunks)
        avgdl = sum(self._doc_lengths.values()) / max(1, n_docs)

        # Document frequency for query terms
        df: dict[str, int] = {}
        for term in set(query_terms):
            df[term] = sum(1 for counts in self._doc_tokens.values() if counts[term] > 0)

        scored: list[tuple[Chunk, float]] = []
        for chunk_id, chunk in self._chunks.items():
            tf_map = self._doc_tokens[chunk_id]
            dl = self._doc_lengths[chunk_id]
            score = 0.0
            for term in query_terms:
                tf = tf_map[term]
                if tf == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = tf + self._k1 * (1.0 - self._b + self._b * (dl / max(avgdl, 1e-9)))
                score += idf * ((tf * (self._k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((chunk, score))

        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[:top_k]


class PgVectorStore:
    """PostgreSQL + pgvector adapter for persistent sovereign storage.

    Requires `psycopg` and a running PostgreSQL instance with the `vector` extension
    (provisioned via `docker-compose.yml`).
    """

    def __init__(self, dsn: str, embedding_dim: int = 384) -> None:
        self._dsn = dsn
        self._dim = embedding_dim

    def _connect(self):
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError("psycopg is required for PgVectorStore.") from exc
        return psycopg.connect(self._dsn)

    def ensure_schema(self) -> None:
        ddl = f"""
        CREATE EXTENSION IF NOT EXISTS vector;
        CREATE TABLE IF NOT EXISTS rag_chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            page INTEGER NOT NULL,
            language TEXT NOT NULL,
            source_path TEXT NOT NULL,
            doc_sha256 TEXT NOT NULL DEFAULT '',
            text TEXT NOT NULL,
            normalized_text TEXT NOT NULL,
            embedding vector({self._dim}) NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_rag_chunks_fts
            ON rag_chunks USING GIN (to_tsvector('simple', normalized_text));
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)
            conn.commit()

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have identical lengths")
        sql = """
        INSERT INTO rag_chunks (
            chunk_id, doc_id, page, language, source_path, doc_sha256,
            text, normalized_text, embedding
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
        ON CONFLICT (chunk_id) DO UPDATE SET
            doc_id = EXCLUDED.doc_id,
            page = EXCLUDED.page,
            language = EXCLUDED.language,
            source_path = EXCLUDED.source_path,
            doc_sha256 = EXCLUDED.doc_sha256,
            text = EXCLUDED.text,
            normalized_text = EXCLUDED.normalized_text,
            embedding = EXCLUDED.embedding;
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                for chunk, vec in zip(chunks, embeddings):
                    vec_literal = "[" + ",".join(f"{v:.8f}" for v in vec) + "]"
                    cur.execute(
                        sql,
                        (
                            chunk.chunk_id,
                            chunk.doc_id,
                            chunk.page,
                            chunk.language,
                            chunk.source_path,
                            chunk.doc_sha256,
                            chunk.text,
                            chunk.normalized_text,
                            vec_literal,
                        ),
                    )
            conn.commit()
        return len(chunks)

    def count(self) -> int:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM rag_chunks;")
                row = cur.fetchone()
                return int(row[0]) if row else 0

    def search_dense(self, query_embedding: list[float], top_k: int = 10) -> list[tuple[Chunk, float]]:
        vec_literal = "[" + ",".join(f"{v:.8f}" for v in query_embedding) + "]"
        sql = """
        SELECT chunk_id, doc_id, page, language, source_path, doc_sha256,
               text, normalized_text, 1 - (embedding <=> %s::vector) AS similarity
        FROM rag_chunks
        ORDER BY embedding <=> %s::vector ASC
        LIMIT %s;
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (vec_literal, vec_literal, top_k))
                rows = cur.fetchall()
        return [
            (
                Chunk(
                    chunk_id=r[0],
                    doc_id=r[1],
                    page=int(r[2]),
                    language=r[3],
                    source_path=r[4],
                    doc_sha256=r[5],
                    text=r[6],
                    normalized_text=r[7],
                ),
                float(r[8]),
            )
            for r in rows
        ]

    def search_keyword(self, query_text: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        tokens = tokenize_content_terms(query_text)
        if not tokens:
            return []
        ts_query = " | ".join(tokens)
        sql = """
        SELECT chunk_id, doc_id, page, language, source_path, doc_sha256,
               text, normalized_text,
               ts_rank_cd(to_tsvector('simple', normalized_text), to_tsquery('simple', %s)) AS rank
        FROM rag_chunks
        WHERE to_tsvector('simple', normalized_text) @@ to_tsquery('simple', %s)
        ORDER BY rank DESC
        LIMIT %s;
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (ts_query, ts_query, top_k))
                rows = cur.fetchall()
        return [
            (
                Chunk(
                    chunk_id=r[0],
                    doc_id=r[1],
                    page=int(r[2]),
                    language=r[3],
                    source_path=r[4],
                    doc_sha256=r[5],
                    text=r[6],
                    normalized_text=r[7],
                ),
                float(r[8]),
            )
            for r in rows
        ]
