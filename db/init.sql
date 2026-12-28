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
    embedding vector(384) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_hnsw
    ON rag_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_fts
    ON rag_chunks USING GIN (to_tsvector('simple', normalized_text));
