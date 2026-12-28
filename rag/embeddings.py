"""Pluggable local embedding backends with strict L2 unit normalization and model prefixes."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
from dataclasses import dataclass
from typing import Protocol

from rag.arabic import normalize_arabic_for_search, tokenize_for_search


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a supported local HuggingFace embedding model."""

    alias: str
    model_name: str
    dim: int
    query_prefix: str
    passage_prefix: str
    license: str
    approx_size_mb: int


MODEL_SPECS: dict[str, ModelSpec] = {
    "bge-small-en": ModelSpec(
        alias="bge-small-en",
        model_name="BAAI/bge-small-en-v1.5",
        dim=384,
        query_prefix="Represent this sentence for searching relevant passages: ",
        passage_prefix="",
        license="MIT",
        approx_size_mb=133,
    ),
    "e5-small": ModelSpec(
        alias="e5-small",
        model_name="intfloat/multilingual-e5-small",
        dim=384,
        query_prefix="query: ",
        passage_prefix="passage: ",
        license="MIT",
        approx_size_mb=471,
    ),
    "bge-m3": ModelSpec(
        alias="bge-m3",
        model_name="BAAI/bge-m3",
        dim=1024,
        query_prefix="",
        passage_prefix="",
        license="MIT",
        approx_size_mb=2270,
    ),
}

_SPECS_BY_HF_NAME: dict[str, ModelSpec] = {spec.model_name: spec for spec in MODEL_SPECS.values()}

DEFAULT_EMBEDDER_SPEC = "e5-small"


class Embedder(Protocol):
    """Protocol for local, provider-agnostic embedding models."""

    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def l2_normalize(vector: list[float]) -> list[float]:
    """Normalize a vector to unit L2 norm (1.0 when non-zero)."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return [0.0] * len(vector)
    return [v / norm for v in vector]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector dimension mismatch: {len(vec_a)} != {len(vec_b)}")
    denom = math.sqrt(sum(a * a for a in vec_a)) * math.sqrt(sum(b * b for b in vec_b))
    if denom == 0.0:
        return 0.0
    return sum(a * b for a, b in zip(vec_a, vec_b)) / denom


class LocalHashEmbedder:
    """Zero-dependency deterministic bilingual embedder for fast offline tests and baselines.

    Uses signed hashing over normalized word tokens and character 3-5-grams, then
    L2-normalizes every vector to unit length.
    """

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim

    @property
    def name(self) -> str:
        return f"local-hash-ngram-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _features(self, text: str) -> list[tuple[str, float]]:
        normalized = normalize_arabic_for_search(text)
        tokens = tokenize_for_search(normalized)
        feats: list[tuple[str, float]] = [(f"w:{tok}", 2.0) for tok in tokens]
        for tok in tokens:
            padded = f"<{tok}>"
            for n in (3, 4, 5):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        feats.append((f"c{n}:{padded[i:i + n]}", 1.0))
        return feats

    def embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for feat, weight in self._features(text):
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self._dim
            sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
            vec[idx] += sign * weight
        return l2_normalize(vec)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embed_one(text)


class SentenceTransformerEmbedder:
    """Lazy-loaded local sentence-transformers wrapper with model-specific query/passage prefixes."""

    def __init__(
        self,
        model_name: str,
        device: str = "cpu",
        query_prefix: str | None = None,
        passage_prefix: str | None = None,
        batch_size: int = 16,
    ) -> None:
        spec = MODEL_SPECS.get(model_name) or _SPECS_BY_HF_NAME.get(model_name)
        self._model_name = spec.model_name if spec else model_name
        self._device = device
        self._query_prefix = (
            query_prefix if query_prefix is not None else (spec.query_prefix if spec else "")
        )
        self._passage_prefix = (
            passage_prefix if passage_prefix is not None else (spec.passage_prefix if spec else "")
        )
        self._batch_size = batch_size
        self._model = None
        self._dim: int | None = spec.dim if spec else None

    @property
    def name(self) -> str:
        return self._model_name

    @property
    def query_prefix(self) -> str:
        return self._query_prefix

    @property
    def passage_prefix(self) -> str:
        return self._passage_prefix

    @property
    def dim(self) -> int:
        if self._dim is not None:
            return self._dim
        self._ensure_loaded()
        assert self._dim is not None
        return self._dim

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Install optional ML dependencies "
                "(see requirements-ml.txt) before using neural embedding models."
            ) from exc
        self._model = SentenceTransformer(self._model_name, device=self._device)
        dim_fn = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension"
        )
        self._dim = int(dim_fn())

    def _encode(self, texts: list[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []
        self._ensure_loaded()
        assert self._model is not None
        prefixed = [f"{prefix}{t}" for t in texts] if prefix else texts
        vectors = self._model.encode(
            prefixed,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [l2_normalize([float(x) for x in row]) for row in vectors]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.embed_passages(texts)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, self._passage_prefix)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], self._query_prefix)[0]


def create_embedder(spec: str = DEFAULT_EMBEDDER_SPEC, device: str = "cpu") -> Embedder:
    """Factory resolving 'hash', a known alias ('bge-small-en', 'e5-small', 'bge-m3'), or HF ID."""
    key = spec.strip()
    if key.lower() in {"hash", "local-hash", "local-hash-ngram-384"}:
        return LocalHashEmbedder(dim=384)
    return SentenceTransformerEmbedder(model_name=key, device=device)


def get_default_embedder(device: str = "cpu") -> Embedder:
    """Return the benchmarked default embedder (RAG_EMBEDDER env override; hash fallback if ML deps absent)."""
    spec = os.getenv("RAG_EMBEDDER", DEFAULT_EMBEDDER_SPEC).strip()
    if spec.lower() in {"hash", "local-hash", "local-hash-ngram-384"}:
        return LocalHashEmbedder(dim=384)
    if importlib.util.find_spec("sentence_transformers") is None:
        return LocalHashEmbedder(dim=384)
    return create_embedder(spec=spec, device=device)
