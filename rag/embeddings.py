"""Pluggable local embedding backends with strict L2 unit normalization."""

from __future__ import annotations

import hashlib
import math
from typing import Protocol

from rag.arabic import normalize_arabic_for_search, tokenize_for_search


class Embedder(Protocol):
    """Protocol for local, provider-agnostic embedding models."""

    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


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
    """Zero-dependency deterministic bilingual embedder for fast local tests and baselines.

    Uses signed hashing over normalized word tokens and character 3-5-grams, then
    L2-normalizes every vector to unit length. Replace with a benchmarked multilingual
    neural embedder (via SentenceTransformerEmbedder) during Week 1 embedding ablations.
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


class SentenceTransformerEmbedder:
    """Lazy-loaded local sentence-transformers wrapper for multilingual benchmarking."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self._model_name = model_name
        self._device = device
        self._model = None
        self._dim: int | None = None

    @property
    def name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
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
                "before benchmarking neural embedding models."
            ) from exc
        self._model = SentenceTransformer(self._model_name, device=self._device)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> list[list[float]]:
        self._ensure_loaded()
        assert self._model is not None
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [list(map(float, row)) for row in vectors]
