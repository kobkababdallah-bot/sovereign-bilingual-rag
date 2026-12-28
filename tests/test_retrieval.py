"""Unit tests for unit-norm embeddings and hybrid dense + keyword RRF retrieval."""

import math
from pathlib import Path

from rag.embeddings import LocalHashEmbedder, get_default_embedder
from rag.ingest import ingest_document
from rag.retrieval import HybridRetriever, reciprocal_rank_fusion
from rag.store import InMemoryHybridStore


def test_default_embedder_produces_unit_l2_vectors():
    embedder = get_default_embedder()
    assert embedder.name == "intfloat/multilingual-e5-small"
    assert embedder.dim == 384
    assert embedder.query_prefix == "query: "
    assert embedder.passage_prefix == "passage: "

    passage_vecs = embedder.embed_passages(
        [
            "The Controller shall notify the Competent Authority within 72 hours.",
            "يحق لصاحب البيانات الشخصية طلب إتلاف بياناته المتوافرة لدى جهة التحكم.",
        ]
    )
    query_vec = embedder.embed_query("متى يجب إشعار الجهة المختصة عند تسرب البيانات؟")

    for vec in [*passage_vecs, query_vec]:
        assert len(vec) == 384
        l2_norm = math.sqrt(sum(v * v for v in vec))
        assert math.isclose(l2_norm, 1.0, rel_tol=1e-5, abs_tol=1e-5)


def test_local_hash_embedder_produces_unit_l2_vectors():
    embedder = LocalHashEmbedder(dim=384)
    vectors = embedder.embed(
        [
            "International roaming spend cap SMS alert at 80 percent.",
            "يحق للمشترك نقل رقمه إلى مقدم خدمة آخر خلال يوم عمل واحد.",
        ]
    )
    assert len(vectors) == 2
    for vec in vectors:
        assert len(vec) == 384
        l2_norm = math.sqrt(sum(v * v for v in vec))
        assert math.isclose(l2_norm, 1.0, rel_tol=1e-6, abs_tol=1e-6)


def test_hybrid_rrf_retrieves_expected_english_and_arabic_chunks():
    embedder = LocalHashEmbedder(dim=384)
    store = InMemoryHybridStore()
    for path in (Path("tests/fixtures/seed_telecom_en.txt"), Path("tests/fixtures/seed_telecom_ar.txt")):
        chunks, _ = ingest_document(path)
        vecs = embedder.embed([c.normalized_text for c in chunks])
        store.upsert(chunks, vecs)

    retriever = HybridRetriever(store=store, embedder=embedder, rrf_k=60)

    en_hits = retriever.retrieve("international roaming SMS usage alerts 80 percent", top_k=3, mode="hybrid")
    assert en_hits
    assert en_hits[0].chunk.doc_id == "seed_telecom_en"
    assert "roaming" in en_hits[0].chunk.text.lower()

    ar_hits = retriever.retrieve("كم المدة لتقديم اعتراض على الفاتورة؟", top_k=3, mode="hybrid")
    assert ar_hits
    assert ar_hits[0].chunk.doc_id == "seed_telecom_ar"
    assert "60" in ar_hits[0].chunk.text

    # Ablation modes execute cleanly
    assert retriever.retrieve("billing dispute", top_k=3, mode="dense")
    assert retriever.retrieve("billing dispute", top_k=3, mode="keyword")


def test_reciprocal_rank_fusion_combines_dense_and_keyword_ranks():
    chunks, _ = ingest_document(Path("tests/fixtures/seed_telecom_en.txt"))
    assert len(chunks) >= 2
    c1, c2 = chunks[0], chunks[1]

    # c2 appears rank 1 in keyword and rank 2 in dense; c1 appears rank 1 in dense only
    fused = reciprocal_rank_fusion(
        dense_results=[(c1, 0.9), (c2, 0.8)],
        keyword_results=[(c2, 5.0)],
        rrf_k=60,
        top_k=2,
    )
    assert fused[0].chunk.chunk_id == c2.chunk_id
    assert fused[0].dense_rank == 2
    assert fused[0].keyword_rank == 1
