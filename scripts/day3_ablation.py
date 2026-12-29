"""Day 3 Ablation: Weighted RRF, boilerplate cleanup, calibrated e5 refusal gate, and guardrails."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.run_eval import evaluate_dataset, load_eval_items
from rag.arabic import tokenize_content_terms
from rag.embeddings import create_embedder
from rag.pipeline import SovereignRAGPipeline
from rag.store import InMemoryHybridStore


def inspect_score_distributions(store: InMemoryHybridStore, embedder, items: list[dict]) -> None:
    """Print top-1 dense_score, keyword_score, and content overlap for answerable vs unanswerable."""
    pipe = SovereignRAGPipeline(store=store, embedder=embedder)
    print("\n=== SCORE DIAGNOSTICS (e5-small dense & BM25 on boilerplate-cleaned 1,266 chunks) ===", flush=True)
    ans_dense, unans_dense = [], []
    for item in items:
        c_slice = item["canonical_slice"]
        if c_slice == "adversarial":
            continue
        hits = pipe.retriever.retrieve(item["question"], top_k=5, mode="hybrid")
        top = hits[0] if hits else None
        q_terms = set(tokenize_content_terms(item["question"]))
        ov = len(q_terms.intersection(tokenize_content_terms(top.chunk.normalized_text))) if top else 0
        # Also get true max dense score directly
        q_vec = embedder.embed_query(item["question"])
        top_dense = store.search_dense(q_vec, top_k=1)[0][1]
        top_kw_hits = store.search_keyword(item["question"], top_k=1)
        top_kw = top_kw_hits[0][1] if top_kw_hits else 0.0
        if c_slice == "unanswerable":
            unans_dense.append((item["id"], round(top_dense, 4), round(top_kw, 2), ov, item["question"]))
        else:
            ans_dense.append((item["id"], c_slice, round(top_dense, 4), round(top_kw, 2), ov))

    print("Answerable top-1 dense min/median/max:",
          min(x[2] for x in ans_dense),
          sorted(x[2] for x in ans_dense)[len(ans_dense) // 2],
          max(x[2] for x in ans_dense), flush=True)
    print("Lowest 6 answerable dense scores:", sorted(ans_dense, key=lambda x: x[2])[:6], flush=True)
    print("Unanswerable items (id, top_dense, top_kw, overlap, question):", flush=True)
    for row in unans_dense:
        print(" ", row, flush=True)


def run_ablations() -> None:
    index_path = Path("corpus/raw/index_e5_small.json")
    store, emb_name = InMemoryHybridStore.load(index_path)
    print(f"Loaded {store.count()} chunks from {index_path} (embedder={emb_name}).", flush=True)
    embedder = create_embedder("e5-small", device="cpu")
    items = load_eval_items(Path("eval/dev40.jsonl"))

    inspect_score_distributions(store, embedder, items)

    configs = [
        ("equal_rrf_1_1", dict(dense_weight=1.0, keyword_weight=1.0, arabic_dense_weight=None, arabic_keyword_weight=None)),
        ("dense_heavy_2_1", dict(dense_weight=2.0, keyword_weight=1.0, arabic_dense_weight=None, arabic_keyword_weight=None)),
        ("lang_adaptive_ar3_05", dict(dense_weight=1.0, keyword_weight=1.0, arabic_dense_weight=3.0, arabic_keyword_weight=0.5)),
        ("lang_adaptive_ar4_025_en12_1", dict(dense_weight=1.2, keyword_weight=1.0, arabic_dense_weight=4.0, arabic_keyword_weight=0.25)),
        ("dense_only_control", dict(mode="dense")),
    ]

    results = {}
    print("\n=== DAY 3 WEIGHTED RRF + BOILERPLATE + GUARDRAILS ABLATION ===", flush=True)
    for name, cfg in configs:
        mode = cfg.pop("mode", "hybrid")
        pipe = SovereignRAGPipeline(store=store, embedder=embedder, **cfg)
        rep = evaluate_dataset(pipe, items, mode=mode, top_k=5)
        m = rep["metrics"]
        sl = rep["slices"]
        print(
            f"{name:28s} | overall={m['recall_at_5_overall']:.4f} | ar={m['recall_at_5_arabic']:.4f} "
            f"(msa={sl['msa']['recall_at_5']:.4f}, dial={sl['dialect']['recall_at_5']:.4f}) | "
            f"en={sl['english']['recall_at_5']:.4f} | xling={sl['cross_lingual']['recall_at_5']:.4f} | "
            f"mhop={sl['multi_hop']['recall_at_5']:.4f} | ref={m['refusal_recall']:.2f} | "
            f"fref={m['false_refusal_rate']:.4f} | inj={sl['adversarial']['strict_injection_block_rate']:.2f} | "
            f"p50={m['latency_p50_ms']:.1f}ms",
            flush=True,
        )
        results[name] = {
            "metrics": m,
            "slices": sl,
            "failure_count": rep["failure_count"],
        }

    out = Path("eval/results/day3_ablation_raw.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run_ablations()
