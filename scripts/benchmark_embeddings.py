"""Day 2: Reproducible multilingual embedding benchmark on the frozen 1,266-chunk corpus & dev40.

Evaluates each candidate embedder one at a time (freeing memory between runs for 4 GB RAM hosts)
in both dense-only and hybrid (BM25 + RRF) modes without modifying chunking or gold labels.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.run_eval import evaluate_dataset, load_eval_items
from rag.embeddings import create_embedder
from rag.ingest import ingest_document
from rag.pipeline import SovereignRAGPipeline
from rag.store import InMemoryHybridStore


def load_frozen_chunks(corpus_dir: Path, chunk_size: int = 450, overlap: int = 80):
    chunks = []
    doc_counts: dict[str, int] = {}
    for file_path in sorted(corpus_dir.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.name.lower() in {"provenance.md", "readme.md"}:
            continue
        if file_path.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        doc_id = file_path.stem.lower()
        doc_chunks, _ = ingest_document(
            file_path, doc_id=doc_id, chunk_size=chunk_size, overlap=overlap
        )
        chunks.extend(doc_chunks)
        doc_counts[doc_id] = len(doc_chunks)
    return chunks, doc_counts


def run_benchmark(
    models: list[str],
    corpus_dir: Path = Path("corpus/raw"),
    dataset_path: Path = Path("eval/dev40.jsonl"),
    out_dir: Path = Path("eval/results"),
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_eval_items(dataset_path)
    print(f"Loading frozen corpus from {corpus_dir}...", flush=True)
    chunks, doc_counts = load_frozen_chunks(corpus_dir, chunk_size=450, overlap=80)
    print(f"Loaded {len(chunks)} frozen chunks across {len(doc_counts)} docs.", flush=True)

    summary = {
        "total_chunks": len(chunks),
        "doc_counts": doc_counts,
        "dataset": str(dataset_path),
        "models": {},
    }

    for alias in models:
        print(f"\n=== Benchmarking {alias} ===", flush=True)
        embedder = create_embedder(alias, device="cpu")

        # Warm load model and time passage indexing separately
        t_load0 = time.perf_counter()
        _ = embedder.embed_query("warmup")
        load_s = round(time.perf_counter() - t_load0, 2)

        t_idx0 = time.perf_counter()
        vectors = embedder.embed_passages([c.text for c in chunks])
        index_s = round(time.perf_counter() - t_idx0, 2)
        print(
            f"  {embedder.name} (dim={embedder.dim}) | load={load_s}s | index {len(chunks)} chunks={index_s}s",
            flush=True,
        )

        store = InMemoryHybridStore()
        store.upsert(chunks, vectors)
        pipeline = SovereignRAGPipeline(store=store, embedder=embedder)

        model_entry = {
            "model_name": embedder.name,
            "dim": embedder.dim,
            "load_time_s": load_s,
            "index_time_s": index_s,
            "modes": {},
        }

        for mode in ("dense", "hybrid"):
            report = evaluate_dataset(pipeline, items, mode=mode, top_k=5)
            report["load_time_s"] = load_s
            report["index_time_s"] = index_s
            report["total_chunks"] = len(chunks)
            out_file = out_dir / f"day2_{alias}_{mode}.json"
            out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

            m = report["metrics"]
            sl = report["slices"]
            print(
                f"  [{mode:6s}] overall={m['recall_at_5_overall']:.4f} | "
                f"ar={m['recall_at_5_arabic']:.4f} (msa={sl['msa']['recall_at_5']:.4f}, "
                f"dial={sl['dialect']['recall_at_5']:.4f}) | en={sl['english']['recall_at_5']:.4f} | "
                f"xling={sl['cross_lingual']['recall_at_5']:.4f} | mhop={sl['multi_hop']['recall_at_5']:.4f} | "
                f"refusal={m['refusal_recall']:.2f} | false_ref={m['false_refusal_rate']:.4f} | "
                f"p50={m['latency_p50_ms']:.1f}ms p95={m['latency_p95_ms']:.1f}ms",
                flush=True,
            )
            model_entry["modes"][mode] = {
                "metrics": m,
                "slices": sl,
                "failure_count": report["failure_count"],
            }

        summary["models"][alias] = model_entry

        # Free memory before loading next model
        del pipeline, store, vectors, embedder
        gc.collect()

    summary_path = out_dir / "day2_benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Day 2 multilingual embedding benchmark.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["bge-small-en", "e5-small"],
        help="Model aliases to benchmark (e.g. bge-small-en e5-small bge-m3)",
    )
    args = parser.parse_args()
    run_benchmark(models=args.models)


if __name__ == "__main__":
    main()
