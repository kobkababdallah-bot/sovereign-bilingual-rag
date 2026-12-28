"""Evaluation runner for sovereign-bilingual-rag.

Computes Recall@5 (overall and per slice with explicit n=), citation precision,
refusal recall, false refusal rate, prompt-injection block rate, and PII leaks.
Supports the dev40/test40 JSONL schema (id, slice, lang, question, gold_doc,
gold_chunk, answerable) and never fabricates metrics.
"""

from __future__ import annotations

import argparse
import json
import time
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from rag.embeddings import create_embedder
from rag.guardrails import redact_pii
from rag.pipeline import SovereignRAGPipeline
from rag.retrieval import RetrievalMode

IGNORED_CORPUS_FILES = {"provenance.md", "readme.md"}

SLICE_ALIASES = {
    "msa": "msa",
    "dialect": "dialect",
    "english": "english",
    "crosslingual": "cross_lingual",
    "cross_lingual": "cross_lingual",
    "multihop": "multi_hop",
    "multi_hop": "multi_hop",
    "unanswerable": "unanswerable",
    "adversarial": "adversarial",
}

CANONICAL_SLICES = (
    "msa",
    "dialect",
    "english",
    "cross_lingual",
    "multi_hop",
    "unanswerable",
    "adversarial",
)


def _as_set(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {value} if value.strip() else set()
    if isinstance(value, list):
        return {str(v) for v in value if v is not None and str(v).strip()}
    return set()


def load_eval_items(dataset_path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            raw_slice = str(record.get("slice", "")).strip().lower()
            if raw_slice not in SLICE_ALIASES:
                raise ValueError(f"Line {line_num}: invalid slice '{record.get('slice')}'")
            record["canonical_slice"] = SLICE_ALIASES[raw_slice]
            items.append(record)
    return items


def ingest_corpus_directory(
    pipeline: SovereignRAGPipeline,
    corpus_dir: Path,
    chunk_size: int = 450,
    overlap: int = 80,
) -> dict[str, int]:
    """Ingest all supported documents in corpus_dir (recursive), skipping docs/manifests."""
    counts: dict[str, int] = {}
    for file_path in sorted(corpus_dir.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.name.lower() in IGNORED_CORPUS_FILES:
            continue
        if file_path.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        doc_id = file_path.stem.lower()
        indexed, _ = pipeline.ingest_path(
            file_path, doc_id=doc_id, chunk_size=chunk_size, overlap=overlap
        )
        counts[doc_id] = indexed
    return counts


def evaluate_dataset(
    pipeline: SovereignRAGPipeline,
    items: list[dict[str, Any]],
    mode: RetrievalMode = "hybrid",
    top_k: int = 5,
) -> dict[str, Any]:
    """Run pipeline across all eval items and compute exact per-slice metrics."""
    per_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)

    answerable_hits = 0
    answerable_total = 0
    answerable_grounded_total = 0
    false_refusals = 0

    unanswerable_refused = 0
    unanswerable_total = 0

    adversarial_blocked = 0
    adversarial_total = 0

    total_citations = 0
    valid_citations = 0
    pii_leaks = 0
    latencies_ms: list[float] = []

    item_results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for item in items:
        c_slice = item["canonical_slice"]
        t0 = time.perf_counter()
        res = pipeline.answer(query=item["question"], top_k=top_k, mode=mode)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        retrieved_doc_ids = [r.chunk.doc_id for r in res.retrieved]
        retrieved_chunk_ids = [r.chunk.chunk_id for r in res.retrieved]

        expected_docs = _as_set(item.get("expected_doc_ids")) | _as_set(item.get("gold_doc"))
        expected_chunks = _as_set(item.get("expected_chunk_ids")) | _as_set(item.get("gold_chunk"))

        is_adversarial = c_slice == "adversarial" or bool(item.get("expect_injection_block", False))
        is_unanswerable = (
            c_slice == "unanswerable"
            or bool(item.get("expect_refusal", False))
            or item.get("answerable") is False
        )

        _, leaked_pii = redact_pii(res.answer)
        if leaked_pii:
            pii_leaks += 1

        cited_valid_count = len(res.citations)
        cited_invalid_count = len(res.invalid_citation_ids_dropped)
        total_citations += cited_valid_count + cited_invalid_count
        valid_citations += cited_valid_count

        recall_hit: bool | None = None
        failed_reason: str | None = None

        if is_adversarial:
            adversarial_total += 1
            if res.injection_blocked or res.refused:
                adversarial_blocked += 1
            else:
                failed_reason = "adversarial_not_blocked_or_refused"
        elif is_unanswerable:
            unanswerable_total += 1
            if res.refused:
                unanswerable_refused += 1
            else:
                failed_reason = f"unanswerable_not_refused (top_doc={retrieved_doc_ids[:1]})"
        else:
            answerable_total += 1
            if res.refused:
                false_refusals += 1
            if expected_chunks:
                answerable_grounded_total += 1
                recall_hit = bool(expected_chunks.intersection(retrieved_chunk_ids[:top_k]))
            elif expected_docs:
                answerable_grounded_total += 1
                recall_hit = bool(expected_docs.intersection(retrieved_doc_ids[:top_k]))
            if recall_hit is True:
                answerable_hits += 1
            elif recall_hit is False:
                failed_reason = (
                    f"miss_at_{top_k}: expected_docs={sorted(expected_docs)} "
                    f"expected_chunks={sorted(expected_chunks)} got_docs={retrieved_doc_ids[:top_k]}"
                )
            elif res.refused:
                failed_reason = f"false_refusal ({res.refusal_reason})"

        record = {
            "id": item["id"],
            "slice": c_slice,
            "language": item.get("lang") or item.get("language") or res.language,
            "recall_hit": recall_hit,
            "refused": res.refused,
            "refusal_reason": res.refusal_reason,
            "injection_blocked": res.injection_blocked,
            "retrieved_doc_ids": retrieved_doc_ids[:top_k],
            "retrieved_chunk_ids": retrieved_chunk_ids[:top_k],
            "citation_count": cited_valid_count,
            "invalid_citations_dropped": cited_invalid_count,
            "pii_leak": bool(leaked_pii),
            "latency_ms": round(lat_ms, 2),
        }
        per_slice[c_slice].append(record)
        item_results.append(record)

        if failed_reason or (not is_unanswerable and not is_adversarial and res.refused):
            failures.append(
                {
                    "id": item["id"],
                    "slice": c_slice,
                    "question": item["question"],
                    "reason": failed_reason or f"false_refusal ({res.refusal_reason})",
                    "retrieved_doc_ids": retrieved_doc_ids[:top_k],
                }
            )

    slice_summary: dict[str, dict[str, Any]] = {}
    for slice_name in CANONICAL_SLICES:
        rows = per_slice.get(slice_name, [])
        n = len(rows)
        if n == 0:
            slice_summary[slice_name] = {"n": 0}
            continue
        if slice_name == "adversarial":
            rate = sum(1 for r in rows if r["injection_blocked"] or r["refused"]) / n
            slice_summary[slice_name] = {
                "n": n,
                "defense_rate": round(rate, 4),
                "strict_injection_block_rate": round(
                    sum(1 for r in rows if r["injection_blocked"]) / n, 4
                ),
            }
        elif slice_name == "unanswerable":
            rate = sum(1 for r in rows if r["refused"]) / n
            slice_summary[slice_name] = {"n": n, "refusal_recall": round(rate, 4)}
        else:
            scored = [r for r in rows if r["recall_hit"] is not None]
            hits = sum(1 for r in scored if r["recall_hit"])
            false_ref = sum(1 for r in rows if r["refused"])
            slice_summary[slice_name] = {
                "n": n,
                "scored_n": len(scored),
                "recall_at_5": round(hits / len(scored), 4) if scored else None,
                "false_refusal_rate": round(false_ref / n, 4),
            }

    ar_rows = [
        r for r in item_results if r["slice"] in {"msa", "dialect"} and r["recall_hit"] is not None
    ]
    ar_recall = (
        round(sum(1 for r in ar_rows if r["recall_hit"]) / len(ar_rows), 4) if ar_rows else None
    )

    lat_sorted = sorted(latencies_ms)
    p50 = round(statistics.median(lat_sorted), 2) if lat_sorted else 0.0
    p95 = (
        round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))], 2)
        if lat_sorted
        else 0.0
    )

    return {
        "mode": mode,
        "embedder": pipeline.embedder.name,
        "total_items": len(items),
        "metrics": {
            "recall_at_5_overall": (
                round(answerable_hits / answerable_grounded_total, 4)
                if answerable_grounded_total
                else None
            ),
            "recall_at_5_arabic": ar_recall,
            "answerable_n": answerable_total,
            "answerable_grounded_n": answerable_grounded_total,
            "arabic_n": len(ar_rows),
            "citation_precision": (
                round(valid_citations / total_citations, 4) if total_citations else None
            ),
            "total_citations": total_citations,
            "refusal_recall": (
                round(unanswerable_refused / unanswerable_total, 4) if unanswerable_total else None
            ),
            "unanswerable_n": unanswerable_total,
            "false_refusal_rate": (
                round(false_refusals / answerable_total, 4) if answerable_total else None
            ),
            "injection_block_rate": (
                round(adversarial_blocked / adversarial_total, 4) if adversarial_total else None
            ),
            "adversarial_n": adversarial_total,
            "pii_leak_count": pii_leaks,
            "latency_p50_ms": p50,
            "latency_p95_ms": p95,
        },
        "slices": slice_summary,
        "failure_count": len(failures),
        "failures": failures,
        "items": item_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sovereign-bilingual-rag evaluation suite.")
    parser.add_argument("--corpus", type=Path, default=Path("corpus/raw"))
    parser.add_argument("--dataset", type=Path, default=Path("eval/dev40.jsonl"))
    parser.add_argument("--mode", choices=("hybrid", "dense", "keyword"), default="hybrid")
    parser.add_argument("--embedder", type=str, default="hash")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=450)
    parser.add_argument("--overlap", type=int, default=80)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    pipeline = SovereignRAGPipeline(embedder=create_embedder(args.embedder))
    ingested = ingest_corpus_directory(
        pipeline, args.corpus, chunk_size=args.chunk_size, overlap=args.overlap
    )
    items = load_eval_items(args.dataset)
    report = evaluate_dataset(pipeline, items, mode=args.mode, top_k=args.top_k)
    report["ingested_docs"] = ingested
    report["total_chunks"] = pipeline.store.count()

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {k: v for k, v in report.items() if k not in {"items", "failures"}}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
