"""Day 1 Inc 2: pypdf Arabic & English extraction quality audit + chunking inspection."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.ingest import ingest_document


def audit_corpus(corpus_dir: Path = Path("corpus/raw"), chunk_size: int = 450, overlap: int = 80) -> dict:
    docs = sorted(
        p for p in corpus_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"} and p.name.lower() not in {"readme.md", "provenance.md"}
    )
    if not docs:
        raise FileNotFoundError(f"No corpus documents found in {corpus_dir}. Run scripts/fetch_corpus.py first.")

    summary_docs = []
    all_chunks = []

    for pdf_path in docs:
        doc_id = pdf_path.stem.lower()
        chunks, reports = ingest_document(pdf_path, doc_id=doc_id, chunk_size=chunk_size, overlap=overlap)
        all_chunks.extend(chunks)

        passed_pages = sum(1 for r in reports if r.passed)
        failed_pages = len(reports) - passed_pages
        warning_counts: Counter[str] = Counter()
        for r in reports:
            for w in r.warnings:
                warning_counts[w.split(":")[0]] += 1

        lang_counts = Counter(c.language for c in chunks)
        sample_pages = []
        for r in reports[:3]:
            page_chunks = [c for c in chunks if c.page == r.page]
            snippet = page_chunks[0].text[:240].replace("\n", " ") if page_chunks else ""
            sample_pages.append(
                {
                    "page": r.page,
                    "passed": r.passed,
                    "language": r.language,
                    "warnings": list(r.warnings),
                    "snippet": snippet,
                }
            )

        doc_entry = {
            "doc_id": doc_id,
            "file": pdf_path.name,
            "pages": len(reports),
            "passed_pages": passed_pages,
            "failed_pages": failed_pages,
            "chunks": len(chunks),
            "chunk_languages": dict(lang_counts),
            "warning_types": dict(warning_counts),
            "sample_pages": sample_pages,
        }
        summary_docs.append(doc_entry)
        print(
            f"{doc_id:18s} | pages={len(reports):3d} (pass={passed_pages:3d}, warn={failed_pages:3d}) "
            f"| chunks={len(chunks):4d} | langs={dict(lang_counts)} | warnings={dict(warning_counts)}",
            flush=True,
        )

    out = {
        "total_docs": len(summary_docs),
        "total_chunks": len(all_chunks),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "documents": summary_docs,
    }
    report_path = corpus_dir / "ingest_audit.json"
    report_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    audit_corpus()
