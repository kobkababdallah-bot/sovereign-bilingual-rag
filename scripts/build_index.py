"""Build and persist the local e5-small hybrid index (corpus/raw/index_e5_small.json)."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.arabic import strip_regulatory_boilerplate
from rag.embeddings import create_embedder
from rag.ingest import ingest_document
from rag.store import InMemoryHybridStore


def build_index(
    corpus_dir: Path = Path("corpus/raw"),
    output_path: Path = Path("corpus/raw/index_e5_small.json"),
    embedder_spec: str = "e5-small",
    chunk_size: int = 450,
    overlap: int = 80,
    force: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    def notify(msg: str) -> None:
        print(msg, flush=True)
        if progress_cb:
            progress_cb(msg)

    if not force and output_path.exists() and output_path.stat().st_size > 100_000:
        notify(f"[OK] Using cached index: {output_path} ({output_path.stat().st_size / 1e6:.2f} MB)")
        return output_path

    docs = sorted(
        p
        for p in corpus_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in {".pdf", ".txt", ".md"}
        and p.name.lower() not in {"readme.md", "provenance.md"}
    )
    if not docs:
        raise FileNotFoundError(f"No corpus documents found in {corpus_dir}. Run scripts/fetch_corpus.py first.")

    chunks = []
    for p in docs:
        c, _ = ingest_document(p, doc_id=p.stem.lower(), chunk_size=chunk_size, overlap=overlap)
        chunks.extend(c)

    notify(f"Prepared {len(chunks)} chunks from {len(docs)} documents. Encoding with {embedder_spec}...")
    embedder = create_embedder(embedder_spec, device="cpu")
    t0 = time.perf_counter()
    vectors = embedder.embed_passages([strip_regulatory_boilerplate(c.text) for c in chunks])
    elapsed = round(time.perf_counter() - t0, 2)
    notify(f"Encoded {len(chunks)} chunks with {embedder.name} in {elapsed}s.")

    store = InMemoryHybridStore()
    store.upsert(chunks, vectors)
    store.save(output_path, embedder_name=embedder.name)
    notify(f"Saved index cache to {output_path} ({output_path.stat().st_size / 1e6:.2f} MB).")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build persistent local hybrid vector index.")
    parser.add_argument("--corpus", type=Path, default=Path("corpus/raw"))
    parser.add_argument("--output", type=Path, default=Path("corpus/raw/index_e5_small.json"))
    parser.add_argument("--embedder", type=str, default="e5-small")
    args = parser.parse_args()
    build_index(corpus_dir=args.corpus, output_path=args.output, embedder_spec=args.embedder)


if __name__ == "__main__":
    main()
