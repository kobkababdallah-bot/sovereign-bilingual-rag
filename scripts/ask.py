"""Interactive & one-shot local CLI for sovereign-bilingual-rag.

Usage:
  Interactive chat (with persistent SQLite session memory):
    python scripts/ask.py
  One-shot question:
    python scripts/ask.py "Within how many hours must a controller notify SDAIA of a breach?"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.embeddings import get_default_embedder
from rag.graph import SovereignRAGGraph
from rag.llm import build_local_synthesizer
from rag.pipeline import ExtractiveGroundedSynthesizer, SovereignRAGPipeline
from rag.store import InMemoryHybridStore


def load_graph(
    index_path: Path = Path("corpus/raw/index_e5_small.json"),
    checkpoint_db: Path = Path("data/checkpoints.sqlite"),
) -> SovereignRAGGraph:
    if not index_path.exists():
        raise FileNotFoundError(
            f"Index cache not found at {index_path}. Run `python scripts/build_index.py` first."
        )
    store, _ = InMemoryHybridStore.load(index_path)
    embedder = get_default_embedder()
    synth, backend = build_local_synthesizer(ExtractiveGroundedSynthesizer())
    pipeline = SovereignRAGPipeline(store=store, embedder=embedder, synthesizer=synth)
    return SovereignRAGGraph(pipeline=pipeline, checkpoint_db=checkpoint_db, generator_backend=backend)


def print_result(state: dict, elapsed_ms: float) -> None:
    status = f"REFUSED ({state.get('refusal_reason')})" if state["refused"] else "GROUNDED ANSWER"
    print(f"\n[{status}] | backend={state.get('generator_backend')} | {elapsed_ms:.0f} ms")
    if state.get("needs_human_review"):
        print(f"[HITL REVIEW FLAGGED]: {state.get('hitl_reason')}")
    print(state["answer"])
    citations = state.get("citations", [])
    if citations:
        print("\nCitations:")
        for c in citations:
            print(f"  - [{c['chunk_id']}] ({c['doc_id']}, p.{c['page']}, {c['language']}): {c['quote'][:140]}")
    print(f"Route: {' -> '.join(state.get('route_trace', []))}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions to the local Sovereign Bilingual RAG.")
    parser.add_argument("question", nargs="*", help="Optional one-shot question")
    parser.add_argument("--session", default="cli-session-1", help="Persistent SQLite session thread ID")
    parser.add_argument("--mode", choices=("hybrid", "dense", "keyword"), default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    graph = load_graph()
    print(
        f"Ready: {graph.pipeline.store.count()} chunks | embedder={graph.pipeline.embedder.name} "
        f"| llm={graph.generator_backend} | session={args.session}",
        flush=True,
    )

    if args.question:
        q = " ".join(args.question).strip()
        t0 = time.perf_counter()
        state = graph.invoke(q, session_id=args.session, top_k=args.top_k, mode=args.mode)
        print_result(state, (time.perf_counter() - t0) * 1000.0)
        return

    print("Type your question in Arabic or English. Commands: /new (reset session), /exit\n")
    session = args.session
    while True:
        try:
            q = input(f"[{session}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not q:
            continue
        if q.lower() in {"/exit", "/quit", "exit", "quit"}:
            break
        if q.lower() == "/new":
            session = f"cli-{int(time.time())}"
            print(f"Started new session: {session}\n")
            continue
        t0 = time.perf_counter()
        state = graph.invoke(q, session_id=session, top_k=args.top_k, mode=args.mode)
        print_result(state, (time.perf_counter() - t0) * 1000.0)


if __name__ == "__main__":
    main()
