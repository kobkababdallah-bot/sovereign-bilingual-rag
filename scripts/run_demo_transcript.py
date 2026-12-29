"""Run 6 live end-to-end AR/EN questions through LangGraph + local llama.cpp LLM and record docs/DEMO_TRANSCRIPT.md."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.embeddings import get_default_embedder
from rag.graph import SovereignRAGGraph
from rag.llm import build_local_synthesizer
from rag.pipeline import ExtractiveGroundedSynthesizer, SovereignRAGPipeline
from rag.store import InMemoryHybridStore

DEMO_QUESTIONS = [
    ("1. MSA Arabic", "demo-msa", "ما هي حقوق صاحب البيانات الشخصية وفق النظام؟"),
    ("2. Dialect Arabic", "demo-dialect", "أقدر أطلب حذف بياناتي من أي شركة؟"),
    ("3. English (PDPL Breach)", "demo-en", "Within how many hours must a controller notify SDAIA of a personal data breach?"),
    ("4. English Follow-Up (Same Session Memory)", "demo-en", "What if the controller cannot provide all details within that time?"),
    ("5. Cross-Lingual (AR/EN Mixed)", "demo-xling", "How does the PDPL define معالجة البيانات؟"),
    ("6. Unanswerable (Must Refuse)", "demo-unans", "What is SDAIA's office rent in Riyadh?"),
]


def main() -> None:
    index_path = Path("corpus/raw/index_e5_small.json")
    store, _ = InMemoryHybridStore.load(index_path)
    embedder = get_default_embedder()
    synth, backend = build_local_synthesizer(ExtractiveGroundedSynthesizer())
    if not backend.startswith("llama.cpp:"):
        raise RuntimeError(f"Expected local llama.cpp LLM backend, got '{backend}'. Run scripts/fetch_llm.py first.")

    pipeline = SovereignRAGPipeline(store=store, embedder=embedder, synthesizer=synth)
    db_path = Path("data/demo_transcript_checkpoints.sqlite")
    db_path.unlink(missing_ok=True)
    graph = SovereignRAGGraph(pipeline=pipeline, checkpoint_db=db_path, generator_backend=backend)

    manifest_path = Path("models/model_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    lines = [
        "# End-to-End Local Demo Transcript",
        "",
        f"Recorded live on **{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}** — zero external paid APIs at inference.",
        "",
        "## Runtime Configuration",
        "- **Hardware:** Intel Core i7-7500U (2 cores / 4 threads), 3.87 GB RAM, CPU-only",
        f"- **Corpus:** 10 real public `.gov.sa` documents ({store.count()} frozen chunks from `corpus/raw/index_e5_small.json`)",
        f"- **Embedder:** `{embedder.name}` (`dim={embedder.dim}`, L2 unit-normalized, `query:` / `passage:` prefixes)",
        f"- **Local LLM:** `{backend}` (`{manifest.get('hf_repo', 'local GGUF')}`, license `{manifest.get('license', 'Apache-2.0')}`, `{round(manifest.get('size_bytes', 0) / 1e6, 1)} MB` Q4_K_M)",
        "- **Orchestration:** LangGraph `StateGraph` with `SqliteSaver` persistent session memory + single HITL review flag",
        "",
        "---",
        "",
    ]

    try:
        for label, session_id, question in DEMO_QUESTIONS:
            print(f"\n>>> Running {label}: {question}", flush=True)
            t0 = time.perf_counter()
            state = graph.invoke(question, session_id=session_id, top_k=5, mode="hybrid")
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            llm_tel = state.get("llm_telemetry") or {}
            print(
                f"    refused={state['refused']} ({state.get('refusal_reason')}) | "
                f"cites={len(state.get('citations', []))} | total={total_ms}ms | llm={llm_tel.get('llm_latency_ms', 0)}ms",
                flush=True,
            )

            lines.append(f"## {label}")
            lines.append(f"- **Session ID:** `{session_id}`")
            lines.append(f"- **Question:** {question}")
            if state.get("effective_query") != question:
                lines.append(f"- **Contextualized Query (Session Memory):** {state['effective_query']}")
            lines.append(
                f"- **Outcome:** `{'REFUSED (' + str(state.get('refusal_reason')) + ')' if state['refused'] else 'GROUNDED ANSWER'}`"
                f" | **HITL Flag:** `{state.get('needs_human_review')}`"
                + (f" (`{state.get('hitl_reason')}`)" if state.get("hitl_reason") else "")
            )
            lines.append(
                f"- **Latency:** `{total_ms} ms` total"
                + (
                    f" (LLM generation: `{llm_tel['llm_latency_ms']} ms`, "
                    f"`{llm_tel.get('prompt_tokens', 0)}` prompt / `{llm_tel.get('completion_tokens', 0)}` completion tokens)"
                    if llm_tel.get("llm_latency_ms")
                    else ""
                )
            )
            lines.append(f"- **LangGraph Route:** `{' -> '.join(state.get('route_trace', []))}`")
            lines.append("")
            lines.append("**Top Retrieved Chunks:**")
            for r in state.get("retrieved", [])[:3]:
                snippet = r["text"].replace("\n", " ")[:180]
                lines.append(
                    f"- `{r['chunk_id']}` (`doc={r['doc_id']}`, `p.{r['page']}`, `dense={r['dense_score']:.4f}`, `bm25={r['keyword_score']:.2f}`): {snippet}..."
                )
            lines.append("")
            lines.append("**Local LLM Response:**")
            lines.append(f"> {state['answer']}")
            lines.append("")
            if state.get("citations"):
                lines.append("**Validated Citations:**")
                for c in state["citations"]:
                    lines.append(f"- `[{c['chunk_id']}]` (`{c['doc_id']}`, page `{c['page']}`, `{c['language']}`): {c['quote'][:160]}")
            else:
                lines.append("**Validated Citations:** None (refused cleanly).")
            if state.get("invalid_citation_ids_dropped"):
                lines.append(f"- **Invalid Citation IDs Dropped:** `{state['invalid_citation_ids_dropped']}`")
            lines.append("")
            lines.append("---")
            lines.append("")
    finally:
        graph.close()
        if hasattr(synth, "client"):
            synth.client.stop()
        db_path.unlink(missing_ok=True)

    out_path = Path("docs/DEMO_TRANSCRIPT.md")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[OK] Wrote real live transcript to {out_path}", flush=True)


if __name__ == "__main__":
    main()
