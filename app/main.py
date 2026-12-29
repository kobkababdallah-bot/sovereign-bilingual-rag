"""FastAPI entrypoint exposing /, /health, /ingest, and /chat backed by LangGraph + SQLite."""

from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from app.schemas import (
    ChatRequest,
    ChatResponse,
    CitationSchema,
    ExtractionQualitySchema,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    RetrievedItemSchema,
)
from rag.embeddings import get_default_embedder
from rag.graph import SovereignRAGGraph
from rag.llm import build_local_synthesizer
from rag.pipeline import ExtractiveGroundedSynthesizer, SovereignRAGPipeline
from rag.store import InMemoryHybridStore, PgVectorStore

DEFAULT_INDEX_CACHE = Path("corpus/raw/index_e5_small.json")

_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Sovereign Bilingual RAG (AR/EN)</title>
<style>
  body { font-family: system-ui, -apple-system, Segoe UI, sans-serif; max-width: 860px; margin: 24px auto; padding: 0 16px; background: #0f172a; color: #e2e8f0; }
  h1 { margin: 0 0 4px; font-size: 1.4rem; }
  .sub { color: #94a3b8; font-size: 0.9rem; margin-bottom: 16px; }
  .bar { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; align-items: center; }
  .pill { background: #1e293b; border: 1px solid #334155; padding: 4px 10px; border-radius: 999px; font-size: 0.8rem; color: #cbd5e1; }
  .box { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; margin-bottom: 14px; }
  textarea { width: 100%; box-sizing: border-box; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 8px; padding: 10px; font-size: 1rem; resize: vertical; }
  button { background: #2563eb; color: #fff; border: 0; border-radius: 8px; padding: 9px 16px; font-weight: 600; cursor: pointer; }
  button.sec { background: #334155; }
  button:disabled { opacity: 0.5; cursor: wait; }
  .samples button { background: #1e293b; border: 1px solid #475569; font-weight: 400; font-size: 0.82rem; padding: 6px 10px; margin: 3px 4px 3px 0; }
  .answer { white-space: pre-wrap; line-height: 1.6; font-size: 1rem; }
  .rtl { direction: rtl; text-align: right; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 0.78rem; font-weight: 600; margin-right: 6px; }
  .ok { background: #14532d; color: #86efac; }
  .refuse { background: #7f1d1d; color: #fca5a5; }
  .hitl { background: #78350f; color: #fde68a; }
  .cite { background: #0f172a; border-left: 3px solid #38bdf8; padding: 8px 10px; margin-top: 8px; border-radius: 4px; font-size: 0.86rem; }
  .meta { color: #94a3b8; font-size: 0.8rem; margin-top: 8px; }
</style>
</head>
<body>
  <h1>Sovereign Bilingual RAG (AR / EN)</h1>
  <div class="sub">Local-first Saudi PDPL / NCA ECC-2:2024 / MCIT Telecom retrieval + local GGUF LLM + SQLite LangGraph memory. Zero external paid APIs.</div>
  <div class="bar" id="healthBar"><span class="pill">Loading system status...</span></div>

  <div class="box">
    <div class="bar">
      <label>Session ID: <input id="sessionId" value="demo-1" style="background:#0f172a;color:#fff;border:1px solid #475569;border-radius:6px;padding:4px 8px;width:130px;"></label>
      <label>Mode:
        <select id="mode" style="background:#0f172a;color:#fff;border:1px solid #475569;border-radius:6px;padding:4px 8px;">
          <option value="hybrid" selected>hybrid (weighted RRF)</option>
          <option value="dense">dense</option>
          <option value="keyword">keyword</option>
        </select>
      </label>
      <button class="sec" onclick="newSession()">New Session</button>
    </div>
    <textarea id="query" rows="3" dir="auto" placeholder="Ask in Arabic or English (e.g., What rights does a data subject have under the PDPL? / ما هي حقوق صاحب البيانات الشخصية وفق النظام؟)"></textarea>
    <div style="margin-top:10px;display:flex;gap:8px;align-items:center;">
      <button id="askBtn" onclick="ask()">Ask</button>
      <span id="spinner" class="meta"></span>
    </div>
    <div class="samples" style="margin-top:10px;">
      <div class="meta" style="margin-bottom:4px;">Quick test prompts:</div>
      <button onclick="setQ('ما هي حقوق صاحب البيانات الشخصية وفق النظام؟')">MSA AR: PDPL Rights</button>
      <button onclick="setQ('أقدر أطلب حذف بياناتي من أي شركة؟')">Dialect AR: Delete Data</button>
      <button onclick="setQ('Within how many hours must a controller notify SDAIA of a personal data breach?')">EN: 72h Breach</button>
      <button onclick="setQ('How does the PDPL define معالجة البيانات؟')">Cross-lingual</button>
      <button onclick="setQ('What is SDAIA office rent in Riyadh?')">Unanswerable (Must Refuse)</button>
    </div>
  </div>

  <div id="history"></div>

<script>
async function loadHealth() {
  try {
    const r = await fetch('/health');
    const d = await r.json();
    document.getElementById('healthBar').innerHTML =
      `<span class="pill">Chunks: ${d.indexed_chunks}</span>` +
      `<span class="pill">Embedder: ${d.embedder}</span>` +
      `<span class="pill">LLM: ${d.generator_backend}</span>` +
      `<span class="pill">Store: ${d.store_backend}</span>`;
  } catch (e) {
    document.getElementById('healthBar').innerHTML = '<span class="pill">Health check failed</span>';
  }
}
function setQ(t) { document.getElementById('query').value = t; }
function newSession() { document.getElementById('sessionId').value = 'demo-' + Math.floor(Math.random()*9000+1000); }
async function ask() {
  const q = document.getElementById('query').value.trim();
  if (!q) return;
  const btn = document.getElementById('askBtn');
  const sp = document.getElementById('spinner');
  btn.disabled = true; sp.textContent = 'Retrieving + generating locally...';
  try {
    const r = await fetch('/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        query: q,
        session_id: document.getElementById('sessionId').value || 'default',
        mode: document.getElementById('mode').value,
        top_k: 5
      })
    });
    const d = await r.json();
    const isAr = d.language === 'ar';
    let badges = d.refused
      ? `<span class="badge refuse">REFUSED (${d.refusal_reason || 'policy'})</span>`
      : `<span class="badge ok">GROUNDED ANSWER</span>`;
    if (d.needs_human_review) badges += `<span class="badge hitl">HITL REVIEW FLAGGED: ${d.hitl_reason}</span>`;
    let cites = (d.citations || []).map(c =>
      `<div class="cite"><b>[${c.chunk_id}]</b> (${c.doc_id}, p.${c.page}, ${c.language})<br/>${escapeHtml(c.quote)}</div>`
    ).join('');
    const card = `<div class="box">
      <div class="meta"><b>Q:</b> ${escapeHtml(q)}</div>
      <div style="margin:8px 0;">${badges}</div>
      <div class="answer ${isAr ? 'rtl' : ''}">${escapeHtml(d.answer)}</div>
      ${cites}
      <div class="meta">Backend: ${d.generator_backend} | Latency: ${d.latency_ms} ms | Route: ${(d.route_trace||[]).join(' -> ')}</div>
    </div>`;
    document.getElementById('history').innerHTML = card + document.getElementById('history').innerHTML;
  } catch (e) {
    alert('Request failed: ' + e);
  } finally {
    btn.disabled = false; sp.textContent = '';
  }
}
function escapeHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
loadHealth();
</script>
</body>
</html>
"""


def _build_default_pipeline_and_backend() -> tuple[SovereignRAGPipeline, str]:
    embedder = get_default_embedder()
    synthesizer, gen_backend = build_local_synthesizer(ExtractiveGroundedSynthesizer())

    dsn = os.getenv("DATABASE_URL")
    if dsn:
        store = PgVectorStore(dsn=dsn, embedding_dim=embedder.dim)
        store.ensure_schema()
        return SovereignRAGPipeline(store=store, embedder=embedder, synthesizer=synthesizer), gen_backend

    auto_load = os.getenv("RAG_AUTO_LOAD_INDEX", "1") != "0"
    index_path = Path(os.getenv("RAG_INDEX_CACHE", str(DEFAULT_INDEX_CACHE)))
    if auto_load and index_path.exists() and embedder.name == "intfloat/multilingual-e5-small":
        store, _ = InMemoryHybridStore.load(index_path)
    else:
        store = InMemoryHybridStore()

    return SovereignRAGPipeline(store=store, embedder=embedder, synthesizer=synthesizer), gen_backend


def create_app(
    pipeline: SovereignRAGPipeline | None = None,
    checkpoint_db: Path | str | None = None,
) -> FastAPI:
    """Create configured FastAPI app with LangGraph + SQLite checkpoint persistence."""
    if pipeline is None:
        rag_pipeline, gen_backend = _build_default_pipeline_and_backend()
        db_path: Path | str = checkpoint_db or os.getenv("RAG_CHECKPOINT_DB", "data/checkpoints.sqlite")
    else:
        rag_pipeline = pipeline
        gen_backend = getattr(pipeline.synthesizer, "backend_name", "extractive")
        db_path = checkpoint_db or ":memory:"

    rag_graph = SovereignRAGGraph(
        pipeline=rag_pipeline,
        checkpoint_db=db_path,
        generator_backend=gen_backend,
    )

    app = FastAPI(
        title="Sovereign Bilingual RAG API",
        version="0.3.0",
        description="Local-first AR/EN hybrid RAG with LangGraph SQLite memory, local GGUF LLM, citations, refusal gate, and guardrails.",
    )
    app.state.pipeline = rag_pipeline
    app.state.graph = rag_graph
    app.state.generator_backend = gen_backend

    @app.get("/", response_class=HTMLResponse)
    def ui() -> HTMLResponse:
        return HTMLResponse(content=_UI_HTML)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        pipe: SovereignRAGPipeline = app.state.pipeline
        return HealthResponse(
            status="ok",
            store_backend=type(pipe.store).__name__,
            embedder=pipe.embedder.name,
            generator_backend=app.state.generator_backend,
            indexed_chunks=pipe.store.count(),
        )

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(payload: IngestRequest) -> IngestResponse:
        pipe: SovereignRAGPipeline = app.state.pipeline
        file_path = Path(payload.path)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail=f"File not found: {payload.path}")
        if payload.overlap >= payload.chunk_size:
            raise HTTPException(status_code=400, detail="overlap must be smaller than chunk_size")
        try:
            chunks_indexed, reports = pipe.ingest_path(
                path=file_path,
                doc_id=payload.doc_id,
                chunk_size=payload.chunk_size,
                overlap=payload.overlap,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resolved_id = payload.doc_id or file_path.stem.lower()
        return IngestResponse(
            doc_id=resolved_id,
            chunks_indexed=chunks_indexed,
            total_indexed_chunks=pipe.store.count(),
            extraction_reports=[
                ExtractionQualitySchema(
                    page=r.page,
                    language=r.language,
                    char_count=r.char_count,
                    arabic_ratio=r.arabic_ratio,
                    presentation_form_count=r.presentation_form_count,
                    replacement_char_count=r.replacement_char_count,
                    isolated_letter_ratio=r.isolated_letter_ratio,
                    reversed_token_hits=r.reversed_token_hits,
                    passed=r.passed,
                    warnings=list(r.warnings),
                )
                for r in reports
            ],
        )

    @app.post("/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest) -> ChatResponse:
        graph: SovereignRAGGraph = app.state.graph
        t0 = time.perf_counter()
        state = graph.invoke(
            query=payload.query,
            session_id=payload.session_id,
            top_k=payload.top_k,
            mode=payload.mode,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return ChatResponse(
            answer=state["answer"],
            refused=state["refused"],
            refusal_reason=state.get("refusal_reason"),
            language=state["language"],
            session_id=payload.session_id,
            citations=[CitationSchema(**c) for c in state.get("citations", [])],
            retrieved=[
                RetrievedItemSchema(
                    chunk_id=r["chunk_id"],
                    doc_id=r["doc_id"],
                    page=r["page"],
                    language=r["language"],
                    score=r["score"],
                    dense_score=r["dense_score"],
                    keyword_score=r["keyword_score"],
                    dense_rank=r["dense_rank"],
                    keyword_rank=r["keyword_rank"],
                )
                for r in state.get("retrieved", [])
            ],
            injection_blocked=state.get("injection_blocked", False),
            pii_redacted_types=list(state.get("pii_redacted_types", [])),
            invalid_citation_ids_dropped=list(state.get("invalid_citation_ids_dropped", [])),
            retrieval_mode=payload.mode,
            needs_human_review=state.get("needs_human_review", False),
            hitl_reason=state.get("hitl_reason"),
            generator_backend=state.get("generator_backend", app.state.generator_backend),
            route_trace=list(state.get("route_trace", [])),
            latency_ms=elapsed_ms,
        )

    return app


app = create_app()
