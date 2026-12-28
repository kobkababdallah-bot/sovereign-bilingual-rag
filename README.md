# Sovereign Bilingual RAG + LangGraph Multi-Agent System
Arabic (native) / English RAG with hybrid retrieval, citation grounding, and a LangGraph orchestrator — local-first, no external paid APIs. Designed for PDPL/NCA data-residency-sensitive Saudi enterprise use.

## Why this exists
Most junior RAG portfolios wrap a paid API. This system runs self-hosted open-source models, proves retrieval quality with a published eval harness, and refuses to answer without evidence.

## Architecture
Documents (AR/EN) -> chunking -> embeddings (multilingual model in production; hashing embedder fallback for CPU demo) -> pgvector dense + keyword hybrid search -> reciprocal-rank fusion -> re-ranking -> citation-grounded answer -> LangGraph orchestrator (telecom RAG agent / search agent / writer agent, persistent checkpointer, human-in-the-loop, guardrails) -> FastAPI -> Docker.

## Quick start (CPU demo, no API keys)
```bash
pip install -r requirements.txt
python -m eval.run_eval
uvicorn src.api:app --reload   # POST /chat {"question": "..."}
docker compose up --build      # API + Postgres/pgvector
```

## Evaluation (fill from real runs — never invent)
| Metric | Arabic | English |
|---|---|---|
| Retrieval hit@5 | [run eval] | [run eval] |
| Citation accuracy | [ ] | [ ] |
| Refusal correctness (no-evidence Qs) | [ ] | [ ] |
| Latency p50 / p95 (ms) | [ ] | [ ] |

## Known limits / failure modes
- bge-small-en-v1.5 is English-only: production config uses a multilingual embedding model; document the choice and re-run eval per language.
- InMemorySaver is demo-only; production uses persistent checkpointer (Postgres/SQLite).
- 3B local model: weaker reasoning than frontier APIs — mitigated by grounding, citations, and refusal.
