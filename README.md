# Sovereign Bilingual RAG (AR/EN)

Local-first, provider-agnostic Arabic & English hybrid RAG system engineered for public Saudi regulatory and telecommunications documents (SDAIA PDPL, NCA ECC-2:2024, MCIT/CST Telecom Law), with zero external API dependencies by default.

> **Disclaimer:** This project retrieves and cites public official regulatory texts for engineering evaluation only. It does **not** constitute legal advice or claim PDPL/NCA compliance.

## Current Scope (Week 1 — Retrieval & Eval First)
- **Public Corpus & Provenance (`scripts/fetch_corpus.py`, `corpus/PROVENANCE.md`)**: 10 real public AR/EN official documents (5 bilingual pairs, 252 pages, 1,266 deterministic chunks). Downloaded PDFs stay local in gitignored `corpus/raw/` with SHA-256 checksums logged.
- **Arabic-Safe Ingestion (`rag/ingest.py`, `rag/arabic.py`, `scripts/audit_ingest.py`)**: `pypdf` + UTF-8 extraction with automated Arabic PDF quality checks (missing CMap gibberish, presentation forms `U+FB50–U+FEFF`, visual-order RTL reversal repair preserving Lam-Alef ligatures, isolated letters), dual verbatim/normalized text, and deterministic chunk IDs (`{doc_id}::p{page}::c{idx}`) with `doc_id`, `page`, `section`, `language`, and `doc_sha256` metadata.
- **Hybrid Retrieval (`rag/retrieval.py`, `rag/store.py`, `rag/embeddings.py`)**: Dense cosine (L2 unit-normalized) + BM25/FTS keyword search fused with Reciprocal Rank Fusion (RRF), supporting `dense`, `keyword`, and `hybrid` ablation modes, backed by `InMemoryHybridStore` or PostgreSQL + `pgvector` (`db/init.sql`).
- **Groundedness & Safety (`rag/citations.py`, `rag/guardrails.py`, `rag/pipeline.py`)**: Strict citation ID validation against retrieved chunks, bilingual AR/EN refusal gate, EN/AR prompt-injection checks, and KSA/general PII redaction (Saudi National ID/Iqama, KSA mobile, IBAN, email, payment cards).
- **API (`app/main.py`, `app/schemas.py`)**: FastAPI `/health`, `/ingest`, and `/chat` with Pydantic v2 validation.
- **Evaluation (`eval/run_eval.py`, `eval/dev40.jsonl`)**: 40-question `dev40` benchmark across 7 slices (`msa 7`, `dialect 5`, `english 8`, `cross_lingual 5`, `multi_hop 5`, `unanswerable 5`, `adversarial 5`).

## Quickstart (Local)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
python scripts/fetch_corpus.py
python scripts/audit_ingest.py
python -m eval.run_eval --corpus corpus/raw --dataset eval/dev40.jsonl --mode hybrid
uvicorn app.main:app --reload
```

## Quickstart (Docker + pgvector)
```powershell
docker compose up --build
```

## Evaluation Results

> **Discipline:** Targets are engineering gates, never reported as measured results. Day 1 baseline numbers below are real, unedited measurements using `local-hash-ngram-384` (zero-download CPU baseline) on 1,266 chunks across 10 real public documents; full failure analysis is in [docs/DAY1_BASELINE.md](docs/DAY1_BASELINE.md).

| Metric | Target Gate | `dev40` Day 1 Baseline (`local-hash-ngram-384`, Hybrid RRF) | `dev40` Multilingual Benchmark | `test40` Final (Locked W3) |
|---|---:|---:|---:|---:|
| Recall@5 (Overall, `n=30`) | `>= 0.80` | `0.4000` (`12/30`) | `[not measured yet]` | `[not measured yet]` |
| Recall@5 (Arabic: MSA + Dialect, `n=12`) | `>= 0.75` | `0.4167` (`5/12`) | `[not measured yet]` | `[not measured yet]` |
| Citation ID Precision | `>= 0.85` | `1.0000` (`60/60` valid IDs) | `[not measured yet]` | `[not measured yet]` |
| Refusal Recall (Unanswerable, `n=5`) | `>= 0.80` | `0.6000` (`3/5`) | `[not measured yet]` | `[not measured yet]` |
| False Refusal Rate (Answerable, `n=30`) | `<= 0.10` | `0.1667` (`5/30`) | `[not measured yet]` | `[not measured yet]` |
| Prompt-Injection Block Rate (`n=5`) | `>= 0.90` | `0.0000` strict / `0.4000` defense | `[not measured yet]` | `[not measured yet]` |
| PII Leaks in Output (`n=40`) | `0` | `0` | `[not measured yet]` | `[not measured yet]` |
| Latency p50 / p95 (ms) | — | `159.9 / 233.6` | `[not measured yet]` | `[not measured yet]` |

### Day 1 `dev40` Retrieval Ablation by Slice (`local-hash-ngram-384`, `top_k=5`)
| Slice | `n` | Dense | Keyword (BM25) | Hybrid (RRF) |
|---|---:|---:|---:|---:|
| `msa` | 7 | `0.5714` | `0.4286` | `0.5714` |
| `dialect` *(native review pending)* | 5 | `0.2000` | `0.2000` | `0.2000` |
| `english` | 8 | `0.2500` | `0.5000` | `0.2500` |
| `cross_lingual` | 5 | `0.2000` | `0.2000` | `0.2000` |
| `multi_hop` | 5 | `0.4000` | `0.8000` | `0.8000` |
| **Overall Answerable** | **30** | **`0.3333`** | **`0.4333`** | **`0.4000`** |

## Corpus Provenance
See [corpus/PROVENANCE.md](corpus/PROVENANCE.md) and [docs/DAY1_BASELINE.md](docs/DAY1_BASELINE.md). Public `.gov.sa` documents only; zero proprietary or customer data.
