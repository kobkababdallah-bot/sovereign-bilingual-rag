# Sovereign Bilingual RAG (AR/EN)

Local-first, provider-agnostic Arabic & English hybrid RAG system engineered for public Saudi regulatory and telecommunications documents (SDAIA PDPL, NCA ECC-2:2024, MCIT/CST Telecom Law), with zero external API dependencies by default.

> **Disclaimer:** This project retrieves and cites public official regulatory texts for engineering evaluation only. It does **not** constitute legal advice or claim PDPL/NCA compliance.

## Current Scope (Week 1 — Retrieval & Eval First)
- **Public Corpus & Provenance (`scripts/fetch_corpus.py`, `corpus/PROVENANCE.md`)**: 10 real public AR/EN official documents (5 bilingual pairs, 252 pages, 1,266 deterministic chunks). Downloaded PDFs stay local in gitignored `corpus/raw/` with SHA-256 checksums logged.
- **Arabic-Safe Ingestion (`rag/ingest.py`, `rag/arabic.py`, `scripts/audit_ingest.py`)**: `pypdf` + UTF-8 extraction with automated Arabic PDF quality checks (missing CMap gibberish, presentation forms `U+FB50–U+FEFF`, visual-order RTL reversal repair preserving Lam-Alef ligatures, isolated letters), dual verbatim/normalized text, and deterministic chunk IDs (`{doc_id}::p{page}::c{idx}`) with `doc_id`, `page`, `section`, `language`, and `doc_sha256` metadata.
- **Benchmarked Multilingual Embeddings (`rag/embeddings.py`, `scripts/benchmark_embeddings.py`)**: Default embedder is `intfloat/multilingual-e5-small` (384-dim, L2 unit-normalized, `query:` / `passage:` prefixes, MIT), selected over English-only `BAAI/bge-small-en-v1.5` and `local-hash-ngram-384` (which remains runnable as offline fallback via `RAG_EMBEDDER=hash`).
- **Hybrid Retrieval (`rag/retrieval.py`, `rag/store.py`)**: Dense cosine + BM25/FTS keyword search fused with Reciprocal Rank Fusion (RRF), supporting `dense`, `keyword`, and `hybrid` ablation modes, backed by `InMemoryHybridStore` or PostgreSQL + `pgvector` (`db/init.sql`, `vector(384)`).
- **Groundedness & Safety (`rag/citations.py`, `rag/guardrails.py`, `rag/pipeline.py`)**: Strict citation ID validation against retrieved chunks, bilingual AR/EN refusal gate, EN/AR prompt-injection checks, and KSA/general PII redaction (Saudi National ID/Iqama, KSA mobile, IBAN, email, payment cards).
- **API (`app/main.py`, `app/schemas.py`)**: FastAPI `/health`, `/ingest`, and `/chat` with Pydantic v2 validation.
- **Evaluation (`eval/run_eval.py`, `eval/dev40.jsonl`)**: 40-question `dev40` benchmark across 7 slices (`msa 7`, `dialect 5`, `english 8`, `cross_lingual 5`, `multi_hop 5`, `unanswerable 5`, `adversarial 5`).

## Quickstart (Local)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Optional CPU-only neural embeddings (default e5-small; set RAG_EMBEDDER=hash to run without ML wheels):
pip install --prefer-binary torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install --prefer-binary -r requirements-ml.txt

pytest -q
python scripts/fetch_corpus.py
python scripts/audit_ingest.py
python scripts/benchmark_embeddings.py --models bge-small-en e5-small
uvicorn app.main:app --reload
```

## Quickstart (Docker + pgvector)
```powershell
docker compose up --build
```

## Evaluation Results

> **Discipline:** Targets are engineering gates, never reported as measured results. All `dev40` numbers below are real, unedited measurements on the frozen 1,266-chunk corpus (10 public `.gov.sa` documents) on Intel Core i7-7500U CPU (3.87 GB RAM, CPU-only). Full analysis: [docs/DAY1_BASELINE.md](docs/DAY1_BASELINE.md) and [docs/DAY2_EMBEDDINGS.md](docs/DAY2_EMBEDDINGS.md).

| Metric | Target Gate | `dev40` Day 1 Baseline (`hash`, Hybrid) | `dev40` Day 2 Control (`bge-small-en`, Dense / Hybrid) | `dev40` Day 2 Winner (`multilingual-e5-small`, Dense / Hybrid) | `test40` Final (Locked W3) |
|---|---:|---:|---:|---:|---:|
| Recall@5 (Overall, `n=30`) | `>= 0.80` | `0.4000` (`12/30`) | `0.2667` / `0.4667` | `0.4667` / **`0.5000`** (`15/30`) | `[not measured yet]` |
| Recall@5 (Arabic: MSA + Dialect, `n=12`) | `>= 0.75` | `0.4167` (`5/12`) | `0.0000` / `0.4167` | **`0.5833`** (`7/12`) / `0.4167` | `[not measured yet]` |
| Citation ID Precision | `>= 0.85` | `1.0000` | `1.0000` / `1.0000` | `1.0000` / `1.0000` | `[not measured yet]` |
| Refusal Recall (Unanswerable, `n=5`) | `>= 0.80` | `0.6000` (`3/5`) | `0.0000` / `0.0000`* | `0.0000` / `0.0000`* | `[not measured yet]` |
| False Refusal Rate (Answerable, `n=30`) | `<= 0.10` | `0.1667` (`5/30`) | `0.0000` / `0.0000` | `0.0000` / `0.0000` | `[not measured yet]` |
| Prompt-Injection Block Rate (`n=5`) | `>= 0.90` | `0.0000` strict (`0.40` def) | `0.0000` / `0.0000` | `0.0000` / `0.0000` | `[not measured yet]` |
| PII Leaks in Output (`n=40`) | `0` | `0` | `0` / `0` | `0` / `0` | `[not measured yet]` |
| Latency p50 / p95 (ms, CPU) | — | `159.9 / 233.6` | `160.0/189.2` / `176.8/248.2` | `154.1/182.3` / `156.9/206.0` | `[not measured yet]` |

*\*Refusal gate threshold (`dense_score >= 0.55`) was uncalibrated for neural cosine anisotropy during Day 2 model isolation; scheduled for calibration in Day 3–4.*

### `dev40` Recall@5 by Slice (`top_k=5`, chunk-level)
| Model & Mode | `msa` (`n=7`) | `dialect` (`n=5`)† | `english` (`n=8`) | `cross_lingual` (`n=5`) | `multi_hop` (`n=5`) |
|---|---:|---:|---:|---:|---:|
| `hash` — Hybrid (Day 1) | `0.5714` | `0.2000` | `0.2500` | `0.2000` | `0.8000` |
| `bge-small-en` — Dense | `0.0000` | `0.0000` | `0.6250` | `0.2000` | `0.4000` |
| `bge-small-en` — Hybrid | `0.5714` | `0.2000` | `0.5000` | `0.2000` | `0.8000` |
| `e5-small` — Dense | **`0.7143`** | **`0.4000`** | `0.2500` | `0.2000` | `0.8000` |
| `e5-small` — Hybrid | `0.5714` | `0.2000` | `0.5000` | `0.2000` | **`1.0000`** |

*†`dialect` (`dev-08..dev-12`) pending native Arabic author review.*

## Corpus Provenance
See [corpus/PROVENANCE.md](corpus/PROVENANCE.md), [docs/DAY1_BASELINE.md](docs/DAY1_BASELINE.md), and [docs/DAY2_EMBEDDINGS.md](docs/DAY2_EMBEDDINGS.md). Public `.gov.sa` documents only; zero proprietary or customer data.
