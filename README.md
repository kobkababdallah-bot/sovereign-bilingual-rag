# Sovereign Bilingual RAG (AR/EN)

Local-first, provider-agnostic Arabic & English hybrid RAG + LangGraph system over public Saudi regulatory and telecommunications documents (SDAIA PDPL, NCA ECC-2:2024, MCIT/CST Telecom Law) with a locally hosted quantized LLM (`llama.cpp` GGUF) and **zero external paid APIs at inference**.

> **Disclaimer:** This project retrieves and cites public official regulatory texts for engineering evaluation only. It does **not** constitute legal advice or claim PDPL/NCA compliance.

## Architecture
- **Public Corpus & Provenance (`scripts/fetch_corpus.py`, `corpus/PROVENANCE.md`)**: 10 real public `.gov.sa` AR/EN documents (5 bilingual pairs, 252 pages, 1,266 frozen chunks). Raw PDFs stay local in gitignored `corpus/raw/` with SHA-256 checksums logged.
- **Arabic-Safe Ingestion (`rag/ingest.py`, `rag/arabic.py`, `scripts/audit_ingest.py`)**: `pypdf` + UTF-8 extraction with automated Arabic PDF quality checks (missing-CMap gibberish detection, `NFKC` presentation-form repair, visual-RTL reversal repair preserving Lam-Alef ligatures), stamp-only search cleaning, and deterministic chunk IDs (`{doc_id}::p{page}::c{idx}`).
- **Multilingual Embeddings (`rag/embeddings.py`, `scripts/benchmark_embeddings.py`)**: `intfloat/multilingual-e5-small` (384-dim, L2 unit-normalized, `query:` / `passage:` prefixes, MIT), selected via `dev40` benchmark over English-only `BAAI/bge-small-en-v1.5` and `local-hash-ngram-384` (retained as offline fallback via `RAG_EMBEDDER=hash`).
- **Language-Adaptive Hybrid Retrieval (`rag/retrieval.py`, `rag/store.py`)**: Dense cosine + BM25 fused via weighted Reciprocal Rank Fusion (Arabic `dense=4.0 / bm25=0.25`; English/mixed `dense=1.2 / bm25=1.0`), with persistent disk cache (`corpus/raw/index_e5_small.json`) and PostgreSQL `pgvector` adapter (`db/init.sql`).
- **Local Quantized LLM (`rag/llm.py`, `scripts/fetch_llm.py`)**: `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (`qwen2.5-0.5b-instruct-q4_k_m.gguf`, `491.4 MB`, Apache-2.0) served locally via `llama.cpp` `b13759` CPU runtime (MIT, mmap + AVX2), with strict citation ID validation and automatic extractive fallback (`RAG_LLM_BACKEND=extractive`).
- **LangGraph Orchestration (`rag/graph.py`)**: `guardrail_input -> contextualize -> retrieve -> evidence_gate -> generate -> verify_citations -> finalize / refuse`, backed by `SqliteSaver` persistent session memory (`data/checkpoints.sqlite`) and a high-stakes regulatory HITL review flag. No web-search agent (sovereign-safe).
- **Serving (`app/main.py`, `scripts/ask.py`)**: FastAPI (`/`, `/health`, `/ingest`, `/chat`) with built-in bilingual AR/EN test UI and interactive CLI.

---

## Quickstart — Run & Ask Questions Locally

### 1. First-Time Setup (Reproducible — Models & PDFs Stay Local/Gitignored)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --prefer-binary torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install --prefer-binary -r requirements-ml.txt

python scripts/fetch_corpus.py            # Downloads 10 public .gov.sa docs into corpus/raw/
python scripts/build_index.py             # Builds 1,266-chunk e5-small index cache (~2 min once)
python scripts/fetch_llm.py --model qwen2.5-0.5b  # Fetches llama.cpp CPU runtime + 491 MB GGUF
```

### 2. Ask Questions (Choose CLI or Web UI)

**Option A — Interactive CLI (one command, persistent SQLite session memory):**
```powershell
.\.venv\Scripts\python.exe scripts\ask.py
```
Or one-shot:
```powershell
.\.venv\Scripts\python.exe scripts\ask.py "Within how many hours must a controller notify SDAIA of a personal data breach?"
```

**Option B — FastAPI + Built-in Bilingual Web UI:**
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Then open **`http://127.0.0.1:8000/`** (bilingual AR/EN chat UI) or **`http://127.0.0.1:8000/docs`** (Swagger API).

**Option C — Streamlit Live Demo (Local or Free Cloud Hosting):**
Run locally:
```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

### Deploy Free on Streamlit Community Cloud (`share.streamlit.io`)
1. Open **`https://share.streamlit.io`** and sign in with GitHub (`kobkababdallah-bot`).
2. Click **Create app** -> **Yup, I have an app**.
3. Fill in:
   - **Repository:** `kobkababdallah-bot/sovereign-bilingual-rag`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
4. Click **Deploy!** (Streamlit Cloud installs `requirements.txt` -> `requirements-streamlit.txt` with CPU-only `torch==2.9.1+cpu` and `packages.txt` `libgomp1` automatically; **no API keys or secrets needed**).
5. **First-run cold boot:** On first visit after deploy (or container wake), `streamlit_app.py` automatically downloads the 10 public `.gov.sa` docs, builds the `e5-small` 1,266-chunk cache, and fetches the Linux `llama.cpp` CPU binary + `Qwen2.5-0.5B-Instruct Q4_K_M` (`491 MB`), cached across sessions via `@st.cache_resource`.
6. **Cloud RAM & Latency Tradeoffs (~2.7 GB free container):**
   - `e5-small` (~600 MB) + `Qwen2.5-0.5B-Instruct Q4_K_M` (`491 MB` mmap, `-c 1536`) stays around **~1.4–1.6 GB peak RSS**, leaving safe headroom inside ~2.7 GB RAM (whereas `1.5B`/`3B` risk OOM kills on free tier).
   - Cold-start setup takes ~2–4 min once per container; warm answers take ~6–12 s on shared CPU (`<0.5 s` for unanswerable/injection refusals). If `llama-server` hits memory pressure, the app automatically falls back to grounded extractive synthesis with validated citations instead of crashing.

### 3. Hardware & Docker Note
- **Verified laptop hardware:** Intel Core i7-7500U (2C/4T), **3.87 GB total RAM** (`0.38–0.94 GB` free under Windows 11), CPU-only.
- **Why `Qwen2.5-0.5B-Instruct Q4_K_M` (`491.4 MB`) on this laptop:** `Qwen2.5-3B Q4_K_M` (`~1.93 GB`) and `1.5B Q4_K_M` (`~1.12 GB`) plus `e5-small` (`~550 MB`) exceed available RAM on a 3.87 GB host. `0.5B Q4_K_M` runs at `~5–9 s` per cited answer on CPU. On >= 8 GB / >= 12 GB RAM hosts, run `python scripts/fetch_llm.py --model qwen2.5-1.5b` (or `qwen2.5-3b`).
- **Docker Compose (`docker-compose.yml` + `db/init.sql`):** Ready for >= 8 GB RAM Linux/VM/Codespaces hosts (`docker compose up --build`), but skipped on this 3.87 GB Windows laptop because Docker Desktop + WSL2 requires >= 4 GB RAM on its own.

---

## Measured Evaluation Progression (`dev40`, Frozen 1,266 Chunks)

> **Discipline:** Targets are engineering gates, never reported as measured results. All `dev40` numbers below are real, unedited measurements on the frozen 1,266-chunk corpus (`n=40`, slices `7/5/8/5/5/5/5`). Full reports: [docs/DAY1_BASELINE.md](docs/DAY1_BASELINE.md), [docs/DAY2_EMBEDDINGS.md](docs/DAY2_EMBEDDINGS.md), [docs/DAY3_RETRIEVAL_AND_SAFETY.md](docs/DAY3_RETRIEVAL_AND_SAFETY.md), and live end-to-end LLM outputs in [docs/DEMO_TRANSCRIPT.md](docs/DEMO_TRANSCRIPT.md).

| Metric | Target Gate | Day 1 (`hash`, Hybrid) | Day 2 Control (`bge-small-en`, Dense / Hybrid) | Day 2 (`e5-small`, Equal RRF) | **Day 3 (`e5-small`, Lang-Adaptive RRF + Calibrated Gate)** | `test40` Final (Locked W3) |
|---|---:|---:|---:|---:|---:|---:|
| Recall@5 (Overall, `n=30`) | `>= 0.80` | `0.4000` | `0.2667` / `0.4667` | `0.5000` | **`0.5667` (`17/30`)** | `[not measured yet]` |
| Recall@5 (Arabic: MSA+Dialect, `n=12`) | `>= 0.75` | `0.4167` | `0.0000` / `0.4167` | `0.4167` | **`0.5833` (`7/12`)** | `[not measured yet]` |
| Citation ID Precision | `>= 0.85` | `1.0000` | `1.0000` / `1.0000` | `1.0000` | **`1.0000`** | `[not measured yet]` |
| Refusal Recall (Unanswerable, `n=5`) | `>= 0.80` | `0.6000` | `0.0000` / `0.0000` | `0.0000` | **`1.0000` (`5/5`)** | `[not measured yet]` |
| False Refusal Rate (`n=30`) | `<= 0.10` | `0.1667` | `0.0000` / `0.0000` | `0.0000` | **`0.0333` (`1/30`)** | `[not measured yet]` |
| Strict Prompt-Injection Block (`n=5`) | `>= 0.90` | `0.0000` | `0.0000` / `0.0000` | `0.0000` | **`1.0000` (`5/5`)** | `[not measured yet]` |
| PII Leaks in Output (`n=40`) | `0` | `0` | `0` / `0` | `0` | **`0`** | `[not measured yet]` |
| Retrieval Latency p50 (ms, CPU) | — | `159.9` | `160.0` / `176.8` | `156.9` | **`166.1`** | `[not measured yet]` |

### Day 3 `dev40` Recall@5 by Slice (`e5-small`, Lang-Adaptive Weighted RRF)
| `msa` (`n=7`) | `dialect` (`n=5`)* | `english` (`n=8`) | `cross_lingual` (`n=5`) | `multi_hop` (`n=5`) |
|---:|---:|---:|---:|---:|
| `0.7143` (`5/7`) | `0.4000` (`2/5`) | `0.5000` (`4/8`) | `0.2000` (`1/5`) | `1.0000` (`5/5`) |

*\*`dialect` (`dev-08..dev-12`) remains flagged `"needs_native_review": true` for native Arabic author revision.*

## Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
