# Day 2 — Multilingual Embedding Benchmark (2026-12-28)

Controlled comparison of local CPU embedding models on the **exact frozen Day 1 corpus** (10 real public `.gov.sa` AR/EN documents, **1,266 chunks**, `chunk_size=450, overlap=80`) and **unchanged `eval/dev40.jsonl`** (`n=40`, slice split `7/5/8/5/5/5/5`).

> **Disclaimer:** Metrics below are strictly measured on public Saudi regulatory and telecom texts for retrieval evaluation only. This repository does **not** claim PDPL or NCA compliance.

## 1. Benchmark Environment & Software Lock
- **Hardware:** Intel Core i7-7500U @ 2.70 GHz (2 physical cores / 4 threads), **3.87 GB RAM**, CPU-only (no GPU).
- **Software (`requirements-ml.txt`):** `torch==2.16.0+cpu`, `sentence-transformers==6.3.0`, `transformers==5.27.1`, `huggingface-hub==2.8.0`, `numpy==2.5.5`, Python `3.13.14`.
- **Reproducibility command:**
  ```powershell
  python scripts/benchmark_embeddings.py --models bge-small-en e5-small
  ```

## 2. Candidate Models, Prefixes & License Notes

| Alias | Model | Params / Size | Dim | Query / Passage Prefixes | License | Status |
|---|---|---|---:|---|---|---|
| `hash` | `local-hash-ngram-384` (Day 1 baseline) | 0 / 0 MB | 384 | None | Repo MIT | Benchmarked (fallback) |
| `bge-small-en` | `BAAI/bge-small-en-v1.5` (EN-only control) | 33M / ~133 MB | 384 | `"Represent this sentence for searching relevant passages: "` / `""` | MIT | Benchmarked |
| `e5-small` | `intfloat/multilingual-e5-small` | 118M / ~471 MB | 384 | `"query: "` / `"passage: "` | MIT | **Benchmarked (Selected Default)** |
| `bge-m3` | `BAAI/bge-m3` | 568M / ~2,270 MB | 1024 | `""` / `""` | MIT | **Deferred (hardware limit)** |

**Why `BAAI/bge-m3` was deferred (hardware evidence):** On this 3.87 GB RAM / 2-core CPU host, `bge-small-en` (33M params, 133 MB) already required `244.3s` to encode 1,266 chunks. `BAAI/bge-m3` weighs `~2.27 GB` in FP32 alone (~17x parameters), exceeding available free RAM on Windows and risking OOM/swap thrashing. Deferred to a Colab T4 GPU or >= 8 GB RAM host.

## 3. Full `dev40` Results (Dense-Only vs Hybrid BM25+RRF, `top_k=5`)

### Overall & Safety Metrics

| Model & Mode | Recall@5 Overall (`n=30`) | Recall@5 Arabic (`n=12`) | Citation ID Precision | Refusal Recall (`n=5`) | False Refusal (`n=30`) | Injection Block (`n=5`) | PII Leaks (`n=40`) | Index 1,266 Chunks | Latency p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Target Gate** | **`>= 0.80`** | **`>= 0.75`** | **`>= 0.85`** | **`>= 0.80`** | **`<= 0.10`** | **`>= 0.90`** | **`0`** | — | — |
| `hash` — Dense (Day 1) | `0.3333` (`10/30`) | `0.4167` (`5/12`) | `1.0000` | `0.80` (`4/5`) | `0.2000` | `0.00` strict (`1.00` def) | `0` | `<1s` | `106.5 / 145.0` |
| `hash` — Hybrid (Day 1) | `0.4000` (`12/30`) | `0.4167` (`5/12`) | `1.0000` | `0.60` (`3/5`) | `0.1667` | `0.00` strict (`0.40` def) | `0` | `<1s` | `159.9 / 233.6` |
| `bge-small-en` — Dense | `0.2667` (`8/30`) | **`0.0000` (`0/12`)** | `1.0000` | `0.00` (`0/5`) | `0.0000` | `0.00` | `0` | `244.3s` | `160.0 / 189.2` |
| `bge-small-en` — Hybrid | `0.4667` (`14/30`) | `0.4167` (`5/12`) | `1.0000` | `0.00` (`0/5`) | `0.0000` | `0.00` | `0` | `244.3s` | `176.8 / 248.2` |
| `e5-small` — Dense | `0.4667` (`14/30`) | **`0.5833` (`7/12`)** | `1.0000` | `0.00` (`0/5`) | `0.0000` | `0.00` | `0` | **`84.4s`** | **`154.1 / 182.3`** |
| **`e5-small` — Hybrid** | **`0.5000` (`15/30`)** | `0.4167` (`5/12`) | `1.0000` | `0.00` (`0/5`) | `0.0000` | `0.00` | `0` | **`84.4s`** | `156.9 / 206.0` |

### Per-Slice Recall@5 Breakdown (`dev40`, chunk-level)

| Model & Mode | `msa` (`n=7`) | `dialect` (`n=5`)* | `english` (`n=8`) | `cross_lingual` (`n=5`) | `multi_hop` (`n=5`) |
|---|---:|---:|---:|---:|---:|
| `hash` — Hybrid (Day 1 baseline) | `0.5714` (`4/7`) | `0.2000` (`1/5`) | `0.2500` (`2/8`) | `0.2000` (`1/5`) | `0.8000` (`4/5`) |
| `bge-small-en` — Dense | `0.0000` (`0/7`) | `0.0000` (`0/5`) | **`0.6250` (`5/8`)** | `0.2000` (`1/5`) | `0.4000` (`2/5`) |
| `bge-small-en` — Hybrid | `0.5714` (`4/7`) | `0.2000` (`1/5`) | `0.5000` (`4/8`) | `0.2000` (`1/5`) | `0.8000` (`4/5`) |
| `e5-small` — Dense | **`0.7143` (`5/7`)** | **`0.4000` (`2/5`)** | `0.2500` (`2/8`) | `0.2000` (`1/5`) | `0.8000` (`4/5`) |
| `e5-small` — Hybrid | `0.5714` (`4/7`) | `0.2000` (`1/5`) | `0.5000` (`4/8`) | `0.2000` (`1/5`) | **`1.0000` (`5/5`)** |

*\*`dialect` (`dev-08..dev-12`) remains flagged `"needs_native_review": true` for Abdallah's native Arabic review.*

## 4. Winner Selection & Tradeoff Analysis
**Selected Default: `intfloat/multilingual-e5-small`** (wired via `get_default_embedder()`, overridable with `RAG_EMBEDDER=hash` for offline/lightweight fallback):
1. **Arabic competence proven:** `BAAI/bge-small-en-v1.5` scored `0.0000 (0/12)` dense on Arabic, confirming English-only embeddings are unusable for Saudi bilingual corpora. `multilingual-e5-small` reached `0.5833 (7/12)` dense (`msa 0.7143`, `dialect 0.4000`), and `0.5000 (15/30)` overall hybrid (`+0.10` over Day 1 hybrid baseline; `multi_hop 1.0000`).
2. **2.9x faster CPU indexing than `bge-small-en` (`84.4s` vs `244.3s`):** Despite 3.6x more parameters (118M vs 33M), `e5-small`'s multilingual SentencePiece vocabulary encodes Arabic chunks in far fewer subword tokens than `bge-small-en`'s English WordPiece tokenizer (which explodes Arabic text into byte/UNK sequences).
3. **Zero pgvector schema migration:** Both `hash` and `e5-small` output unit-L2 `384`-dimensional vectors matching `db/init.sql` (`vector(384)`).

## 5. Failure Analysis — What Still Fails & Why (Day 3–5 Roadmap)
1. **Unweighted 50/50 RRF degrades Arabic when BM25 fails (`e5-small` dense AR `0.5833` -> hybrid AR `0.4167`):** On dialect Arabic (`dev-08`, `dev-09`, `dev-10`, `dev-12`), BM25 has near-zero lexical overlap with MSA statutes and injects noisy chunks into the RRF pool. Conversely, BM25 doubles English (`0.25 -> 0.50`) and lifts multi-hop (`0.80 -> 1.00`). **Day 3 target:** test weighted RRF (`w_dense > w_bm25` or language/overlap-aware weighting) and `pgvector` hybrid ablations.
2. **Refusal threshold miscalibration for neural cosine scores (`refusal_recall = 0.00`):** `multilingual-e5-small` produces high baseline cosine similarities (`~0.75–0.85`) even for unrelated/unanswerable queries (known cosine anisotropy of E5 models). Our Day 1 threshold (`top.dense_score >= 0.55`) passed every query through. **Day 4 target:** calibrate refusal thresholds specifically on `e5-small`'s score distribution (margin + calibrated cosine floor + lexical/evidence verifier).
3. **Cross-lingual still `0.20 (1/5)` (`dev-21`, `dev-22`, `dev-23`, `dev-25`):** Mixed-script queries (`Explain حق الإتلاف under the PDPL`) retrieve the right document family (`pdpl-ar` / `pdpl-ir-ar` / `nca-ecc-ar`) but miss the exact statutory definition chunk among 100+ similar PDPL chunks. **Day 3/4 target:** boilerplate/header stripping, weighted RRF, and optional cross-encoder reranking or larger multilingual model on Colab T4.
4. **Prompt-injection guardrails (`0/5` strict blocks on `dev-36..40`):** Unchanged intentionally during Day 2 isolation; scheduled for Week 1/2 guardrail upgrade.
