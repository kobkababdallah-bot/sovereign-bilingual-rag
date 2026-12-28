# Day 1 — real corpus, Arabic ingest, dev40, baseline

Goal: prove retrieval on real public documents before any agent work.

1. Corpus (1h): download the 6-8 documents in `corpus/PROVENANCE.md` from official
   SDAIA/NCA/CST sources; record URL, retrieval date, SHA-256 per file.
2. Ingest check (45m): extract text (pypdf), inspect Arabic pages manually for broken
   words / reversed order / empty pages; chunk with doc/chunk/page/language metadata
   and deterministic chunk IDs; log extraction quality per document.
3. Dev40 (1h45): write 40 dev questions in `eval/dev40.jsonl` — MSA 7, dialect 5,
   English 8, cross-lingual 5, multi-hop 5, unanswerable 5, adversarial 5 — each with
   gold doc/chunk IDs once chunking is frozen. Dialect questions are written by the
   native-Arabic author, not generated.
4. Baseline (30m): run dense / keyword / hybrid retrieval; report Recall@5 by slice
   with n= per slice; log failures, do not fix yet.

Definition of done: provenance complete, Arabic extraction inspected, dev40 drafted,
baseline numbers recorded in README eval table (real numbers only).
