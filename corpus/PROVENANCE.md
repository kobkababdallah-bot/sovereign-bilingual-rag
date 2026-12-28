# Corpus Provenance Ledger

Real-world public official Saudi regulatory and telecommunications documents only. Zero confidential employer data, zero synthetic files in `corpus/raw/`.

- **Redistribution policy:** Downloaded PDFs live locally in `corpus/raw/` (gitignored) and are **not redistributed** in this repository. Anyone reproducing the corpus runs `python scripts/fetch_corpus.py` and verifies the exact SHA-256 hashes below.
- **Compliance disclaimer:** Indexing public PDPL/SDAIA/NCA/CST texts provides citation-grounded retrieval only; this system does **not** claim legal PDPL or NCA compliance.
- **Binding text note:** For Saudi statutory/regulatory documents published in both languages, the official Arabic text is legally binding.

## Verified Public Corpus (10 Documents / 5 Bilingual AR-EN Pairs — 267 Pages)

| ID | Document | Lang | Issuer | Pages | Retrieved | Source URL | SHA-256 |
|---|---|---|---|---:|---|---|---|
| `pdpl-en` | Personal Data Protection Law (PDPL), Royal Decree M/19 as amended M/148 | `en` | SDAIA | 16 | 2026-12-28 | https://sdaia.gov.sa/en/SDAIA/about/Documents/PersonalDataProtectionLaw.pdf | `f8e499d3ee1a76085df022a12fbd9f40b56be3034f26b510225c0cb3f73d55af` |
| `pdpl-ar` | نظام حماية البيانات الشخصية (official UTF-8 text from Bureau of Experts; SDAIA's `PersonalDataProtectionLawAr.pdf` failed `pypdf` CMap audit with ASCII gibberish) | `ar` | Bureau of Experts (BOE) / Council of Ministers | 1 (full statute, 43 articles) | 2026-12-28 | https://laws.boe.gov.sa/BoeLaws/Laws/LawDetails/b7cfae89-828e-4994-b167-adaa00e37188/1 | `04fd3997501db0c99fb491ee6edc2f0015efba137536d3fdccc3007a9e773047` |
| `pdpl-ir-en` | Implementing Regulation of the Personal Data Protection Law | `en` | SDAIA | 27 | 2026-12-28 | https://sdaia.gov.sa/en/SDAIA/about/Documents/ImplementingRegulationPersonalDataProtectionLaw.pdf | `fccdb1d9f0f07ab74e6dc5a4dda84c951a43d1a11fe19dd467324617594b2a14` |
| `pdpl-ir-ar` | اللائحة التنفيذية لنظام حماية البيانات الشخصية | `ar` | SDAIA | 22 | 2026-12-28 | https://sdaia.gov.sa/ar/SDAIA/about/Documents/ImplementingRegulationPersonalDataProtectionLawAr.pdf | `4b4b24e3bcb744a04a39a65d890454fc63ea282be85501af125d5f36134919df` |
| `pdpl-transfer-en` | Regulation on Personal Data Transfer Outside the Kingdom | `en` | SDAIA | 11 | 2026-12-28 | https://sdaia.gov.sa/Documents/RegulationonPersonalDataEN.pdf | `f25901cb1bfc14529e7c6738a06ecdf3400b38de42b398317818efd828e8c7ce` |
| `pdpl-transfer-ar` | لائحة نقل البيانات الشخصية إلى خارج المملكة | `ar` | SDAIA | 9 | 2026-12-28 | https://sdaia.gov.sa/Documents/RegulationonPersonalDataAR.pdf | `6c2b0c945908a41de0a415aa333b7f1ffa9865134ebcc9a932f80649fdaba1cf` |
| `nca-ecc-en` | Essential Cybersecurity Controls (ECC-2:2024) | `en` | NCA | 56 | 2026-12-28 | https://cdn.nca.gov.sa/api/files/public/upload/86e09090-44e4-481f-bc28-355673607654_ECC--2024-EN.pdf | `146505199e5374d99302fc3d7e1fdc73b6e2f3292fefd535d5dd891294a81db1` |
| `nca-ecc-ar` | الضوابط الأساسية للأمن السيبراني (ECC-2:2024) | `ar` | NCA | 40 | 2026-12-28 | https://cdn.nca.gov.sa/api/files/public/upload/29a9e86a-595f-4af9-8db5-88715a458a14_ECC-2-2024---NCA.pdf | `66165b9ec3347efced2270540e0fd00a4246107a7b3aba6a5482c7db24671230` |
| `telecom-law-en` | Telecommunications and Information Technology Law (Royal Decree M/106) | `en` | MCIT / CST | 37 | 2026-12-28 | https://www.mcit.gov.sa/sites/default/files/2024-01/Law%20of%20TIT-V2%20-.pdf | `11af546d4066d47ad39be2d202827ce1b57bba99befa96cbd69a041117c373fb` |
| `telecom-law-ar` | نظام الاتصالات وتقنية المعلومات | `ar` | MCIT / CST | 33 | 2026-12-28 | https://www.mcit.gov.sa/sites/default/files/2023-12/%D9%86%D8%B8%D8%A7%D9%85%20%D8%A7%D9%84%D8%A7%D8%AA%D8%B5%D8%A7%D9%84%D8%A7%D8%AA%20%D9%88%D8%AA%D9%82%D9%86%D9%8A%D8%A9%20%D8%A7%D9%84%D9%85%D8%B9%D9%84%D9%88%D9%85%D8%A7%D8%AA.pdf | `b7cdbe7b8ca8c802688554a9c26fade61bafde8a04cfd9f9e3a8f48dcd09889a` |

## License Notes
- All 10 files are official Saudi public laws, implementing regulations, and cybersecurity controls published on `.gov.sa` authority portals (`sdaia.gov.sa`, `nca.gov.sa`, `mcit.gov.sa`).
- Every chunk retains `doc_id`, `page`, `section`, `language`, and `doc_sha256` for full citation traceability.
- Unit tests use tiny synthetic fixtures isolated under `tests/fixtures/` so `corpus/raw/` remains strictly real public documents.
