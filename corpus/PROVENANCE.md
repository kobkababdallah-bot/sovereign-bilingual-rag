# Corpus provenance

Real-world public documents only. No confidential employer data. PDFs themselves are
downloaded locally by `scripts/fetch_corpus.py` (planned) and are not redistributed in
this repo unless their licence clearly allows it; this manifest records source, licence
notes, and retrieval date for reproducibility.

| ID | Document | Language | Issuer / source | Why included | Status |
|---|---|---|---|---|---|
| pdpl-en | Personal Data Protection Law (PDPL), Royal Decree M/19 as amended M/148 | English | SDAIA / National Data Governance Platform (official text) | Core Saudi data-residency law; English retrieval slice | To download from official SDAIA source |
| pdpl-ar | نظام حماية البيانات الشخصية | Arabic (MSA, binding) | SDAIA / National Data Governance Platform | Arabic retrieval slice; dialect questions target this text | To download from official SDAIA source |
| pdpl-ir-en | Implementing Regulation of the PDPL | English | SDAIA | Deadlines: 30-day rights requests, 72-hour breach notification | To download |
| pdpl-ir-ar | اللائحة التنفيذية لنظام حماية البيانات الشخصية | Arabic | SDAIA | Arabic regulatory detail | To download |
| pdpl-transfer | Regulation on Personal Data Transfer Outside the Kingdom v2.0 (2024) | English/Arabic | SDAIA | Cross-border transfer rules for sovereign design | To download |
| nca-ecc-en | Essential Cybersecurity Controls ECC-2:2024 | English | National Cybersecurity Authority (nca.gov.sa) | 4 domains, 108 controls; governance/defense slices | To download |
| nca-ecc-ar | الضوابط الأساسية للأمن السيبراني ECC-2:2024 | Arabic (binding) | NCA | Arabic cybersecurity retrieval | To download |
| telecom-1 | Public telecom consumer/service documents (to select: CST regulations or public operator help pages) | Arabic/English | CST / public operator pages | Telecom domain grounding from author's support experience | To select 2-3 public docs |

Retrieval date to record per file at download time, with SHA-256 checksum.
Licence note: Saudi laws/regulations are public official texts; still cite issuer and
source URL for every chunk. Do not claim PDPL compliance from this corpus.
